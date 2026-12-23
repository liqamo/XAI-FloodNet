"""Tiny no-output CUDA SHAP compatibility check for the real UltraLight model."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import shap
import torch

from evaluate import load_checkpoint
from xai.roi_wrapper import FixedROIMeanLogitWrapper
from xai.run_final_shap import (
    INPUT_SHAPES,
    SEED,
    canonicalize,
    eligible_test_indices,
    make_dataset,
    model_input,
    select_background_indices,
)
from xai.run_sen1_unet_smoke import streaming_gradient_shap


DATASET = "sen1floods11"
MODEL = "ultralight_vm_unet"
RUN_NAME = "ultralight_final_gpu_v1"
CHECKPOINT = Path(
    "outputs/ultralight_vm_unet/sen1floods11/ultralight_final_gpu_v1/"
    "checkpoints/ultralight_vm_unet_best.pt"
)
DATA_ROOT = Path("datasets/clean/Sen1Floods11_Clean")
EVALUATION = Path(
    "outputs/ultralight_vm_unet/sen1floods11/ultralight_final_gpu_v1/evaluation"
)
SMOKE_BACKGROUND_SIZE = 1
SMOKE_NSAMPLES = 1
RAW_LOGIT_RTOL = 1e-5
# Repeated float32 CUDA execution differed by at most a few micro-units near
# zero; 5e-6 is the smallest audited absolute tolerance that accepted all
# 262,144 logits while retaining the established 1e-5 relative tolerance.
RAW_LOGIT_ATOL = 5e-6


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the real Mamba compatibility smoke test")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")

    train = make_dataset(DATASET, DATA_ROOT, "train")
    # Use the first member of the established deterministic 16-background ordering.
    background_index = select_background_indices(DATASET, train)[0]
    background_sample = train[background_index]
    background = model_input(DATASET, background_sample).unsqueeze(0).to(device)
    if tuple(background.shape) != (SMOKE_BACKGROUND_SIZE, *INPUT_SHAPES[DATASET]):
        raise RuntimeError(f"Unexpected background shape: {tuple(background.shape)}")

    test = make_dataset(DATASET, DATA_ROOT, "test")
    test_index = eligible_test_indices(DATASET, test)[0]
    sample = test[test_index]
    sample_id = str(sample["sample_id"])
    explained = model_input(DATASET, sample).unsqueeze(0).to(device)
    roi = ((sample["mask"] > 0) & (sample["valid_mask"] > 0)).bool().to(device)
    if tuple(explained.shape) != (1, *INPUT_SHAPES[DATASET]) or not bool(roi.any().item()):
        raise RuntimeError("Unexpected explained-input shape or empty valid GT flood ROI")

    model, metadata = load_checkpoint(CHECKPOINT, MODEL, DATASET, device)
    with torch.no_grad():
        logits = model(explained)
    if tuple(logits.shape) != (1, 1, 512, 512) or not bool(torch.isfinite(logits).all().item()):
        raise RuntimeError(f"UltraLight did not return finite raw logits: {tuple(logits.shape)}")
    with np.load(EVALUATION / "predictions" / f"{sample_id}.npz", allow_pickle=False) as saved:
        saved_logits = np.asarray(saved["logits"], dtype=np.float32)
    recomputed = logits[0].detach().cpu().numpy().astype(np.float32)
    if not np.allclose(
        recomputed, saved_logits, rtol=RAW_LOGIT_RTOL, atol=RAW_LOGIT_ATOL
    ):
        raise RuntimeError(
            "Raw-logit compatibility check failed; maximum absolute difference="
            f"{float(np.max(np.abs(recomputed - saved_logits)))}; "
            f"rtol={RAW_LOGIT_RTOL}, atol={RAW_LOGIT_ATOL}"
        )

    wrapper = FixedROIMeanLogitWrapper(model, roi).to(device).eval()
    with torch.no_grad():
        target = float(wrapper(explained).item())
    if not np.isfinite(target):
        raise RuntimeError("Fixed-ROI mean raw-logit target is non-finite")

    explainer = shap.GradientExplainer(wrapper, background, batch_size=1)
    try:
        raw_values = streaming_gradient_shap(
            explainer, explained, SMOKE_NSAMPLES, SEED
        )
        torch.cuda.synchronize(device)
    finally:
        del explainer
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
    values = canonicalize(raw_values, INPUT_SHAPES[DATASET])
    if values.shape != INPUT_SHAPES[DATASET] or not np.isfinite(values).all():
        raise RuntimeError(f"Invalid SHAP result: shape={values.shape}")

    print(json.dumps({
        "status": "passed",
        "dataset": DATASET,
        "model": MODEL,
        "run_name": RUN_NAME,
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": metadata.get("epoch"),
        "device": str(device),
        "sample_id": sample_id,
        "background_sample_id": str(background_sample["sample_id"]),
        "smoke_background_size": SMOKE_BACKGROUND_SIZE,
        "smoke_nsamples": SMOKE_NSAMPLES,
        "raw_logits_shape": list(logits.shape),
        "target": "mean raw segmentation logit over valid GT flood ROI",
        "target_value": target,
        "shap_shape": list(values.shape),
        "all_shap_values_finite": True,
        "gradient_explainer_compatible": True,
        "real_mamba_cuda_backward_compatible": True,
        "output_files_written": False,
    }, indent=2))


if __name__ == "__main__":
    main()
