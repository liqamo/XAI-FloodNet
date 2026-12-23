from __future__ import annotations

import csv
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import shap
import torch

from dataloaders.sturm_flood_dataset import STURMFloodDataset
from evaluate import construct_model_input, load_checkpoint
from xai.roi_wrapper import FixedROIMeanLogitWrapper
from xai.run_phase1_smoke import (
    CHANNEL_NAMES,
    DATA_ROOT,
    DATASET,
    METHOD,
    PeakRSSMonitor,
    SEED,
    TARGET_FORMULA,
    canonicalize_shap,
    channel_rows,
    create_figure,
    save_json,
    sha256_file,
    tensor_collection_sha256,
)


MODEL = "swin_unet"
SAMPLE_ID = "EMSR501_AOI01_02_06_1_2"
BACKGROUND_SIZE = 16
NSAMPLES = 64
CHECKPOINT = Path("outputs/swin_unet/sturmflood/paper_prelim_v1/checkpoints/swin_unet_best.pt")
EVALUATION_DIR = Path("outputs/swin_unet/sturmflood/paper_prelim_v1/evaluation")
FROZEN_BACKGROUND_MANIFEST = Path(
    "outputs/xai/sturmflood/unet/paper_prelim_v1/gradient_explainer/"
    "mean_raw_logit_gt_flood_roi/final_config_stability/background_manifest.json"
)
UNET_RESULT_DIR = Path(
    "outputs/xai/sturmflood/unet/paper_prelim_v1/gradient_explainer/"
    "mean_raw_logit_gt_flood_roi/final_config_stability"
) / SAMPLE_ID
OUTPUT_ROOT = Path(
    "outputs/xai/sturmflood/swin_unet/paper_prelim_v1/gradient_explainer/"
    "mean_raw_logit_gt_flood_roi/smoke_test_final_config"
)
OUTPUT_DIR = OUTPUT_ROOT / SAMPLE_ID


def map_similarity(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    left_flat = left.astype(np.float64, copy=False).ravel()
    right_flat = right.astype(np.float64, copy=False).ravel()
    correlation = float(np.corrcoef(left_flat, right_flat)[0, 1])
    denominator = float(np.linalg.norm(left_flat) * np.linalg.norm(right_flat))
    cosine = float(np.dot(left_flat, right_flat) / denominator) if denominator else 0.0
    active = (left_flat != 0) | (right_flat != 0)
    sign_agreement = float(np.mean(np.sign(left_flat[active]) == np.sign(right_flat[active])))
    return {
        "pearson_correlation": correlation,
        "cosine_similarity": cosine,
        "sign_agreement_fraction": sign_agreement,
    }


def read_contributions(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    conflicts = [path for path in (OUTPUT_ROOT / "background_manifest.json", OUTPUT_DIR) if path.exists()]
    if conflicts:
        raise FileExistsError(f"Refusing to overwrite Swin-U-Net XAI artifacts: {conflicts}")
    if not FROZEN_BACKGROUND_MANIFEST.is_file():
        raise FileNotFoundError(f"Frozen STURM background manifest missing: {FROZEN_BACKGROUND_MANIFEST}")
    if not UNET_RESULT_DIR.is_dir():
        raise FileNotFoundError(f"U-Net comparison result missing: {UNET_RESULT_DIR}")

    started = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")

    frozen_manifest = json.loads(FROZEN_BACKGROUND_MANIFEST.read_text(encoding="utf-8"))
    background_ids = list(frozen_manifest["ordered_sample_ids"])
    if len(background_ids) != BACKGROUND_SIZE or len(set(background_ids)) != BACKGROUND_SIZE:
        raise ValueError("Frozen background manifest must contain exactly 16 unique ordered IDs")
    train_dataset = STURMFloodDataset(DATA_ROOT, split="train")
    train_by_id = {path.name: index for index, path in enumerate(train_dataset.samples)}
    missing = [sample_id for sample_id in background_ids if sample_id not in train_by_id]
    if missing:
        raise KeyError(f"Frozen TRAIN background IDs are missing: {missing}")
    background_samples = [train_dataset[train_by_id[sample_id]] for sample_id in background_ids]
    background = torch.stack([
        construct_model_input(DATASET, {"image": sample["image"].unsqueeze(0)})[0]
        for sample in background_samples
    ]).to(device)
    if background.shape != (BACKGROUND_SIZE, 2, 128, 128):
        raise ValueError(f"Unexpected background shape {tuple(background.shape)}")

    test_dataset = STURMFloodDataset(DATA_ROOT, split="test")
    test_by_id = {path.name: index for index, path in enumerate(test_dataset.samples)}
    if SAMPLE_ID not in test_by_id:
        raise KeyError(f"Frozen TEST sample is missing: {SAMPLE_ID}")
    sample = test_dataset[test_by_id[SAMPLE_ID]]
    test_input = construct_model_input(DATASET, {"image": sample["image"].unsqueeze(0)}).to(device)
    roi = ((sample["mask"] > 0) & (sample["valid_mask"] > 0)).to(device)
    if test_input.shape != (1, 2, 128, 128) or test_input.dtype != torch.float32:
        raise ValueError(f"Unexpected input contract: {tuple(test_input.shape)}, {test_input.dtype}")
    if not bool(torch.isfinite(test_input).all().item()) or not bool(roi.any().item()):
        raise ValueError("Input must be finite and fixed ROI must be non-empty")

    model, checkpoint_metadata = load_checkpoint(CHECKPOINT, MODEL, DATASET, device)
    if model.training:
        raise RuntimeError("Swin-U-Net is not in eval mode")
    parameter_hash_before = tensor_collection_sha256(model)
    roi_hash_before = hashlib.sha256(roi.cpu().numpy().tobytes()).hexdigest()
    with torch.no_grad():
        raw_logits = model(test_input)
    if raw_logits.shape != (1, 1, 128, 128) or not bool(torch.isfinite(raw_logits).all().item()):
        raise ValueError(f"Invalid Swin-U-Net raw output: {tuple(raw_logits.shape)}")
    with np.load(EVALUATION_DIR / "predictions" / f"{SAMPLE_ID}.npz", allow_pickle=False) as saved:
        saved_logits = np.asarray(saved["logits"], dtype=np.float32)
    recomputed = raw_logits[0].detach().cpu().numpy().astype(np.float32)
    raw_bitwise_equal = bool(np.array_equal(recomputed, saved_logits))
    raw_matches = bool(np.allclose(recomputed, saved_logits, rtol=1e-6, atol=2e-6))
    max_abs_difference = float(np.max(np.abs(recomputed - saved_logits)))
    if not raw_matches:
        raise RuntimeError(
            "Swin raw logits fail strict numerical agreement "
            f"(rtol=1e-6, atol=2e-6); max diff={max_abs_difference}"
        )

    wrapper = FixedROIMeanLogitWrapper(model, roi).to(device).eval()
    with torch.no_grad():
        target_value = float(wrapper(test_input).item())
        background_outputs = [float(wrapper(item.unsqueeze(0)).item()) for item in background]
        background_expected = float(np.mean(background_outputs, dtype=np.float64))

    with PeakRSSMonitor() as memory:
        shap_started = time.perf_counter()
        explainer = shap.GradientExplainer(wrapper, background, batch_size=1)
        raw_shap = explainer.shap_values(test_input, nsamples=NSAMPLES, rseed=SEED)
        shap_runtime = time.perf_counter() - shap_started
    canonical = canonicalize_shap(raw_shap, (2, 128, 128))
    if canonical.shape != (2, 128, 128) or not np.isfinite(canonical).all():
        raise ValueError("Swin canonical SHAP output is invalid")

    roi_hash_after = hashlib.sha256(wrapper.roi.cpu().numpy().tobytes()).hexdigest()
    parameter_hash_after = tensor_collection_sha256(model)
    if roi_hash_after != roi_hash_before:
        raise RuntimeError("Fixed ROI changed during Swin SHAP")
    if parameter_hash_after != parameter_hash_before:
        raise RuntimeError("Swin-U-Net parameters changed during SHAP")
    if model.training or wrapper.training:
        raise RuntimeError("Swin-U-Net or scalar wrapper left eval mode")

    shap_sum = float(canonical.sum(dtype=np.float64))
    residual = target_value - background_expected - shap_sum
    absolute_residual = abs(residual)
    relative_residual = absolute_residual / max(abs(target_value - background_expected), 1e-12)
    rows = channel_rows(canonical)
    probabilities = torch.sigmoid(raw_logits[0, 0]).cpu().numpy()
    raw_behavior = {
        "mean_raw_logit_all_pixels": float(raw_logits.mean().item()),
        "mean_probability_all_pixels": float(probabilities.mean()),
        "mean_probability_in_fixed_roi": float(probabilities[roi[0].cpu().numpy()].mean()),
        "predicted_flood_pixel_count_at_context_threshold_0_5": int((probabilities >= 0.5).sum()),
        "threshold_used_in_explained_function": False,
    }

    with np.load(UNET_RESULT_DIR / "shap_values.npz", allow_pickle=False) as unet_file:
        unet_shap = np.asarray(unet_file["shap_values"], dtype=np.float32)
    unet_rows = read_contributions(UNET_RESULT_DIR / "channel_contributions.csv")
    unet_fractions = {
        row["channel"]: float(row["fraction_total_absolute_attribution"]) for row in unet_rows
    }
    swin_fractions = {
        str(row["channel"]): float(row["fraction_total_absolute_attribution"]) for row in rows
    }
    unet_target = json.loads((UNET_RESULT_DIR / "target.json").read_text(encoding="utf-8"))[
        "raw_logit_target_value"
    ]
    unet_metadata = json.loads((UNET_RESULT_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    unet_saved_path = Path("outputs/unet/sturmflood/paper_prelim_v1/evaluation/predictions") / f"{SAMPLE_ID}.npz"
    with np.load(unet_saved_path, allow_pickle=False) as unet_saved:
        unet_logits = np.asarray(unet_saved["logits"], dtype=np.float32)[0]
    unet_probabilities = 1.0 / (1.0 + np.exp(-unet_logits))
    comparison = {
        "same_sample": SAMPLE_ID,
        "same_roi_sha256": roi_hash_before,
        "same_ordered_background_ids": background_ids == unet_metadata["background_ids"],
        "unet_dominant_channel": max(unet_fractions, key=unet_fractions.get),
        "swin_unet_dominant_channel": max(swin_fractions, key=swin_fractions.get),
        "channel_attribution_fractions": {
            name: {"unet": unet_fractions[name], "swin_unet": swin_fractions[name]}
            for name in CHANNEL_NAMES
        },
        "spatial_attribution_similarity": {
            "channel_0": map_similarity(unet_shap[0], canonical[0]),
            "channel_1": map_similarity(unet_shap[1], canonical[1]),
            "total_signed_spatial_map": map_similarity(unet_shap.sum(axis=0), canonical.sum(axis=0)),
        },
        "target_value": {"unet": float(unet_target), "swin_unet": target_value},
        "raw_prediction_behavior": {
            "unet": {
                "mean_raw_logit_all_pixels": float(unet_logits.mean()),
                "mean_probability_all_pixels": float(unet_probabilities.mean()),
                "mean_probability_in_fixed_roi": float(unet_probabilities[roi[0].cpu().numpy()].mean()),
                "predicted_flood_pixel_count_at_context_threshold_0_5": int(
                    (unet_probabilities >= 0.5).sum()
                ),
            },
            "swin_unet": raw_behavior,
        },
    }
    computational_runtime = time.perf_counter() - started

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    save_json(OUTPUT_ROOT / "background_manifest.json", {
        **frozen_manifest,
        "source_manifest": str(FROZEN_BACKGROUND_MANIFEST),
        "frozen_without_reselection": True,
    })
    save_json(OUTPUT_ROOT / "test_sample_manifest.json", {
        "dataset": DATASET, "split": "test", "seed": SEED,
        "selection_rule": "Frozen from STURM U-Net stability smoke test; no reselection",
        "ordered_sample_ids": [SAMPLE_ID],
    })
    save_json(OUTPUT_ROOT / "channel_names.json", {
        "dataset": DATASET, "channel_order": CHANNEL_NAMES,
        "semantics": "Raster array order; VV/VH identities are not independently asserted",
        "dem_included": False,
    })
    np.savez_compressed(
        OUTPUT_DIR / "shap_values.npz", shap_values=canonical,
        dataset=np.asarray(DATASET), model=np.asarray(MODEL), sample_id=np.asarray(SAMPLE_ID),
        shap_method=np.asarray(METHOD), target_definition=np.asarray(TARGET_FORMULA),
        channel_order=np.asarray(CHANNEL_NAMES), background_size=np.asarray(BACKGROUND_SIZE),
        nsamples=np.asarray(NSAMPLES), dem_included=np.asarray(False),
    )
    save_json(OUTPUT_DIR / "target.json", {
        "sample_id": SAMPLE_ID, "definition": TARGET_FORMULA,
        "source": "fixed valid ground-truth flood ROI", "roi_pixel_count": int(roi.sum().item()),
        "roi_sha256": roi_hash_before, "raw_logit_target_value": target_value,
        "sigmoid_in_explained_function": False,
    })
    with (OUTPUT_DIR / "channel_contributions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    save_json(OUTPUT_DIR / "additivity.json", {
        "target_value": target_value, "background_expected_value": background_expected,
        "shap_sum": shap_sum, "residual": residual, "absolute_residual": absolute_residual,
        "relative_residual_abs_over_abs_target_minus_expected": relative_residual,
        "exact_equality_required": False,
    })
    save_json(OUTPUT_DIR / "model_comparison.json", comparison)
    save_json(OUTPUT_DIR / "run_metadata.json", {
        "dataset": DATASET, "model": MODEL, "python_version": platform.python_version(),
        "python_executable": sys.executable, "pytorch_version": torch.__version__,
        "shap_version": shap.__version__, "numpy_version": np.__version__, "device": str(device),
        "checkpoint_path": str(CHECKPOINT), "checkpoint_sha256": sha256_file(CHECKPOINT),
        "checkpoint_epoch": checkpoint_metadata.get("epoch"), "seed": SEED,
        "background_size": BACKGROUND_SIZE, "background_ids": background_ids,
        "background_source_manifest": str(FROZEN_BACKGROUND_MANIFEST),
        "test_sample_id": SAMPLE_ID, "input_shape": list(test_input.shape),
        "raw_output_shape": list(raw_logits.shape), "canonical_shap_shape": list(canonical.shape),
        "target_formula": TARGET_FORMULA, "roi_pixel_count": int(roi.sum().item()),
        "nsamples": NSAMPLES, "explainer_batch_size": 1,
        "shap_runtime_seconds": shap_runtime,
        "total_computational_runtime_seconds": computational_runtime,
        "peak_process_rss_bytes": memory.peak, "dem_excluded": True,
        "postprocessing_excluded": True,
        "raw_inference_matches_saved_with_strict_tolerance": raw_matches,
        "raw_inference_bitwise_equal_to_saved": raw_bitwise_equal,
        "raw_inference_comparison_rtol": 1e-6,
        "raw_inference_comparison_atol": 2e-6,
        "raw_inference_max_absolute_difference": max_abs_difference,
        "roi_unchanged": roi_hash_after == roi_hash_before,
        "model_parameters_unchanged": parameter_hash_after == parameter_hash_before,
        "model_eval_after_shap": not model.training,
        "raw_prediction_behavior": raw_behavior,
    })
    create_figure(
        OUTPUT_DIR / "overview.png", test_input[0].cpu().numpy(), roi[0].cpu().numpy(),
        probabilities, canonical,
    )
    print(json.dumps({
        "sample_id": SAMPLE_ID, "background_ids": background_ids,
        "roi_pixel_count": int(roi.sum().item()), "target_value": target_value,
        "background_expected_value": background_expected, "shap_sum": shap_sum,
        "absolute_residual": absolute_residual, "relative_residual": relative_residual,
        "channel_contributions": rows, "raw_prediction_behavior": raw_behavior,
        "model_comparison": comparison, "shap_runtime_seconds": shap_runtime,
        "total_computational_runtime_seconds": computational_runtime,
        "peak_process_rss_bytes": memory.peak,
        "raw_inference_matches_saved_with_strict_tolerance": raw_matches,
        "raw_inference_bitwise_equal_to_saved": raw_bitwise_equal,
        "raw_inference_max_absolute_difference": max_abs_difference,
        "output_directory": str(OUTPUT_DIR),
    }, indent=2))


if __name__ == "__main__":
    main()
