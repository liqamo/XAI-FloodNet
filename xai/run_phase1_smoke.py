from __future__ import annotations

import csv
import hashlib
import json
import platform
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import shap
import torch

from dataloaders.sturm_flood_dataset import STURMFloodDataset
from evaluate import construct_model_input, load_checkpoint
from xai.roi_wrapper import FixedROIMeanLogitWrapper


SEED = 42
DATASET = "sturmflood"
MODEL = "unet"
RUN_NAME = "paper_prelim_v1"
METHOD = "GradientExplainer"
TARGET_NAME = "mean_raw_logit_gt_flood_roi"
TARGET_FORMULA = "mean(raw_flood_logit[h,w] for valid ground-truth flood pixels)"
NSAMPLES = 8
CHANNEL_NAMES = ["channel_0", "channel_1"]
DATA_ROOT = Path("datasets/clean/STURM-FLOOD-Clean")
CHECKPOINT = Path("outputs/unet/sturmflood/paper_prelim_v1/checkpoints/unet_best.pt")
EVALUATION_DIR = Path("outputs/unet/sturmflood/paper_prelim_v1/evaluation")
BASE_OUTPUT = (
    Path("outputs/xai/sturmflood/unet/paper_prelim_v1")
    / "gradient_explainer"
    / TARGET_NAME
)


class PeakRSSMonitor:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self) -> None:
        while not self.stop_event.wait(0.05):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self) -> "PeakRSSMonitor":
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_event.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def stable_rank(sample_id: str, split: str) -> str:
    payload = f"{SEED}:{DATASET}:{split}:{sample_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_collection_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def select_background(dataset: STURMFloodDataset) -> list[int]:
    ranked = sorted(
        range(len(dataset)),
        key=lambda index: (stable_rank(dataset.samples[index].name, "train"), dataset.samples[index].name),
    )
    return ranked[:4]


def select_test_sample(dataset: STURMFloodDataset) -> tuple[int, dict[str, Any]]:
    ranked = sorted(
        range(len(dataset)),
        key=lambda index: (stable_rank(dataset.samples[index].name, "test"), dataset.samples[index].name),
    )
    for rank, index in enumerate(ranked, start=1):
        sample = dataset[index]
        roi = (sample["mask"] > 0) & (sample["valid_mask"] > 0)
        if bool(roi.any().item()):
            return index, sample
    raise RuntimeError("No eligible TEST sample contains a valid ground-truth flood pixel")


def canonicalize_shap(values: Any, expected_shape: tuple[int, int, int]) -> np.ndarray:
    if isinstance(values, list):
        if len(values) != 1:
            raise ValueError(f"Expected one SHAP output, found {len(values)}")
        values = values[0]
    array = np.asarray(values)
    candidates = [array]
    if array.ndim > 0 and array.shape[0] == 1:
        candidates.append(array[0])
    if array.ndim > 0 and array.shape[-1] == 1:
        candidates.append(array[..., 0])
        if array.shape[0] == 1:
            candidates.append(array[0, ..., 0])
    for candidate in candidates:
        if candidate.shape == expected_shape:
            return np.asarray(candidate, dtype=np.float32)
    raise ValueError(
        f"Could not canonicalize SHAP shape {array.shape} to {expected_shape}"
    )


def channel_rows(shap_values: np.ndarray) -> list[dict[str, float | str]]:
    total_abs_all = float(np.abs(shap_values).sum())
    rows = []
    for name, values in zip(CHANNEL_NAMES, shap_values, strict=True):
        total_abs = float(np.abs(values).sum())
        rows.append({
            "channel": name,
            "signed_shap_sum": float(values.sum()),
            "signed_shap_mean": float(values.mean()),
            "mean_absolute_shap": float(np.abs(values).mean()),
            "total_absolute_shap": total_abs,
            "positive_attribution_mass": float(values[values > 0].sum()),
            "negative_attribution_mass": float(values[values < 0].sum()),
            "fraction_total_absolute_attribution": total_abs / total_abs_all if total_abs_all else 0.0,
        })
    return rows


def save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def create_figure(
    path: Path,
    image: np.ndarray,
    roi: np.ndarray,
    probability: np.ndarray,
    shap_values: np.ndarray,
) -> None:
    total = shap_values.sum(axis=0)
    signed = [shap_values[0], shap_values[1], total]
    vmax = max(float(np.max(np.abs(value))) for value in signed)
    vmax = vmax if vmax > 0 else 1.0
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    panels = [
        (image[0], "Input channel_0", "gray", None, None),
        (image[1], "Input channel_1", "gray", None, None),
        (roi, "Fixed GT flood ROI", "gray", 0, 1),
        (probability, "Raw flood probability (context)", "viridis", 0, 1),
        (shap_values[0], "Signed SHAP channel_0", "coolwarm", -vmax, vmax),
        (shap_values[1], "Signed SHAP channel_1", "coolwarm", -vmax, vmax),
        (total, "Total signed SHAP", "coolwarm", -vmax, vmax),
    ]
    for axis, (data, title, cmap, vmin, vmax_panel) in zip(axes.flat, panels, strict=False):
        shown = axis.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax_panel)
        axis.set_title(title)
        axis.axis("off")
        fig.colorbar(shown, ax=axis, fraction=0.046, pad=0.04)
    axes.flat[-1].axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    started = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")

    train_dataset = STURMFloodDataset(DATA_ROOT, split="train")
    test_dataset = STURMFloodDataset(DATA_ROOT, split="test")
    background_indices = select_background(train_dataset)
    background_samples = [train_dataset[index] for index in background_indices]
    background_ids = [str(sample["sample_id"]) for sample in background_samples]
    background = torch.stack(
        [construct_model_input(DATASET, {"image": sample["image"].unsqueeze(0)})[0]
         for sample in background_samples]
    ).to(device)

    _, test_sample = select_test_sample(test_dataset)
    sample_id = str(test_sample["sample_id"])
    test_input = construct_model_input(
        DATASET, {"image": test_sample["image"].unsqueeze(0)}
    ).to(device)
    roi = ((test_sample["mask"] > 0) & (test_sample["valid_mask"] > 0)).to(device)

    smoke_dir = BASE_OUTPUT / "smoke_test" / sample_id
    intended = [
        BASE_OUTPUT / "background_manifest.json",
        BASE_OUTPUT / "test_sample_manifest.json",
        BASE_OUTPUT / "channel_names.json",
        smoke_dir,
    ]
    conflicts = [str(path) for path in intended if path.exists()]
    if conflicts:
        raise FileExistsError(f"Refusing to overwrite existing XAI artifacts: {conflicts}")

    if test_input.shape != (1, 2, 128, 128) or test_input.dtype != torch.float32:
        raise ValueError(f"Unexpected input contract: {test_input.shape}, {test_input.dtype}")
    if not bool(torch.isfinite(test_input).all().item()):
        raise ValueError("Selected model input contains non-finite values")

    model, checkpoint_metadata = load_checkpoint(CHECKPOINT, MODEL, DATASET, device)
    if model.training:
        raise RuntimeError("Loaded model is not in eval mode")
    parameter_hash_before = tensor_collection_sha256(model)
    roi_hash_before = hashlib.sha256(roi.cpu().numpy().tobytes()).hexdigest()

    with torch.no_grad():
        raw_logits = model(test_input)
    if raw_logits.shape != (1, 1, 128, 128):
        raise ValueError(f"Unexpected raw output shape {tuple(raw_logits.shape)}")
    if not bool(torch.isfinite(raw_logits).all().item()):
        raise ValueError("Raw output contains non-finite values")

    saved_path = EVALUATION_DIR / "predictions" / f"{sample_id}.npz"
    with np.load(saved_path, allow_pickle=False) as saved:
        saved_logits = np.asarray(saved["logits"], dtype=np.float32)
    recomputed = raw_logits[0].detach().cpu().numpy().astype(np.float32)
    raw_matches = bool(np.allclose(recomputed, saved_logits, rtol=1e-5, atol=1e-6))
    max_abs_difference = float(np.max(np.abs(recomputed - saved_logits)))
    if not raw_matches:
        raise RuntimeError(
            f"Raw inference mismatch for {sample_id}; max abs difference={max_abs_difference}"
        )

    wrapper = FixedROIMeanLogitWrapper(model, roi).to(device).eval()
    with torch.no_grad():
        target_value = float(wrapper(test_input).item())
        background_expected = float(wrapper(background).mean().item())

    with PeakRSSMonitor() as memory:
        shap_started = time.perf_counter()
        explainer = shap.GradientExplainer(wrapper, background, batch_size=1)
        values = explainer.shap_values(test_input, nsamples=NSAMPLES, rseed=SEED)
        shap_runtime = time.perf_counter() - shap_started

    canonical = canonicalize_shap(values, (2, 128, 128))
    if not np.isfinite(canonical).all():
        raise ValueError("SHAP result contains non-finite values")
    if canonical.shape[0] != 2:
        raise ValueError("SHAP result does not contain exactly two model channels")

    roi_hash_after = hashlib.sha256(wrapper.roi.cpu().numpy().tobytes()).hexdigest()
    parameter_hash_after = tensor_collection_sha256(model)
    if roi_hash_after != roi_hash_before:
        raise RuntimeError("Fixed ROI changed during SHAP")
    if parameter_hash_after != parameter_hash_before:
        raise RuntimeError("Model parameters changed during SHAP")

    shap_sum = float(canonical.sum(dtype=np.float64))
    residual = target_value - background_expected - shap_sum
    explained_difference = target_value - background_expected
    relative_residual = abs(residual) / max(abs(explained_difference), 1e-12)
    rows = channel_rows(canonical)
    runtime = time.perf_counter() - started

    BASE_OUTPUT.mkdir(parents=True, exist_ok=True)
    smoke_dir.mkdir(parents=True, exist_ok=False)
    background_rule = (
        "Sort TRAIN IDs by SHA256('42:sturmflood:train:<sample_id>'), "
        "tie-break by sample ID, take first 4"
    )
    test_rule = (
        "Sort TEST IDs by SHA256('42:sturmflood:test:<sample_id>'), tie-break by "
        "sample ID, take first sample with >=1 valid ground-truth flood pixel"
    )
    save_json(BASE_OUTPUT / "background_manifest.json", {
        "dataset": DATASET, "split": "train", "seed": SEED,
        "selection_rule": background_rule, "ordered_sample_ids": background_ids,
    })
    save_json(BASE_OUTPUT / "test_sample_manifest.json", {
        "dataset": DATASET, "split": "test", "seed": SEED,
        "eligibility": "at least one valid ground-truth flood pixel",
        "selection_rule": test_rule, "ordered_sample_ids": [sample_id],
    })
    save_json(BASE_OUTPUT / "channel_names.json", {
        "dataset": DATASET, "channel_order": CHANNEL_NAMES,
        "semantics": "Raster array order; VV/VH identities are not independently asserted",
        "dem_included": False,
    })
    np.savez_compressed(
        smoke_dir / "shap_values.npz",
        shap_values=canonical,
        dataset=np.asarray(DATASET), model=np.asarray(MODEL), sample_id=np.asarray(sample_id),
        shap_method=np.asarray(METHOD), target_definition=np.asarray(TARGET_FORMULA),
        channel_order=np.asarray(CHANNEL_NAMES), dem_included=np.asarray(False),
    )
    save_json(smoke_dir / "target.json", {
        "sample_id": sample_id, "definition": TARGET_FORMULA,
        "source": "fixed valid ground-truth flood ROI", "roi_pixel_count": int(roi.sum().item()),
        "roi_sha256": roi_hash_before, "raw_logit_target_value": target_value,
        "sigmoid_in_explained_function": False,
    })
    with (smoke_dir / "channel_contributions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    save_json(smoke_dir / "additivity.json", {
        "target_value": target_value, "background_expected_value": background_expected,
        "shap_sum": shap_sum, "residual": residual,
        "relative_residual_abs_over_abs_target_minus_expected": relative_residual,
        "exact_equality_required": False,
    })
    checkpoint_hash = sha256_file(CHECKPOINT)
    save_json(smoke_dir / "run_metadata.json", {
        "dataset": DATASET, "model": MODEL, "run_name": RUN_NAME,
        "python_version": platform.python_version(), "python_executable": sys.executable,
        "pytorch_version": torch.__version__, "shap_version": shap.__version__,
        "numpy_version": np.__version__, "device": str(device),
        "checkpoint_path": str(CHECKPOINT), "checkpoint_sha256": checkpoint_hash,
        "checkpoint_epoch": checkpoint_metadata.get("epoch"), "seed": SEED,
        "background_ids": background_ids, "background_selection_rule": background_rule,
        "test_sample_id": sample_id, "test_selection_rule": test_rule,
        "input_shape": list(test_input.shape), "raw_output_shape": list(raw_logits.shape),
        "canonical_shap_shape": list(canonical.shape), "target_formula": TARGET_FORMULA,
        "roi_pixel_count": int(roi.sum().item()), "nsamples": NSAMPLES,
        "explainer_batch_size": 1, "shap_runtime_seconds": shap_runtime,
        "total_runtime_seconds": runtime, "peak_process_rss_bytes": memory.peak,
        "dem_excluded": True, "postprocessing_excluded": True,
        "raw_inference_matches_saved": raw_matches,
        "raw_inference_max_absolute_difference": max_abs_difference,
        "roi_unchanged": roi_hash_after == roi_hash_before,
        "model_parameters_unchanged": parameter_hash_after == parameter_hash_before,
    })
    probability = torch.sigmoid(raw_logits[0, 0]).cpu().numpy()
    create_figure(
        smoke_dir / "overview.png", test_input[0].cpu().numpy(),
        roi[0].cpu().numpy(), probability, canonical,
    )
    print(json.dumps({
        "sample_id": sample_id, "background_ids": background_ids,
        "roi_pixel_count": int(roi.sum().item()), "target_value": target_value,
        "background_expected_value": background_expected, "shap_sum": shap_sum,
        "residual": residual, "relative_residual": relative_residual,
        "channel_contributions": rows, "shap_runtime_seconds": shap_runtime,
        "total_runtime_seconds": runtime, "peak_process_rss_bytes": memory.peak,
        "raw_inference_matches_saved": raw_matches,
        "raw_inference_max_absolute_difference": max_abs_difference,
        "output_directory": str(smoke_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
