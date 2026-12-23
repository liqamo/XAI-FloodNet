from __future__ import annotations

import csv
import gc
import hashlib
import json
import platform
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch

from dataloaders.sen1floods11_dataset import Sen1Floods11Dataset
from evaluate import construct_model_input, load_checkpoint
from xai.roi_wrapper import FixedROIMeanLogitWrapper
from xai.run_phase1_smoke import (
    METHOD,
    PeakRSSMonitor,
    SEED,
    TARGET_FORMULA,
    canonicalize_shap,
    save_json,
    sha256_file,
    tensor_collection_sha256,
)


DATASET = "sen1floods11"
MODEL = "unet"
SAMPLE_COUNT = 1
BACKGROUND_SIZE = 16
NSAMPLES = 64
DATA_ROOT = Path("datasets/clean/Sen1Floods11_Clean")
CHECKPOINT = Path("outputs/unet/sen1floods11/paper_prelim_v1/checkpoints/unet_best.pt")
EVALUATION_DIR = Path("outputs/unet/sen1floods11/paper_prelim_v1/evaluation")
CHANNEL_NAMES = [
    "S2_B1", "S2_B2", "S2_B3", "S2_B4", "S2_B5", "S2_B6", "S2_B7",
    "S2_B8", "S2_B8A", "S2_B9", "S2_B10", "S2_B11", "S2_B12",
    "S1_VV", "S1_VH",
]
OUTPUT_ROOT = Path(
    "outputs/xai/sen1floods11/unet/paper_prelim_v1/gradient_explainer/"
    "mean_raw_logit_gt_flood_roi/smoke_test_final_config"
)


def streaming_gradient_shap(
    explainer: shap.GradientExplainer,
    sample: torch.Tensor,
    nsamples: int,
    rseed: int,
) -> np.ndarray:
    """Compute SHAP expected gradients one interpolation at a time.

    This follows SHAP 0.52.0's PyTorch GradientExplainer sampling equations but
    avoids its full ``[nsamples,C,H,W]`` input and delta work buffers.
    """
    internal = explainer.explainer
    if sample.shape[0] != 1 or internal.multi_input or internal.multi_output:
        raise ValueError("Streaming path requires one sample, one input, and one scalar output")
    if internal.local_smoothing != 0:
        raise ValueError("Streaming path requires local_smoothing=0")
    rng = np.random.RandomState(rseed)
    running_sum = np.zeros(sample.shape[1:], dtype=np.float64)
    for _ in range(nsamples):
        background_index = int(rng.choice(internal.data[0].shape[0]))
        interpolation = float(rng.uniform())
        reference = internal.model_inputs[0][background_index]
        explained = sample[0].clone().detach()
        interpolated = (
            interpolation * explained + (1.0 - interpolation) * reference.clone().detach()
        ).unsqueeze(0)
        gradient = internal.gradient(0, [interpolated])[0][0]
        delta = (explained - internal.data[0][background_index]).cpu().numpy()
        running_sum += gradient.astype(np.float64, copy=False) * delta.astype(np.float64, copy=False)
    return (running_sum / nsamples).astype(np.float32)


def stable_hash(value: str) -> str:
    return hashlib.sha256(f"{SEED}:{DATASET}:{value}".encode("utf-8")).hexdigest()


def country(sample_id: str) -> str:
    return sample_id.split("_", maxsplit=1)[0]


def select_country_balanced_background(dataset: Sen1Floods11Dataset) -> list[int]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, path in enumerate(dataset.tiles):
        grouped[country(path.name)].append(index)
    for name, indices in grouped.items():
        indices.sort(key=lambda index: (stable_hash(f"train:{dataset.tiles[index].name}"), dataset.tiles[index].name))
    countries = sorted(grouped, key=lambda name: (stable_hash(f"train-country:{name}"), name))
    selected: list[int] = []
    offset = 0
    while len(selected) < BACKGROUND_SIZE:
        added = False
        for name in countries:
            if offset < len(grouped[name]):
                selected.append(grouped[name][offset])
                added = True
                if len(selected) == BACKGROUND_SIZE:
                    break
        if not added:
            raise RuntimeError("Insufficient TRAIN samples for deterministic background")
        offset += 1
    return selected


def select_test(dataset: Sen1Floods11Dataset) -> tuple[int, dict[str, Any], int]:
    ranked = sorted(
        range(len(dataset)),
        key=lambda index: (stable_hash(f"test:{dataset.tiles[index].name}"), dataset.tiles[index].name),
    )
    for rank, index in enumerate(ranked, start=1):
        sample = dataset[index]
        roi = (sample["mask"] > 0) & (sample["valid_mask"] > 0)
        if bool(roi.any().item()):
            return index, sample, rank
    raise RuntimeError("No eligible Sen1Floods11 TEST sample has a valid flood ROI")


def contribution_rows(values: np.ndarray) -> list[dict[str, float | str | int]]:
    total = float(np.abs(values).sum())
    rows = []
    for index, (name, channel_values) in enumerate(zip(CHANNEL_NAMES, values, strict=True)):
        absolute = float(np.abs(channel_values).sum())
        rows.append({
            "channel_index": index,
            "channel": name,
            "signed_shap_sum": float(channel_values.sum()),
            "signed_shap_mean": float(channel_values.mean()),
            "mean_absolute_shap": float(np.abs(channel_values).mean()),
            "total_absolute_shap": absolute,
            "positive_attribution_mass": float(channel_values[channel_values > 0].sum()),
            "negative_attribution_mass": float(channel_values[channel_values < 0].sum()),
            "fraction_total_absolute_attribution": absolute / total if total else 0.0,
        })
    return rows


def modality_summary(values: np.ndarray) -> list[dict[str, float | str]]:
    total = float(np.abs(values).sum())
    groups = [("Sentinel-2", values[:13]), ("Sentinel-1", values[13:])]
    return [{
        "modality": name,
        "channel_indices": "0-12" if name == "Sentinel-2" else "13-14",
        "total_absolute_shap": float(np.abs(group).sum()),
        "fraction_total_absolute_attribution": float(np.abs(group).sum()) / total if total else 0.0,
        "signed_shap_sum": float(group.sum()),
    } for name, group in groups]


def save_figure(
    path: Path,
    input_image: np.ndarray,
    roi: np.ndarray,
    probability: np.ndarray,
    values: np.ndarray,
    rows: list[dict[str, float | str | int]],
) -> None:
    ranked = sorted(rows, key=lambda row: float(row["mean_absolute_shap"]), reverse=True)
    top_indices = [int(ranked[0]["channel_index"]), int(ranked[1]["channel_index"])]
    # Sentinel-2 display uses B4/B3/B2 (indices 3/2/1) with robust per-channel scaling.
    rgb = np.stack([input_image[3], input_image[2], input_image[1]], axis=-1)
    low, high = np.percentile(rgb, [2, 98], axis=(0, 1), keepdims=True)
    rgb = np.clip((rgb - low) / np.maximum(high - low, 1e-6), 0, 1)
    s1_display = input_image[13] - input_image[14]
    total_map = values.sum(axis=0)
    signed_maps = [total_map, values[top_indices[0]], values[top_indices[1]]]
    vmax = max(float(np.max(np.abs(item))) for item in signed_maps)
    vmax = vmax if vmax else 1.0

    fig, axes = plt.subplots(2, 4, figsize=(17, 9), constrained_layout=True)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("S2 RGB context (B4/B3/B2)")
    shown = axes[0, 1].imshow(s1_display, cmap="gray")
    axes[0, 1].set_title("S1 context (VV − VH)")
    fig.colorbar(shown, ax=axes[0, 1], fraction=0.046, pad=0.04)
    axes[0, 2].imshow(roi, cmap="gray", vmin=0, vmax=1)
    axes[0, 2].set_title("Fixed valid GT flood ROI")
    shown = axes[0, 3].imshow(probability, cmap="viridis", vmin=0, vmax=1)
    axes[0, 3].set_title("Raw flood probability (context)")
    fig.colorbar(shown, ax=axes[0, 3], fraction=0.046, pad=0.04)
    for axis, data, title in [
        (axes[1, 0], total_map, "Total signed SHAP"),
        (axes[1, 1], values[top_indices[0]], f"Top SHAP: {CHANNEL_NAMES[top_indices[0]]}"),
        (axes[1, 2], values[top_indices[1]], f"Second SHAP: {CHANNEL_NAMES[top_indices[1]]}"),
    ]:
        shown = axis.imshow(data, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        axis.set_title(title)
        fig.colorbar(shown, ax=axis, fraction=0.046, pad=0.04)
    axes[1, 3].barh(
        [str(row["channel"]) for row in reversed(ranked)],
        [float(row["fraction_total_absolute_attribution"]) for row in reversed(ranked)],
    )
    axes[1, 3].set_title("Channel absolute-attribution fraction")
    axes[1, 3].set_xlabel("Fraction")
    for axis in axes.flat[:7]:
        axis.axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Refusing to overwrite Sen1 U-Net XAI output: {OUTPUT_ROOT}")
    started = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    device = torch.device("cpu")

    train_dataset = Sen1Floods11Dataset(DATA_ROOT, split="train")
    background_indices = select_country_balanced_background(train_dataset)
    background_samples = [train_dataset[index] for index in background_indices]
    background_ids = [str(sample["sample_id"]) for sample in background_samples]
    background = torch.stack([
        construct_model_input(DATASET, {
            "s2": sample["s2"].unsqueeze(0), "s1": sample["s1"].unsqueeze(0),
        })[0] for sample in background_samples
    ]).to(device)
    del background_samples
    gc.collect()
    if background.shape != (16, 15, 512, 512) or background.dtype != torch.float32:
        raise ValueError(f"Invalid Sen1 background contract: {tuple(background.shape)}, {background.dtype}")

    test_dataset = Sen1Floods11Dataset(DATA_ROOT, split="test")
    _, sample, eligible_rank = select_test(test_dataset)
    sample_id = str(sample["sample_id"])
    test_input = construct_model_input(DATASET, {
        "s2": sample["s2"].unsqueeze(0), "s1": sample["s1"].unsqueeze(0),
    }).to(device)
    roi = ((sample["mask"] > 0) & (sample["valid_mask"] > 0)).to(device)
    if test_input.shape != (1, 15, 512, 512) or test_input.dtype != torch.float32:
        raise ValueError(f"Invalid Sen1 input contract: {tuple(test_input.shape)}, {test_input.dtype}")
    if not bool(torch.isfinite(test_input).all().item()) or not bool(roi.any().item()):
        raise ValueError("Sen1 input must be finite and ROI must be non-empty")

    model, checkpoint_metadata = load_checkpoint(CHECKPOINT, MODEL, DATASET, device)
    if model.training:
        raise RuntimeError("Sen1 U-Net is not in eval mode")
    parameter_hash_before = tensor_collection_sha256(model)
    roi_hash_before = hashlib.sha256(roi.cpu().numpy().tobytes()).hexdigest()
    with torch.no_grad():
        raw_logits = model(test_input)
    if raw_logits.shape != (1, 1, 512, 512) or not bool(torch.isfinite(raw_logits).all().item()):
        raise ValueError(f"Invalid raw output: {tuple(raw_logits.shape)}")
    with np.load(EVALUATION_DIR / "predictions" / f"{sample_id}.npz", allow_pickle=False) as saved:
        saved_logits = np.asarray(saved["logits"], dtype=np.float32)
    recomputed = raw_logits[0].detach().cpu().numpy().astype(np.float32)
    raw_bitwise_equal = bool(np.array_equal(recomputed, saved_logits))
    raw_matches = bool(np.allclose(recomputed, saved_logits, rtol=1e-5, atol=1e-6))
    max_abs_difference = float(np.max(np.abs(recomputed - saved_logits)))
    if not raw_matches:
        raise RuntimeError(f"Sen1 U-Net raw logits fail strict tolerance; max diff={max_abs_difference}")

    wrapper = FixedROIMeanLogitWrapper(model, roi).to(device).eval()
    with torch.no_grad():
        target_value = float(wrapper(test_input).item())
        background_outputs = [float(wrapper(item.unsqueeze(0)).item()) for item in background]
        background_expected = float(np.mean(background_outputs, dtype=np.float64))

    with PeakRSSMonitor() as memory:
        shap_started = time.perf_counter()
        explainer = shap.GradientExplainer(wrapper, background, batch_size=1)
        raw_shap = streaming_gradient_shap(explainer, test_input, NSAMPLES, SEED)
        shap_runtime = time.perf_counter() - shap_started
    canonical = canonicalize_shap(raw_shap, (15, 512, 512))
    if canonical.shape != (15, 512, 512) or not np.isfinite(canonical).all():
        raise ValueError("Sen1 canonical SHAP output is invalid")
    roi_hash_after = hashlib.sha256(wrapper.roi.cpu().numpy().tobytes()).hexdigest()
    parameter_hash_after = tensor_collection_sha256(model)
    if roi_hash_after != roi_hash_before:
        raise RuntimeError("Sen1 fixed ROI changed during SHAP")
    if parameter_hash_after != parameter_hash_before:
        raise RuntimeError("Sen1 U-Net parameters changed during SHAP")
    if model.training or wrapper.training:
        raise RuntimeError("Sen1 U-Net or wrapper left eval mode")

    rows = contribution_rows(canonical)
    modalities = modality_summary(canonical)
    shap_sum = float(canonical.sum(dtype=np.float64))
    residual = target_value - background_expected - shap_sum
    absolute_residual = abs(residual)
    relative_residual = absolute_residual / max(abs(target_value - background_expected), 1e-12)
    computational_runtime = time.perf_counter() - started
    output_dir = OUTPUT_ROOT / sample_id
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    output_dir.mkdir(parents=True, exist_ok=False)
    background_rule = (
        "Group TRAIN IDs by country prefix; rank countries and IDs within country by "
        "SHA256 with seed 42; select round-robin across countries until 16 IDs"
    )
    test_rule = (
        "Sort TEST IDs by SHA256('42:sen1floods11:test:<sample_id>'), tie-break by ID, "
        "take first sample with >=1 valid ground-truth flood pixel"
    )
    save_json(OUTPUT_ROOT / "background_manifest.json", {
        "dataset": DATASET, "split": "train", "seed": SEED,
        "selection_rule": background_rule, "ordered_sample_ids": background_ids,
        "countries": [country(sample_id) for sample_id in background_ids],
    })
    save_json(OUTPUT_ROOT / "test_sample_manifest.json", {
        "dataset": DATASET, "split": "test", "seed": SEED,
        "eligibility": "at least one valid ground-truth flood pixel",
        "selection_rule": test_rule, "eligible_hash_rank": eligible_rank,
        "ordered_sample_ids": [sample_id],
    })
    save_json(OUTPUT_ROOT / "channel_names.json", {
        "dataset": DATASET, "channel_order": CHANNEL_NAMES,
        "input_order": "13 normalized Sentinel-2 channels followed by 2 normalized Sentinel-1 channels",
        "dem_included": False,
    })
    np.savez_compressed(
        output_dir / "shap_values.npz", shap_values=canonical,
        dataset=np.asarray(DATASET), model=np.asarray(MODEL), sample_id=np.asarray(sample_id),
        shap_method=np.asarray(METHOD), target_definition=np.asarray(TARGET_FORMULA),
        channel_order=np.asarray(CHANNEL_NAMES), background_size=np.asarray(BACKGROUND_SIZE),
        nsamples=np.asarray(NSAMPLES), dem_included=np.asarray(False),
    )
    save_json(output_dir / "target.json", {
        "sample_id": sample_id, "definition": TARGET_FORMULA,
        "source": "fixed valid ground-truth flood ROI", "roi_pixel_count": int(roi.sum().item()),
        "roi_sha256": roi_hash_before, "raw_logit_target_value": target_value,
        "sigmoid_in_explained_function": False,
    })
    with (output_dir / "channel_contributions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "modality_contributions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(modalities[0].keys()))
        writer.writeheader()
        writer.writerows(modalities)
    save_json(output_dir / "additivity.json", {
        "target_value": target_value, "background_expected_value": background_expected,
        "shap_sum": shap_sum, "residual": residual, "absolute_residual": absolute_residual,
        "relative_residual_abs_over_abs_target_minus_expected": relative_residual,
        "exact_equality_required": False,
    })
    save_json(output_dir / "run_metadata.json", {
        "dataset": DATASET, "model": MODEL, "python_version": platform.python_version(),
        "python_executable": sys.executable, "pytorch_version": torch.__version__,
        "shap_version": shap.__version__, "numpy_version": np.__version__, "device": str(device),
        "checkpoint_path": str(CHECKPOINT), "checkpoint_sha256": sha256_file(CHECKPOINT),
        "checkpoint_epoch": checkpoint_metadata.get("epoch"), "seed": SEED,
        "background_size": BACKGROUND_SIZE, "background_ids": background_ids,
        "background_selection_rule": background_rule, "test_sample_id": sample_id,
        "test_selection_rule": test_rule, "input_shape": list(test_input.shape),
        "raw_output_shape": list(raw_logits.shape), "canonical_shap_shape": list(canonical.shape),
        "channel_order": CHANNEL_NAMES, "target_formula": TARGET_FORMULA,
        "roi_pixel_count": int(roi.sum().item()), "nsamples": NSAMPLES,
        "explainer_batch_size": 1, "pytorch_cpu_threads": torch.get_num_threads(),
        "gradient_explainer_execution": "streaming one interpolation at a time",
        "gradient_explainer_execution_reason": (
            "SHAP 0.52.0 eagerly allocates full [nsamples,C,H,W] input and float64 delta "
            "buffers; streaming uses the same expected-gradients sampling equation and 64 draws"
        ),
        "shap_runtime_seconds": shap_runtime,
        "total_computational_runtime_seconds": computational_runtime,
        "peak_process_rss_bytes": memory.peak, "dem_excluded": True,
        "postprocessing_excluded": True,
        "raw_inference_matches_saved_with_strict_tolerance": raw_matches,
        "raw_inference_bitwise_equal_to_saved": raw_bitwise_equal,
        "raw_inference_comparison_rtol": 1e-5, "raw_inference_comparison_atol": 1e-6,
        "raw_inference_max_absolute_difference": max_abs_difference,
        "roi_unchanged": roi_hash_after == roi_hash_before,
        "model_parameters_unchanged": parameter_hash_after == parameter_hash_before,
        "model_eval_after_shap": not model.training,
        "modality_contributions": modalities,
    })
    probability = torch.sigmoid(raw_logits[0, 0]).cpu().numpy()
    save_figure(output_dir / "overview.png", test_input[0].cpu().numpy(), roi[0].cpu().numpy(), probability, canonical, rows)
    ranking = sorted(rows, key=lambda row: float(row["mean_absolute_shap"]), reverse=True)
    print(json.dumps({
        "sample_id": sample_id, "background_ids": background_ids,
        "input_shape": list(test_input.shape), "raw_output_shape": list(raw_logits.shape),
        "shap_shape": list(canonical.shape), "roi_pixel_count": int(roi.sum().item()),
        "raw_inference_matches_saved": raw_matches, "raw_inference_bitwise_equal": raw_bitwise_equal,
        "raw_inference_max_absolute_difference": max_abs_difference,
        "target_value": target_value, "background_expected_value": background_expected,
        "shap_sum": shap_sum, "absolute_residual": absolute_residual,
        "relative_residual": relative_residual, "channel_ranking": ranking,
        "modality_contributions": modalities, "shap_runtime_seconds": shap_runtime,
        "total_computational_runtime_seconds": computational_runtime,
        "peak_process_rss_bytes": memory.peak, "output_directory": str(output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
