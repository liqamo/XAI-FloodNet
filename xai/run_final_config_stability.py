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
    BASE_OUTPUT,
    CHANNEL_NAMES,
    CHECKPOINT,
    DATA_ROOT,
    DATASET,
    EVALUATION_DIR,
    METHOD,
    MODEL,
    PeakRSSMonitor,
    SEED,
    TARGET_FORMULA,
    canonicalize_shap,
    channel_rows,
    create_figure,
    save_json,
    sha256_file,
    stable_rank,
    tensor_collection_sha256,
)


SAMPLE_ID = "EMSR501_AOI01_02_06_1_2"
BACKGROUND_SIZE = 16
NSAMPLES = 64
STABILITY_ROOT = BASE_OUTPUT / "final_config_stability"
OUTPUT_DIR = STABILITY_ROOT / SAMPLE_ID
PREVIOUS_DIR = BASE_OUTPUT / "smoke_test" / SAMPLE_ID


def spatial_metrics(previous: np.ndarray, current: np.ndarray) -> dict[str, object]:
    def metrics(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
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

    return {
        "channel_0": metrics(previous[0], current[0]),
        "channel_1": metrics(previous[1], current[1]),
        "total_signed_spatial_map": metrics(previous.sum(axis=0), current.sum(axis=0)),
    }


def main() -> None:
    if OUTPUT_DIR.exists() or STABILITY_ROOT.joinpath("background_manifest.json").exists():
        raise FileExistsError(f"Refusing to overwrite final stability artifacts under {STABILITY_ROOT}")
    if not PREVIOUS_DIR.is_dir():
        raise FileNotFoundError(f"Previous Phase 1 smoke output not found: {PREVIOUS_DIR}")

    started = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")

    train_dataset = STURMFloodDataset(DATA_ROOT, split="train")
    ranked_background = sorted(
        range(len(train_dataset)),
        key=lambda index: (
            stable_rank(train_dataset.samples[index].name, "train"),
            train_dataset.samples[index].name,
        ),
    )
    background_samples = [train_dataset[index] for index in ranked_background[:BACKGROUND_SIZE]]
    background_ids = [str(sample["sample_id"]) for sample in background_samples]
    background = torch.stack([sample["image"] for sample in background_samples]).to(device)
    if background.shape != (BACKGROUND_SIZE, 2, 128, 128):
        raise ValueError(f"Unexpected background shape {tuple(background.shape)}")

    test_dataset = STURMFloodDataset(DATA_ROOT, split="test")
    matches = [index for index, path in enumerate(test_dataset.samples) if path.name == SAMPLE_ID]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one TEST sample named {SAMPLE_ID}, found {len(matches)}")
    sample = test_dataset[matches[0]]
    test_input = construct_model_input(DATASET, {"image": sample["image"].unsqueeze(0)}).to(device)
    roi = ((sample["mask"] > 0) & (sample["valid_mask"] > 0)).to(device)
    if not bool(roi.any().item()):
        raise ValueError("Frozen TEST sample no longer has an eligible ROI")
    if test_input.shape != (1, 2, 128, 128) or test_input.dtype != torch.float32:
        raise ValueError(f"Unexpected input contract: {tuple(test_input.shape)}, {test_input.dtype}")
    if not bool(torch.isfinite(test_input).all().item()):
        raise ValueError("Input contains non-finite values")

    model, checkpoint_metadata = load_checkpoint(CHECKPOINT, MODEL, DATASET, device)
    if model.training:
        raise RuntimeError("Loaded model is not in eval mode")
    parameter_hash_before = tensor_collection_sha256(model)
    roi_hash_before = hashlib.sha256(roi.cpu().numpy().tobytes()).hexdigest()

    with torch.no_grad():
        raw_logits = model(test_input)
    if raw_logits.shape != (1, 1, 128, 128) or not bool(torch.isfinite(raw_logits).all().item()):
        raise ValueError(f"Invalid raw output: {tuple(raw_logits.shape)}")
    with np.load(EVALUATION_DIR / "predictions" / f"{SAMPLE_ID}.npz", allow_pickle=False) as saved:
        saved_logits = np.asarray(saved["logits"], dtype=np.float32)
    recomputed = raw_logits[0].detach().cpu().numpy().astype(np.float32)
    raw_matches = bool(np.array_equal(recomputed, saved_logits))
    max_abs_difference = float(np.max(np.abs(recomputed - saved_logits)))
    if not raw_matches:
        raise RuntimeError(f"Raw inference is not exactly equal; max difference={max_abs_difference}")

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
    if not np.isfinite(canonical).all():
        raise ValueError("Final-configuration SHAP values contain non-finite values")
    roi_hash_after = hashlib.sha256(wrapper.roi.cpu().numpy().tobytes()).hexdigest()
    parameter_hash_after = tensor_collection_sha256(model)
    if roi_hash_after != roi_hash_before:
        raise RuntimeError("ROI changed during SHAP")
    if parameter_hash_after != parameter_hash_before:
        raise RuntimeError("Model parameters changed during SHAP")
    if model.training or wrapper.training:
        raise RuntimeError("Model or wrapper left eval mode")

    shap_sum = float(canonical.sum(dtype=np.float64))
    residual = target_value - background_expected - shap_sum
    absolute_residual = abs(residual)
    relative_residual = absolute_residual / max(abs(target_value - background_expected), 1e-12)
    rows = channel_rows(canonical)

    with np.load(PREVIOUS_DIR / "shap_values.npz", allow_pickle=False) as previous_file:
        previous = np.asarray(previous_file["shap_values"], dtype=np.float32)
    previous_additivity = json.loads((PREVIOUS_DIR / "additivity.json").read_text(encoding="utf-8"))
    with (PREVIOUS_DIR / "channel_contributions.csv").open("r", newline="", encoding="utf-8") as stream:
        previous_rows = list(csv.DictReader(stream))
    old_fractions = {row["channel"]: float(row["fraction_total_absolute_attribution"]) for row in previous_rows}
    new_fractions = {str(row["channel"]): float(row["fraction_total_absolute_attribution"]) for row in rows}
    old_dominant = max(old_fractions, key=old_fractions.get)
    new_dominant = max(new_fractions, key=new_fractions.get)
    spatial = spatial_metrics(previous, canonical)
    comparison = {
        "previous_configuration": {"background_size": 4, "nsamples": 8},
        "final_configuration": {"background_size": BACKGROUND_SIZE, "nsamples": NSAMPLES},
        "previous_dominant_channel": old_dominant,
        "final_dominant_channel": new_dominant,
        "dominant_channel_unchanged": old_dominant == new_dominant,
        "attribution_fractions": {
            name: {
                "previous": old_fractions[name],
                "final": new_fractions[name],
                "change_final_minus_previous": new_fractions[name] - old_fractions[name],
            } for name in CHANNEL_NAMES
        },
        "relative_additivity_residual": {
            "previous": float(previous_additivity["relative_residual_abs_over_abs_target_minus_expected"]),
            "final": relative_residual,
            "change_final_minus_previous": relative_residual - float(
                previous_additivity["relative_residual_abs_over_abs_target_minus_expected"]
            ),
        },
        "spatial_stability": spatial,
    }

    runtime_before_writes = time.perf_counter() - started
    STABILITY_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    background_rule = (
        "Sort TRAIN IDs by SHA256('42:sturmflood:train:<sample_id>'), "
        "tie-break by sample ID, take first 16"
    )
    save_json(STABILITY_ROOT / "background_manifest.json", {
        "dataset": DATASET, "split": "train", "seed": SEED,
        "selection_rule": background_rule, "ordered_sample_ids": background_ids,
    })
    save_json(STABILITY_ROOT / "test_sample_manifest.json", {
        "dataset": DATASET, "split": "test", "seed": SEED,
        "selection_rule": "Frozen explicitly from successful Phase 1 smoke test",
        "ordered_sample_ids": [SAMPLE_ID],
    })
    save_json(STABILITY_ROOT / "channel_names.json", {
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
    save_json(OUTPUT_DIR / "stability_comparison.json", comparison)
    save_json(OUTPUT_DIR / "run_metadata.json", {
        "dataset": DATASET, "model": MODEL, "python_version": platform.python_version(),
        "python_executable": sys.executable, "pytorch_version": torch.__version__,
        "shap_version": shap.__version__, "numpy_version": np.__version__, "device": str(device),
        "checkpoint_path": str(CHECKPOINT), "checkpoint_sha256": sha256_file(CHECKPOINT),
        "checkpoint_epoch": checkpoint_metadata.get("epoch"), "seed": SEED,
        "background_size": BACKGROUND_SIZE, "background_ids": background_ids,
        "background_selection_rule": background_rule, "test_sample_id": SAMPLE_ID,
        "input_shape": list(test_input.shape), "raw_output_shape": list(raw_logits.shape),
        "canonical_shap_shape": list(canonical.shape), "target_formula": TARGET_FORMULA,
        "roi_pixel_count": int(roi.sum().item()), "nsamples": NSAMPLES,
        "explainer_batch_size": 1, "shap_runtime_seconds": shap_runtime,
        "runtime_before_artifact_writes_seconds": runtime_before_writes,
        "peak_process_rss_bytes": memory.peak, "dem_excluded": True,
        "postprocessing_excluded": True, "raw_inference_exactly_matches_saved": raw_matches,
        "raw_inference_max_absolute_difference": max_abs_difference,
        "roi_unchanged": roi_hash_after == roi_hash_before,
        "model_parameters_unchanged": parameter_hash_after == parameter_hash_before,
        "model_eval_after_shap": not model.training,
    })
    probability = torch.sigmoid(raw_logits[0, 0]).cpu().numpy()
    create_figure(
        OUTPUT_DIR / "overview.png", test_input[0].cpu().numpy(), roi[0].cpu().numpy(),
        probability, canonical,
    )
    print(json.dumps({
        "sample_id": SAMPLE_ID, "background_ids": background_ids,
        "roi_pixel_count": int(roi.sum().item()), "target_value": target_value,
        "background_expected_value": background_expected, "shap_sum": shap_sum,
        "absolute_residual": absolute_residual, "relative_residual": relative_residual,
        "channel_contributions": rows, "comparison": comparison,
        "shap_runtime_seconds": shap_runtime,
        "runtime_before_artifact_writes_seconds": runtime_before_writes,
        "peak_process_rss_bytes": memory.peak, "raw_inference_exactly_matches_saved": raw_matches,
        "raw_inference_max_absolute_difference": max_abs_difference,
        "output_directory": str(OUTPUT_DIR),
    }, indent=2))


if __name__ == "__main__":
    main()
