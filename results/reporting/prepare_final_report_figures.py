"""Create final-report figures exclusively from frozen saved artifacts.

This script performs no training, model inference, SHAP explanation, or
post-processing. It validates every required source before creating its isolated
output directory and refuses to overwrite an existing directory.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

MODELS = ("unet", "swin_unet", "ultralight_vm_unet")
MODEL_LABELS = {
    "unet": "U-Net", "swin_unet": "Swin-U-Net",
    "ultralight_vm_unet": "UltraLight VM-UNet",
}
RUN_NAMES = {
    "unet": "paper_final_gpu_v1", "swin_unet": "paper_final_gpu_v1",
    "ultralight_vm_unet": "ultralight_final_gpu_v1",
}
RAW_CASES = {
    "sen1floods11": (
        ("India_1018327", "Swin-U-Net advantage and false-positive reduction"),
        ("Pakistan_849790", "U-Net local advantage and recall trade-off"),
        ("Paraguay_651904", "UltraLight efficiency-quality example"),
        ("India_570384", "Model-dependent post-processing behavior"),
    ),
    "sturmflood": (
        ("EMSR470_AOI01_21_19_2_2", "U-Net advantage"),
        ("EMSR470_AOI01_16_25_1_2", "Swin-U-Net advantage"),
        ("EMSR333_06CIANCIANA_3_4_1_1", "DEM-related false-positive reduction"),
        ("EMSR501_AOI01_06_03_1_2", "UltraLight quality and recall trade-off"),
    ),
}
FULL_PP_CASES = {
    "sen1floods11": ("unet", "India_1018327", "Clear individual-stage differences and FP reduction"),
    "sturmflood": ("unet", "EMSR333_06CIANCIANA_3_4_1_1", "Strong DEM/E6 false-positive reduction"),
}
SHAP_CASES = {
    "sen1floods11": ("Spain_7387658", "Large ROI with divergent three-model modality allocation"),
    "sturmflood": ("EMSR501_AOI01_06_08_2_2", "Large ROI with divergent channel allocation"),
}
STAGES = (
    ("E0", "Raw"), ("E1", "Median"), ("E2", "Opening"),
    ("E3", "Small-object removal"), ("E4", "DEM"),
    ("E5", "Combined without DEM"), ("E6", "Full combined"),
)
EXPERIMENT_NAMES = {
    "E1": "E1_median", "E2": "E2_morphology", "E3": "E3_small_objects",
    "E4": "E4_dem", "E5": "E5_classical_combined", "E6": "E6_final_combined",
}
SHAP_DEFINITION = (
    "For each model, sum abs(saved channel-wise SHAP values) across all input channels "
    "at each pixel, restrict to the saved valid mask, then divide by that model/sample's "
    "total valid spatial absolute-attribution mass. A shared 99.5th-percentile color "
    "maximum is used across the three normalized model maps within the figure."
)


class ReportIntegrityError(RuntimeError):
    """Raised before output creation when a frozen source is missing or inconsistent."""


def mask2d(value: np.ndarray, context: str) -> np.ndarray:
    result = np.asarray(value).squeeze()
    if result.ndim != 2:
        raise ReportIntegrityError(f"Expected 2-D mask for {context}, found {value.shape}")
    return result > 0


def raw_path(root: Path, dataset: str, model: str, sample: str) -> Path:
    return (root / "outputs" / model / dataset / RUN_NAMES[model] / "evaluation"
            / "predictions" / f"{sample}.npz")


def processed_path(root: Path, dataset: str, model: str, stage: str, sample: str) -> Path:
    return (root / "outputs" / "postprocessing" / dataset / RUN_NAMES[model]
            / "test_application" / "processed_predictions" / model / stage / f"{sample}.npz")


def shap_dir(root: Path, dataset: str, model: str, sample: str) -> Path:
    return (root / "outputs" / "xai" / dataset / model / RUN_NAMES[model]
            / "gradient_explainer" / "mean_raw_logit_gt_flood_roi" / "final" / sample)


def dataset_sources(root: Path, dataset: str, sample: str) -> tuple[Path, Path]:
    if dataset == "sen1floods11":
        base = root / "datasets" / "clean" / "Sen1Floods11_Clean" / "test" / sample
        return base / "sentinel2.tif", base / "dem.tif"
    base = root / "datasets" / "clean" / "STURM-FLOOD-Clean" / "test" / sample
    return base / "sentinel1.tif", base / "dem.tif"


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise ReportIntegrityError(f"Missing required frozen source: {path}")
    return path.resolve()


def load_raw(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        needed = {"prediction", "ground_truth", "valid_mask"}
        if not needed.issubset(saved.files):
            raise ReportIntegrityError(f"Missing arrays in {path}: {sorted(needed - set(saved.files))}")
        return tuple(mask2d(saved[key], f"{path}:{key}") for key in
                     ("prediction", "ground_truth", "valid_mask"))


def load_processed(path: Path, sample: str, stage: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as saved:
        if "prediction" not in saved.files:
            raise ReportIntegrityError(f"Missing prediction array: {path}")
        if "sample_id" in saved.files and str(saved["sample_id"].item()) != sample:
            raise ReportIntegrityError(f"Sample ID mismatch: {path}")
        if "experiment" in saved.files and str(saved["experiment"].item()) != EXPERIMENT_NAMES[stage]:
            raise ReportIntegrityError(f"Experiment identity mismatch for {stage}: {path}")
        return mask2d(saved["prediction"], str(path))


def counts(prediction: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    prediction, truth = prediction & valid, truth & valid
    tp = int((prediction & truth).sum()); fp = int((prediction & ~truth & valid).sum())
    fn = int((~prediction & truth & valid).sum()); denominator = tp + fp + fn
    return {"iou": tp / denominator if denominator else 1.0, "tp": tp, "fp": fp, "fn": fn}


def robust_scale(array: np.ndarray, valid: np.ndarray) -> np.ndarray:
    data = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(data) & valid
    if not finite.any():
        return np.zeros_like(data)
    low, high = np.percentile(data[finite], (2, 98))
    if high <= low:
        return np.zeros_like(data)
    return np.clip((data - low) / (high - low), 0, 1)


def load_input(path: Path, dataset: str, valid: np.ndarray) -> tuple[np.ndarray, str]:
    import rasterio
    with rasterio.open(path) as source:
        bands = source.read()
    if dataset == "sen1floods11":
        if bands.shape[0] < 4:
            raise ReportIntegrityError(f"Expected Sentinel-2 bands in {path}")
        return np.dstack([robust_scale(bands[index - 1], valid) for index in (4, 3, 2)]), "Sentinel-2 RGB"
    return robust_scale(bands[0], valid), "Sentinel-1 band 1"


def validate_sources(root: Path) -> dict[str, Any]:
    """Validate every source and schema before the output directory is created."""
    source_files: set[str] = set()
    all_samples = {dataset: {sample for sample, _purpose in cases} for dataset, cases in RAW_CASES.items()}
    for dataset, (_model, sample, _purpose) in FULL_PP_CASES.items():
        all_samples[dataset].add(sample)
    for dataset, (sample, _purpose) in SHAP_CASES.items():
        all_samples[dataset].add(sample)
    for dataset, samples in all_samples.items():
        for sample in samples:
            input_path, dem_path = dataset_sources(root, dataset, sample)
            source_files.update((str(require_file(input_path)), str(require_file(dem_path))))
            reference_truth = reference_valid = None
            for model in MODELS:
                path = require_file(raw_path(root, dataset, model, sample))
                source_files.add(str(path)); _prediction, truth, valid = load_raw(path)
                if reference_truth is None:
                    reference_truth, reference_valid = truth, valid
                elif not np.array_equal(truth, reference_truth) or not np.array_equal(valid, reference_valid):
                    raise ReportIntegrityError(f"GT/valid mismatch across models: {dataset}/{sample}")
    for dataset, (model, sample, _purpose) in FULL_PP_CASES.items():
        raw, truth, valid = load_raw(raw_path(root, dataset, model, sample))
        if raw.shape != truth.shape or truth.shape != valid.shape:
            raise ReportIntegrityError(f"Raw shape mismatch: {dataset}/{model}/{sample}")
        for stage, _label in STAGES[1:]:
            path = require_file(processed_path(root, dataset, model, stage, sample))
            source_files.add(str(path))
            if load_processed(path, sample, stage).shape != raw.shape:
                raise ReportIntegrityError(f"Processed shape mismatch: {path}")
    for dataset, (sample, _purpose) in SHAP_CASES.items():
        for model in MODELS:
            directory = shap_dir(root, dataset, model, sample)
            for name in ("shap_values.npz", "channel_contributions.csv", "target.json", "run_metadata.json"):
                source_files.add(str(require_file(directory / name)))
            with np.load(directory / "shap_values.npz", allow_pickle=False) as saved:
                if "shap_values" not in saved.files or str(saved["sample_id"].item()) != sample:
                    raise ReportIntegrityError(f"Invalid saved SHAP archive: {directory / 'shap_values.npz'}")
                expected_channels = 15 if dataset == "sen1floods11" else 2
                if saved["shap_values"].shape[0] != expected_channels or not np.isfinite(saved["shap_values"]).all():
                    raise ReportIntegrityError(f"Invalid SHAP values: {directory / 'shap_values.npz'}")
                if bool(saved["dem_included"].item()):
                    raise ReportIntegrityError(f"DEM unexpectedly included in SHAP: {directory}")
    for dataset in ("sen1floods11", "sturmflood"):
        expected = 83 if dataset == "sen1floods11" else 3242
        for model in MODELS:
            base = (root / "outputs" / "xai" / dataset / model / RUN_NAMES[model]
                    / "gradient_explainer" / "mean_raw_logit_gt_flood_roi" / "final")
            completed = require_file(base / "completed_run.json")
            source_files.add(str(completed))
            completion = json.loads(completed.read_text(encoding="utf-8"))
            if completion.get("complete") is not True or completion.get("processed_sample_count") != expected:
                raise ReportIntegrityError(f"Incomplete SHAP run: {completed}")
            ids = completion.get("processed_sample_ids", [])
            if len(ids) != expected or len(set(ids)) != expected:
                raise ReportIntegrityError(f"Invalid SHAP completion IDs: {completed}")
            for sample in ids:
                source_files.add(str(require_file(base / sample / "channel_contributions.csv")))
    return {"all_required_sources_exist": True, "source_file_count": len(source_files),
            "source_files": sorted(source_files)}


def setup_plotting() -> Any:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 10})
    return plt


def draw_panel(axis: Any, data: np.ndarray, title: str, cmap: str | None = "Blues",
               xlabel: str | None = None, vmax: float | None = None) -> None:
    axis.imshow(data, cmap=None if data.ndim == 3 else cmap, interpolation="nearest",
                vmin=0 if data.ndim == 2 else None, vmax=vmax)
    axis.set_title(title, fontweight="semibold")
    if xlabel:
        axis.set_xlabel(xlabel)
    axis.set_xticks([]); axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def render_raw(root: Path, output: Path, dataset: str, sample: str, purpose: str) -> dict[str, Any]:
    plt = setup_plotting(); model_data = {}; reference_truth = reference_valid = None
    sources = []
    for model in MODELS:
        path = raw_path(root, dataset, model, sample).resolve(); prediction, truth, valid = load_raw(path)
        sources.append(str(path)); model_data[model] = (prediction & valid, counts(prediction, truth, valid))
        if reference_truth is None: reference_truth, reference_valid = truth, valid
    input_path, _dem = dataset_sources(root, dataset, sample); image, input_label = load_input(input_path, dataset, reference_valid)
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.65), constrained_layout=True)
    draw_panel(axes[0], image, input_label, None if image.ndim == 3 else "gray")
    draw_panel(axes[1], reference_truth & reference_valid, "Ground truth")
    for axis, model in zip(axes[2:], MODELS):
        prediction, stats = model_data[model]
        draw_panel(axis, prediction, f"{MODEL_LABELS[model]} E0", xlabel=f"Flood IoU = {stats['iou']:.3f}")
    fig.suptitle(f"{sample} — {purpose}", fontsize=14, fontweight="semibold")
    path = output / f"raw__{dataset}__{sample}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    return {"figure_filename": path.name, "figure_type": "raw_three_model", "dataset": dataset,
            "sample": sample, "scientific_purpose": purpose,
            "models_or_stages_displayed": [f"{model}:E0" for model in MODELS],
            "per_sample_ious": {model: model_data[model][1]["iou"] for model in MODELS},
            "source_paths": [str(input_path.resolve()), *sources]}


def render_full_pp(root: Path, output: Path, dataset: str, model: str,
                   sample: str, purpose: str) -> dict[str, Any]:
    plt = setup_plotting(); raw_source = raw_path(root, dataset, model, sample).resolve()
    raw, truth, valid = load_raw(raw_source); predictions = {"E0": raw & valid}; sources = [str(raw_source)]
    for stage, _label in STAGES[1:]:
        path = processed_path(root, dataset, model, stage, sample).resolve()
        predictions[stage] = load_processed(path, sample, stage) & valid; sources.append(str(path))
    stats = {stage: counts(prediction, truth, valid) for stage, prediction in predictions.items()}
    input_path, _dem = dataset_sources(root, dataset, sample); image, input_label = load_input(input_path, dataset, valid)
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 7.0), constrained_layout=True)
    panels = [(input_label, image, None if image.ndim == 3 else "gray", None), ("Ground truth", truth & valid, "Blues", None)]
    panels.extend((f"{stage} {label}", predictions[stage], "Blues", f"Flood IoU = {stats[stage]['iou']:.3f}")
                  for stage, label in STAGES)
    for axis, (title, data, cmap, xlabel) in zip(axes.flat, panels):
        draw_panel(axis, data, title, cmap, xlabel)
    axes.flat[-1].axis("off")
    fig.suptitle(f"{dataset} | {MODEL_LABELS[model]} | {sample}\n{purpose}", fontsize=14, fontweight="semibold")
    path = output / f"postprocessing_e0_e6__{dataset}__{model}__{sample}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    return {"figure_filename": path.name, "figure_type": "postprocessing_e0_e6", "dataset": dataset,
            "sample": sample, "scientific_purpose": purpose, "model": model,
            "models_or_stages_displayed": [stage for stage, _label in STAGES],
            "per_sample_ious": {stage: values["iou"] for stage, values in stats.items()},
            "source_paths": [str(input_path.resolve()), *sources]}


def load_shap_map(path: Path, valid: np.ndarray) -> np.ndarray:
    with np.load(path, allow_pickle=False) as saved:
        values = np.asarray(saved["shap_values"], dtype=np.float64)
    spatial = np.abs(values).sum(axis=0)
    if spatial.shape != valid.shape:
        raise ReportIntegrityError(f"SHAP/valid-mask shape mismatch: {path}")
    spatial = np.where(valid, spatial, 0.0); total = float(spatial.sum())
    if not np.isfinite(total) or total <= 0:
        raise ReportIntegrityError(f"Non-positive SHAP mass: {path}")
    return spatial / total


def render_local_shap(root: Path, output: Path, dataset: str, sample: str,
                      purpose: str) -> dict[str, Any]:
    plt = setup_plotting(); _prediction, truth, valid = load_raw(raw_path(root, dataset, "unet", sample))
    input_path, _dem = dataset_sources(root, dataset, sample); image, input_label = load_input(input_path, dataset, valid)
    maps = {}; sources = [str(input_path.resolve()), str(raw_path(root, dataset, "unet", sample).resolve())]
    for model in MODELS:
        path = shap_dir(root, dataset, model, sample) / "shap_values.npz"
        maps[model] = load_shap_map(path, valid); sources.append(str(path.resolve()))
    positive = np.concatenate([array[valid] for array in maps.values()])
    vmax = float(np.percentile(positive, 99.5)) if positive.size else 1.0
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.65), constrained_layout=True)
    draw_panel(axes[0], image, input_label, None if image.ndim == 3 else "gray"); draw_panel(axes[1], truth & valid, "Ground truth")
    for axis, model in zip(axes[2:], MODELS):
        draw_panel(axis, maps[model], f"{MODEL_LABELS[model]} | absolute SHAP", "inferno", vmax=vmax)
    fig.suptitle(f"{sample} — saved local GradientExplainer attribution", fontsize=14, fontweight="semibold")
    path = output / f"shap_local__{dataset}__{sample}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    return {"figure_filename": path.name, "figure_type": "local_shap", "dataset": dataset,
            "sample": sample, "scientific_purpose": purpose,
            "models_or_stages_displayed": list(MODELS), "shap_map_definition": SHAP_DEFINITION,
            "shared_color_scale_vmax": vmax, "source_paths": sources}


def aggregate_shap(root: Path, dataset: str, model: str) -> tuple[dict[str, float], list[str]]:
    base = (root / "outputs" / "xai" / dataset / model / RUN_NAMES[model]
            / "gradient_explainer" / "mean_raw_logit_gt_flood_roi" / "final")
    completed = require_file(base / "completed_run.json")
    completion = json.loads(completed.read_text(encoding="utf-8"))
    expected = 83 if dataset == "sen1floods11" else 3242
    if completion.get("complete") is not True or completion.get("processed_sample_count") != expected:
        raise ReportIntegrityError(f"Incomplete SHAP run: {completed}")
    totals: dict[str, float] = {}; sources = [str(completed)]
    for sample in completion["processed_sample_ids"]:
        path = require_file(base / sample / "channel_contributions.csv"); sources.append(str(path))
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                totals[row["channel"]] = totals.get(row["channel"], 0.0) + float(row["total_absolute_shap"])
    if dataset == "sen1floods11":
        grouped = {"Optical": sum(value for channel, value in totals.items() if channel.startswith("S2_")),
                   "SAR": sum(value for channel, value in totals.items() if channel.startswith("S1_"))}
    else:
        if set(totals) != {"channel_0", "channel_1"}:
            raise ReportIntegrityError(f"Unexpected STURM SHAP channel names: {sorted(totals)}")
        grouped = {"channel_0": totals["channel_0"], "channel_1": totals["channel_1"]}
    denominator = sum(grouped.values())
    return {key: value / denominator * 100.0 for key, value in grouped.items()}, sources


def render_global_shap(root: Path, output: Path, dataset: str) -> dict[str, Any]:
    plt = setup_plotting(); values = {}; sources = []
    for model in MODELS:
        values[model], model_sources = aggregate_shap(root, dataset, model); sources.extend(model_sources)
    categories = list(values[MODELS[0]]); positions = np.arange(len(MODELS)); width = 0.58
    fig, axis = plt.subplots(figsize=(8.4, 5.0), constrained_layout=True)
    bottom = np.zeros(len(MODELS)); colors = ("#3978B5", "#D97932")
    for category, color in zip(categories, colors):
        heights = np.array([values[model][category] for model in MODELS])
        bars = axis.bar(positions, heights, width, bottom=bottom, label=category, color=color)
        for bar, height, base in zip(bars, heights, bottom):
            axis.text(bar.get_x() + bar.get_width()/2, base + height/2, f"{height:.2f}%",
                      ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        bottom += heights
    axis.set_xticks(positions, [MODEL_LABELS[model] for model in MODELS]); axis.set_ylim(0, 100)
    axis.set_ylabel("Normalized absolute SHAP attribution mass (%)")
    axis.set_title(f"{'Sen1Floods11 modality' if dataset == 'sen1floods11' else 'STURM-Flood channel'} attribution")
    axis.legend(frameon=False, loc="upper center", ncols=2, bbox_to_anchor=(0.5, -0.10))
    axis.spines[["top", "right"]].set_visible(False); axis.grid(axis="y", alpha=0.2)
    path = output / f"shap_global__{dataset}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    return {"figure_filename": path.name, "figure_type": "global_shap", "dataset": dataset,
            "sample": None, "scientific_purpose": "Three-model normalized absolute attribution comparison",
            "models_or_stages_displayed": list(MODELS), "global_percentages": values,
            "shap_map_definition": "Normalized absolute SHAP attribution mass aggregated from saved per-sample channel totals; not causal importance.",
            "source_paths": sources}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/reporting/final_report_figures_v1"))
    args = parser.parse_args(); root = args.project_root.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite final-report output directory: {output}")
    integrity = validate_sources(root)
    output.mkdir(parents=True)
    figures = []
    for dataset, cases in RAW_CASES.items():
        for sample, purpose in cases:
            figures.append(render_raw(root, output, dataset, sample, purpose))
    for dataset, (model, sample, purpose) in FULL_PP_CASES.items():
        figures.append(render_full_pp(root, output, dataset, model, sample, purpose))
    for dataset, (sample, purpose) in SHAP_CASES.items():
        figures.append(render_local_shap(root, output, dataset, sample, purpose))
    for dataset in ("sen1floods11", "sturmflood"):
        figures.append(render_global_shap(root, output, dataset))
    manifest = {
        "output_version": "final_report_figures_v1", "dpi": 300,
        "reporting_only": True, "inference_performed": False,
        "postprocessing_performed": False, "shap_computation_performed": False,
        "test_selection_or_tuning_performed": False,
        "source_validation_completed_before_output_creation": True,
        "integrity": integrity, "figures": figures,
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False); handle.write("\n")
    print(f"Created {len(figures)} frozen-artifact report figures in {output}")


if __name__ == "__main__":
    main()
