"""Create final-report visualization V2 from frozen saved artifacts only.

No model, SHAP explainer, or post-processing operation is invoked. Every
required source is validated before the isolated output directory is created,
and an existing output directory is never overwritten.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from prepare_final_report_figures import (
    MODELS, MODEL_LABELS, RUN_NAMES, STAGES, SHAP_DEFINITION,
    ReportIntegrityError, aggregate_shap, counts, dataset_sources, load_input,
    load_processed, load_raw, load_shap_map, processed_path, raw_path,
    require_file, setup_plotting, shap_dir,
)

RAW_CASES = {
    "sen1floods11": (
        ("India_1018327", "Representative Swin-U-Net advantage and false-positive reduction"),
        ("Pakistan_849790", "Representative U-Net local advantage and recall trade-off"),
        ("Paraguay_651904", "Honest UltraLight efficiency-quality example"),
        ("India_570384", "Architecture-dependent raw prediction behavior"),
    ),
    "sturmflood": (
        ("EMSR470_AOI01_21_19_2_2", "Representative U-Net advantage"),
        ("EMSR460_AOI01_05_04_2_1", "Representative Swin-U-Net local advantage"),
        ("EMSR333_06CIANCIANA_3_4_1_1", "DEM-related false-positive context"),
        ("EMSR501_AOI01_06_03_1_2", "Honest UltraLight quality and recall trade-off"),
    ),
}
PP_CASES = {
    "sen1floods11": ("unet", "India_1018327", "Individual E0-E6 stage effects"),
    "sturmflood": ("unet", "EMSR333_06CIANCIANA_3_4_1_1", "DEM/E6 false-positive reduction"),
}
SHAP_CASES = {
    "sen1floods11": ("Spain_7387658", "Three-model normalized absolute spatial attribution"),
    "sturmflood": ("EMSR501_AOI01_06_08_2_2", "Three-model normalized absolute spatial attribution"),
}

OVERLAY_COLOR = "#00E5FF"
ERROR_COLORS = {
    "TN/background": "#F3F3F3", "TP": "#2CA02C", "FP": "#D62728",
    "FN": "#FFB000", "invalid/no data": "#AFAFAF",
}
CHANGE_COLORS = {
    "background": "#F3F3F3", "retained prediction": "#2F6DB3",
    "removed prediction": "#D95F02", "added prediction": "#7B3294",
    "invalid/no data": "#AFAFAF",
}


def axes_clean(axis: Any) -> None:
    axis.set_xticks([]); axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def image_panel(axis: Any, image: np.ndarray, title: str) -> None:
    axis.imshow(image, cmap=None if image.ndim == 3 else "gray", interpolation="nearest")
    axis.set_title(title, fontweight="semibold"); axes_clean(axis)


def mask_panel(axis: Any, mask: np.ndarray, title: str, subtitle: str | None = None) -> None:
    axis.imshow(mask, cmap="Blues", interpolation="nearest", vmin=0, vmax=1)
    axis.set_title(title, fontweight="semibold")
    if subtitle:
        axis.set_xlabel(subtitle)
    axes_clean(axis)


def error_codes(prediction: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    prediction, truth = prediction & valid, truth & valid
    result = np.zeros(valid.shape, dtype=np.uint8)
    result[prediction & truth] = 1
    result[prediction & ~truth & valid] = 2
    result[~prediction & truth & valid] = 3
    result[~valid] = 4
    return result


def error_panel(axis: Any, prediction: np.ndarray, truth: np.ndarray, valid: np.ndarray,
                title: str, stats: dict[str, Any]) -> None:
    cmap = ListedColormap(list(ERROR_COLORS.values()))
    axis.imshow(error_codes(prediction, truth, valid), cmap=cmap, interpolation="nearest", vmin=0, vmax=4)
    axis.set_title(title, fontweight="semibold")
    axis.set_xlabel(f"IoU {stats['iou']:.3f} | TP {stats['tp']:,} | FP {stats['fp']:,} | FN {stats['fn']:,}", fontsize=9)
    axes_clean(axis)


def change_codes(raw: np.ndarray, refined: np.ndarray, valid: np.ndarray) -> np.ndarray:
    raw, refined = raw & valid, refined & valid
    result = np.zeros(valid.shape, dtype=np.uint8)
    result[raw & refined] = 1
    result[raw & ~refined] = 2
    result[~raw & refined] = 3
    result[~valid] = 4
    return result


def change_panel(axis: Any, raw: np.ndarray, refined: np.ndarray, valid: np.ndarray,
                 title: str) -> dict[str, int]:
    codes = change_codes(raw, refined, valid)
    axis.imshow(codes, cmap=ListedColormap(list(CHANGE_COLORS.values())),
                interpolation="nearest", vmin=0, vmax=4)
    retained = int((codes == 1).sum()); removed = int((codes == 2).sum()); added = int((codes == 3).sum())
    axis.set_title(title, fontweight="semibold")
    axis.set_xlabel(f"Retained {retained:,} | Removed {removed:,} | Added {added:,}", fontsize=9)
    axes_clean(axis)
    return {"retained": retained, "removed": removed, "added": added}


def save(fig: Any, plt: Any, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def source_bundle(root: Path, dataset: str, sample: str) -> tuple[Path, Path, np.ndarray, np.ndarray, np.ndarray, str]:
    gt_source = raw_path(root, dataset, "unet", sample).resolve()
    _pred, truth, valid = load_raw(gt_source)
    input_source, _dem = dataset_sources(root, dataset, sample)
    image, input_label = load_input(input_source, dataset, valid)
    return input_source.resolve(), gt_source, image, truth & valid, valid, input_label


def base_record(filename: str, kind: str, dataset: str, sample: str | None,
                purpose: str, input_source: Path | None, gt_source: Path | None,
                sources: list[str]) -> dict[str, Any]:
    return {
        "figure_filename": filename, "figure_type": kind, "dataset": dataset,
        "sample": sample, "scientific_purpose": purpose,
        "exact_input_source": str(input_source) if input_source else None,
        "exact_ground_truth_source": str(gt_source) if gt_source else None,
        "source_paths": sources, "color_convention": None,
        "metric_annotations": {}, "flood_overlay_shown": False,
        "tp_fp_fn_shown": False, "change_map_shown": False,
    }


def render_raw(root: Path, output: Path, dataset: str, sample: str, purpose: str) -> dict[str, Any]:
    plt = setup_plotting(); input_source, gt_source, image, truth, valid, input_label = source_bundle(root, dataset, sample)
    data = {}; sources = [str(input_source), str(gt_source)]
    for model in MODELS:
        path = raw_path(root, dataset, model, sample).resolve(); pred, model_truth, model_valid = load_raw(path)
        if not np.array_equal(model_truth & model_valid, truth) or not np.array_equal(model_valid, valid):
            raise ReportIntegrityError(f"GT/valid mismatch during rendering: {dataset}/{sample}/{model}")
        data[model] = (pred & valid, counts(pred, truth, valid)); sources.append(str(path))
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 7.0), constrained_layout=True)
    image_panel(axes[0, 0], image, input_label); mask_panel(axes[0, 1], truth, "Ground truth")
    mask_panel(axes[0, 2], data["unet"][0], "U-Net E0", f"Flood IoU = {data['unet'][1]['iou']:.3f}")
    mask_panel(axes[1, 0], data["swin_unet"][0], "Swin-U-Net E0", f"Flood IoU = {data['swin_unet'][1]['iou']:.3f}")
    mask_panel(axes[1, 1], data["ultralight_vm_unet"][0], "UltraLight VM-UNet E0", f"Flood IoU = {data['ultralight_vm_unet'][1]['iou']:.3f}")
    axes[1, 2].axis("off"); fig.suptitle(f"{sample}\n{purpose}", fontsize=14, fontweight="semibold")
    path = output / f"raw__{dataset}__{sample}.png"; save(fig, plt, path)
    record = base_record(path.name, "raw_three_model", dataset, sample, purpose, input_source, gt_source, sources)
    record["models_or_stages_displayed"] = [f"{m}:E0" for m in MODELS]
    record["metric_annotations"] = {m: data[m][1] for m in MODELS}
    return record


def render_overlay(root: Path, output: Path, dataset: str, sample: str, purpose: str) -> dict[str, Any]:
    plt = setup_plotting(); input_source, gt_source, image, truth, _valid, input_label = source_bundle(root, dataset, sample)
    fig, axis = plt.subplots(figsize=(5.2, 5.2), constrained_layout=True); image_panel(axis, image, input_label)
    overlay = np.zeros((*truth.shape, 4), dtype=float); overlay[truth] = (0.0, 0.898, 1.0, 0.48)
    axis.imshow(overlay, interpolation="nearest")
    axis.legend(handles=[Patch(facecolor=OVERLAY_COLOR, alpha=.48, label="Ground-truth flood")],
                loc="lower center", bbox_to_anchor=(.5, -.10), frameon=False)
    fig.suptitle(sample, fontsize=13, fontweight="semibold")
    path = output / f"gt_overlay__{dataset}__{sample}.png"; save(fig, plt, path)
    record = base_record(path.name, "ground_truth_overlay", dataset, sample,
                         "Locate the ground-truth flood within the original satellite scene",
                         input_source, gt_source, [str(input_source), str(gt_source)])
    record.update({"models_or_stages_displayed": ["ground_truth"], "color_convention": {"ground_truth_flood": OVERLAY_COLOR, "alpha": .48}, "flood_overlay_shown": True})
    return record


def render_raw_errors(root: Path, output: Path, dataset: str, sample: str, purpose: str) -> dict[str, Any]:
    plt = setup_plotting(); input_source, gt_source, _image, truth, valid, _input_label = source_bundle(root, dataset, sample)
    data = {}; sources = [str(input_source), str(gt_source)]
    for model in MODELS:
        path = raw_path(root, dataset, model, sample).resolve(); pred, _truth, _valid = load_raw(path)
        data[model] = (pred & valid, counts(pred, truth, valid)); sources.append(str(path))
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 8.7))
    mask_panel(axes[0, 0], truth, "Ground-truth flood context", f"Flood pixels = {int(truth.sum()):,}")
    for axis, model in zip((axes[0, 1], axes[1, 0], axes[1, 1]), MODELS):
        error_panel(axis, data[model][0], truth, valid, MODEL_LABELS[model], data[model][1])
    handles = [Patch(facecolor=color, label=label) for label, color in list(ERROR_COLORS.items())[:4]]
    fig.legend(handles=handles, loc="lower center", ncols=4, frameon=False, bbox_to_anchor=(.5, .012))
    fig.suptitle(f"{sample} — raw E0 TP/FP/FN comparison", fontsize=14, fontweight="semibold")
    fig.subplots_adjust(left=.04, right=.98, top=.89, bottom=.12, hspace=.31, wspace=.16)
    path = output / f"errors_e0__{dataset}__{sample}.png"; save(fig, plt, path)
    record = base_record(path.name, "raw_tp_fp_fn", dataset, sample, purpose, input_source, gt_source, sources)
    record.update({"models_or_stages_displayed": list(MODELS), "color_convention": ERROR_COLORS,
                   "metric_annotations": {m: data[m][1] for m in MODELS}, "tp_fp_fn_shown": True})
    return record


def pp_data(root: Path, dataset: str, model: str, sample: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list[str]]:
    raw_source = raw_path(root, dataset, model, sample).resolve(); raw, truth, valid = load_raw(raw_source)
    predictions = {"E0": raw & valid}; sources = [str(raw_source)]
    for stage, _label in STAGES[1:]:
        path = processed_path(root, dataset, model, stage, sample).resolve()
        predictions[stage] = load_processed(path, sample, stage) & valid; sources.append(str(path))
    return predictions, truth & valid, valid, sources


def render_pp_masks(root: Path, output: Path, dataset: str, model: str, sample: str, purpose: str) -> dict[str, Any]:
    plt = setup_plotting(); input_source, gt_source, image, _truth0, _valid0, input_label = source_bundle(root, dataset, sample)
    predictions, truth, valid, sources = pp_data(root, dataset, model, sample); stats = {s: counts(p, truth, valid) for s, p in predictions.items()}
    fig, axes = plt.subplots(3, 3, figsize=(9.6, 9.3), constrained_layout=True)
    image_panel(axes[0, 0], image, input_label); mask_panel(axes[0, 1], truth, "Ground truth")
    positions = list(axes.flat)[2:]
    for axis, (stage, label) in zip(positions, STAGES):
        mask_panel(axis, predictions[stage], f"{stage} {label}", f"Flood IoU = {stats[stage]['iou']:.3f}")
    fig.suptitle(f"{MODEL_LABELS[model]} | {sample}\n{purpose}", fontsize=14, fontweight="semibold")
    path = output / f"postprocessing_masks__{dataset}__{model}__{sample}.png"; save(fig, plt, path)
    record = base_record(path.name, "postprocessing_e0_e6_masks", dataset, sample, purpose, input_source, gt_source, [str(input_source), *sources])
    record.update({"models_or_stages_displayed": [s for s, _ in STAGES], "metric_annotations": stats})
    return record


def render_pp_errors(root: Path, output: Path, dataset: str, model: str, sample: str, purpose: str) -> dict[str, Any]:
    plt = setup_plotting(); input_source, gt_source, _image, _truth0, _valid0, _label = source_bundle(root, dataset, sample)
    predictions, truth, valid, sources = pp_data(root, dataset, model, sample); stats = {s: counts(p, truth, valid) for s, p in predictions.items()}
    fig, axes = plt.subplots(3, 3, figsize=(9.6, 9.2), constrained_layout=True)
    mask_panel(axes[0, 0], truth, "Ground-truth context", f"Flood pixels = {int(truth.sum()):,}")
    for axis, (stage, label) in zip(list(axes.flat)[1:8], STAGES):
        error_panel(axis, predictions[stage], truth, valid, f"{stage} {label}", stats[stage])
    axes.flat[8].axis("off")
    handles = [Patch(facecolor=color, label=label) for label, color in list(ERROR_COLORS.items())[:4]]
    axes.flat[8].legend(handles=handles, loc="center", frameon=False)
    fig.suptitle(f"{MODEL_LABELS[model]} | {sample}\nE0-E6 semantic error maps", fontsize=14, fontweight="semibold")
    path = output / f"postprocessing_errors__{dataset}__{model}__{sample}.png"; save(fig, plt, path)
    record = base_record(path.name, "postprocessing_e0_e6_tp_fp_fn", dataset, sample, purpose, input_source, gt_source, [str(input_source), *sources])
    record.update({"models_or_stages_displayed": [s for s, _ in STAGES], "color_convention": ERROR_COLORS,
                   "metric_annotations": stats, "tp_fp_fn_shown": True})
    return record


def render_pp_changes(root: Path, output: Path, dataset: str, model: str, sample: str, purpose: str) -> dict[str, Any]:
    plt = setup_plotting(); input_source, gt_source, image, _truth0, _valid0, input_label = source_bundle(root, dataset, sample)
    predictions, truth, valid, sources = pp_data(root, dataset, model, sample)
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 8.7))
    image_panel(axes[0, 0], image, input_label); mask_panel(axes[0, 1], truth, "Ground truth")
    metrics = {
        "E4_vs_E0": change_panel(axes[1, 0], predictions["E0"], predictions["E4"], valid, "E4 DEM relative to E0"),
        "E6_vs_E0": change_panel(axes[1, 1], predictions["E0"], predictions["E6"], valid, "E6 full combined relative to E0"),
    }
    handles = [Patch(facecolor=color, label=label) for label, color in list(CHANGE_COLORS.items())[1:4]]
    fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False, bbox_to_anchor=(.5, .012))
    fig.suptitle(f"{MODEL_LABELS[model]} | {sample}\nPrediction changes; correctness is shown separately by TP/FP/FN maps", fontsize=13, fontweight="semibold")
    fig.subplots_adjust(left=.04, right=.98, top=.87, bottom=.12, hspace=.31, wspace=.16)
    path = output / f"postprocessing_changes__{dataset}__{model}__{sample}.png"; save(fig, plt, path)
    record = base_record(path.name, "postprocessing_change_map", dataset, sample, purpose, input_source, gt_source, [str(input_source), *sources])
    record.update({"models_or_stages_displayed": ["E0", "E4", "E6"], "color_convention": CHANGE_COLORS,
                   "metric_annotations": metrics, "change_map_shown": True})
    return record


def render_local_shap(root: Path, output: Path, dataset: str, sample: str, purpose: str) -> dict[str, Any]:
    plt = setup_plotting(); input_source, gt_source, image, truth, valid, input_label = source_bundle(root, dataset, sample)
    maps = {}; sources = [str(input_source), str(gt_source)]
    for model in MODELS:
        path = (shap_dir(root, dataset, model, sample) / "shap_values.npz").resolve()
        maps[model] = load_shap_map(path, valid); sources.append(str(path))
    positive = np.concatenate([m[valid] for m in maps.values()]); vmax = float(np.percentile(positive, 99.5))
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.1), constrained_layout=True)
    image_panel(axes[0, 0], image, input_label); mask_panel(axes[0, 1], truth, "Ground truth")
    axes[0, 2].axis("off"); axes[0, 2].text(.5, .5, "Normalized absolute saved SHAP\nspatial attribution\n(shared three-model scale)\n\nNot signed; not causal.", ha="center", va="center", fontsize=11)
    last = None
    for axis, model in zip(axes[1], MODELS):
        last = axis.imshow(maps[model], cmap="inferno", interpolation="nearest", vmin=0, vmax=vmax)
        axis.set_title(f"{MODEL_LABELS[model]}\nabsolute SHAP attribution", fontweight="semibold", fontsize=11); axes_clean(axis)
    fig.colorbar(last, ax=list(axes[1]), location="bottom", shrink=.72, pad=.07, label="Normalized absolute attribution mass per pixel")
    fig.suptitle(f"{sample} — saved local GradientExplainer attribution", fontsize=14, fontweight="semibold")
    path = output / f"shap_local__{dataset}__{sample}.png"; save(fig, plt, path)
    record = base_record(path.name, "local_shap", dataset, sample, purpose, input_source, gt_source, sources)
    record.update({"models_or_stages_displayed": list(MODELS), "color_convention": {"colormap": "inferno", "shared_vmax_percentile": 99.5},
                   "shap_map_definition": SHAP_DEFINITION, "shared_color_scale_vmax": vmax})
    return record


def render_global_shap(root: Path, output: Path, dataset: str) -> dict[str, Any]:
    plt = setup_plotting(); values = {}; sources = []
    for model in MODELS:
        values[model], paths = aggregate_shap(root, dataset, model); sources.extend(paths)
    categories = list(values[MODELS[0]]); positions = np.arange(3); bottom = np.zeros(3)
    fig, axis = plt.subplots(figsize=(8.2, 5.0), constrained_layout=True)
    for category, color in zip(categories, ("#3978B5", "#D97932")):
        heights = np.array([values[m][category] for m in MODELS]); bars = axis.bar(positions, heights, .58, bottom=bottom, label=category, color=color)
        for bar, height, base in zip(bars, heights, bottom):
            axis.text(bar.get_x()+bar.get_width()/2, base+height/2, f"{height:.2f}%", ha="center", va="center", color="white", fontweight="bold")
        bottom += heights
    axis.set_xticks(positions, [MODEL_LABELS[m] for m in MODELS]); axis.set_ylim(0, 100)
    axis.set_ylabel("Normalized absolute SHAP attribution mass (%)")
    axis.set_title("Sen1Floods11 modality attribution" if dataset == "sen1floods11" else "STURM-Flood channel attribution")
    axis.legend(frameon=False, loc="upper center", ncols=2, bbox_to_anchor=(.5, -.10)); axis.grid(axis="y", alpha=.2); axis.spines[["top", "right"]].set_visible(False)
    path = output / f"shap_global__{dataset}.png"; save(fig, plt, path)
    record = base_record(path.name, "global_shap", dataset, None, "Three-model normalized absolute attribution comparison", None, None, sources)
    record.update({"models_or_stages_displayed": list(MODELS), "color_convention": dict(zip(categories, ("#3978B5", "#D97932"))),
                   "metric_annotations": values, "shap_map_definition": "Normalized absolute saved SHAP attribution mass; not causal importance."})
    return record


def validate_sources(root: Path) -> dict[str, Any]:
    sources: set[str] = set()
    samples = {d: {s for s, _ in cases} for d, cases in RAW_CASES.items()}
    for dataset, (_model, sample, _purpose) in PP_CASES.items(): samples[dataset].add(sample)
    for dataset, (sample, _purpose) in SHAP_CASES.items(): samples[dataset].add(sample)
    for dataset, ids in samples.items():
        for sample in ids:
            input_source, _dem = dataset_sources(root, dataset, sample); sources.add(str(require_file(input_source)))
            ref_truth = ref_valid = None
            for model in MODELS:
                path = require_file(raw_path(root, dataset, model, sample)); sources.add(str(path)); _pred, truth, valid = load_raw(path)
                if ref_truth is None: ref_truth, ref_valid = truth, valid
                elif not np.array_equal(ref_truth, truth) or not np.array_equal(ref_valid, valid):
                    raise ReportIntegrityError(f"GT/valid mismatch across models: {dataset}/{sample}")
    for dataset, (model, sample, _purpose) in PP_CASES.items():
        raw, truth, valid = load_raw(raw_path(root, dataset, model, sample))
        for stage, _label in STAGES[1:]:
            path = require_file(processed_path(root, dataset, model, stage, sample)); sources.add(str(path))
            if load_processed(path, sample, stage).shape != raw.shape:
                raise ReportIntegrityError(f"Processed shape mismatch: {path}")
        if raw.shape != truth.shape or truth.shape != valid.shape:
            raise ReportIntegrityError(f"Raw shape mismatch: {dataset}/{sample}")
    for dataset, (sample, _purpose) in SHAP_CASES.items():
        _pred, _truth, valid = load_raw(raw_path(root, dataset, "unet", sample))
        for model in MODELS:
            directory = shap_dir(root, dataset, model, sample)
            for name in ("shap_values.npz", "channel_contributions.csv", "target.json", "run_metadata.json"):
                sources.add(str(require_file(directory / name)))
            path = directory / "shap_values.npz"
            with np.load(path, allow_pickle=False) as saved:
                expected = 15 if dataset == "sen1floods11" else 2
                if str(saved["sample_id"].item()) != sample or saved["shap_values"].shape != (expected, *valid.shape):
                    raise ReportIntegrityError(f"Invalid saved SHAP archive: {path}")
                if not np.isfinite(saved["shap_values"]).all() or bool(saved["dem_included"].item()):
                    raise ReportIntegrityError(f"Invalid/non-finite or DEM-inclusive SHAP archive: {path}")
    global_values = {}
    for dataset in ("sen1floods11", "sturmflood"):
        global_values[dataset] = {}
        for model in MODELS:
            values, paths = aggregate_shap(root, dataset, model); global_values[dataset][model] = values; sources.update(paths)
    return {"all_required_sources_exist": True, "source_file_count": len(sources), "source_files": sorted(sources), "verified_global_shap_percentages": global_values}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/reporting/final_report_visualizations_v2"))
    args = parser.parse_args(); root = args.project_root.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite V2 reporting directory: {output}")
    integrity = validate_sources(root)
    output.mkdir(parents=True)
    figures = []
    for dataset, cases in RAW_CASES.items():
        for sample, purpose in cases:
            figures.extend((render_raw(root, output, dataset, sample, purpose),
                            render_overlay(root, output, dataset, sample, purpose),
                            render_raw_errors(root, output, dataset, sample, purpose)))
    for dataset, (model, sample, purpose) in PP_CASES.items():
        figures.extend((render_pp_masks(root, output, dataset, model, sample, purpose),
                        render_pp_errors(root, output, dataset, model, sample, purpose),
                        render_pp_changes(root, output, dataset, model, sample, purpose)))
    for dataset, (sample, purpose) in SHAP_CASES.items():
        figures.append(render_local_shap(root, output, dataset, sample, purpose))
    for dataset in ("sen1floods11", "sturmflood"):
        figures.append(render_global_shap(root, output, dataset))
    manifest = {
        "output_version": "final_report_visualizations_v2", "dpi": 300,
        "reporting_only": True, "training_performed": False,
        "inference_performed": False, "postprocessing_recomputed": False,
        "shap_recomputed": False, "tuning_performed": False,
        "existing_artifacts_modified": False,
        "source_validation_completed_before_output_creation": True,
        "semantic_error_color_convention": ERROR_COLORS,
        "postprocessing_change_color_convention": CHANGE_COLORS,
        "ground_truth_overlay_convention": {"color": OVERLAY_COLOR, "alpha": .48},
        "replaced_v1_sample": {"removed": "EMSR470_AOI01_16_25_1_2", "replacement": "EMSR460_AOI01_05_04_2_1"},
        "integrity": integrity, "figures": figures,
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False); handle.write("\n")
    print(f"Created {len(figures)} frozen-artifact V2 report figures in {output}")


if __name__ == "__main__":
    main()
