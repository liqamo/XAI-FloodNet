"""Calibrate XAI-FloodNet post-processing on validation predictions only.

This module deliberately has no split argument and constructs every input path
with the literal ``evaluation/validation``. It never discovers evaluation roots.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import rasterio

from evaluation.metric_core import metrics_from_confusion
from postprocessing.operations import (
    apply_dem_filter,
    calculate_slope_degrees,
    component_sizes,
    median_denoise,
    morphological_process,
    remove_small_objects,
)

MODELS = ("unet", "swin_unet")
DATASETS = ("sen1floods11", "sturmflood")
RUN_NAME = "paper_prelim_v1"
COUNT_KEYS = ("tp", "tn", "fp", "fn")


def _assert_validation_path(path: Path) -> None:
    parts = [part.lower() for part in path.parts]
    if "test" in parts or "testing" in parts:
        raise RuntimeError(f"Refusing non-validation path: {path}")
    if not any(part == "validation" or part.startswith("validation_") for part in parts):
        raise RuntimeError(f"Path is not explicitly validation-scoped: {path}")


def validation_dir(root: Path, model: str, dataset: str, run_name: str = RUN_NAME) -> Path:
    path = root / "outputs" / model / dataset / run_name / "evaluation" / "validation"
    _assert_validation_path(path)
    return path


def _read_json(path: Path) -> Any:
    _assert_validation_path(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    _assert_validation_path(path)
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            sample_id = record["sample_id"]
            if sample_id in records:
                raise ValueError(f"Duplicate validation sample ID: {sample_id}")
            prediction = Path(record["prediction_file"])
            _assert_validation_path(prediction)
            if prediction.name != f"{sample_id}.npz":
                raise ValueError(f"Manifest prediction mismatch for {sample_id}")
            records[sample_id] = record
    if not records:
        raise RuntimeError(f"Empty validation manifest: {path}")
    return records


def confusion(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict[str, int]:
    pred = np.asarray(prediction).squeeze().astype(bool)
    truth = np.asarray(target).squeeze() >= 0.5
    keep = np.asarray(valid).squeeze() > 0
    if pred.shape != truth.shape or pred.shape != keep.shape:
        raise ValueError("Prediction, ground truth, and valid mask shapes differ")
    return {
        "tp": int((pred & truth & keep).sum()),
        "tn": int((~pred & ~truth & keep).sum()),
        "fp": int((pred & ~truth & keep).sum()),
        "fn": int((~pred & truth & keep).sum()),
    }


def add_counts(total: dict[str, int], counts: dict[str, int]) -> None:
    for key in COUNT_KEYS:
        total[key] += counts[key]


def load_npz(record: dict[str, Any]) -> dict[str, np.ndarray]:
    path = Path(record["prediction_file"])
    _assert_validation_path(path)
    with np.load(path, allow_pickle=False) as saved:
        required = {"prediction", "ground_truth", "valid_mask"}
        if not required.issubset(saved.files):
            raise ValueError(f"Missing arrays in {path}: {sorted(required - set(saved.files))}")
        return {key: saved[key] for key in required}


def reproduce_raw_metrics(records: dict[str, dict[str, Any]], metrics_path: Path) -> dict[str, Any]:
    totals = {key: 0 for key in COUNT_KEYS}
    for record in records.values():
        arrays = load_npz(record)
        add_counts(totals, confusion(arrays["prediction"], arrays["ground_truth"], arrays["valid_mask"]))
    saved = _read_json(metrics_path)
    if saved.get("split") != "validation" or saved.get("threshold") != 0.5:
        raise RuntimeError(f"Unexpected baseline metadata in {metrics_path}")
    expected = saved.get("validation", {})
    mismatch = {key: (totals[key], expected.get(key)) for key in COUNT_KEYS if totals[key] != expected.get(key)}
    if mismatch:
        raise RuntimeError(f"RAW validation safety check failed for {metrics_path}: {mismatch}")
    return metrics_from_confusion(**totals)


def delta_metrics(metrics: dict[str, Any], raw: dict[str, Any]) -> dict[str, float]:
    fp_reduction = 0.0 if raw["fp"] == 0 else 100.0 * (raw["fp"] - metrics["fp"]) / raw["fp"]
    return {
        "delta_iou": metrics["iou"] - raw["iou"],
        "delta_f1": metrics["f1"] - raw["f1"],
        "fp_reduction_percent": fp_reduction,
        "recall_change": metrics["recall"] - raw["recall"],
    }


def evaluate_operation(
    records: dict[str, dict[str, Any]], operation: Callable[[np.ndarray, dict[str, Any]], np.ndarray]
) -> dict[str, Any]:
    totals = {key: 0 for key in COUNT_KEYS}
    for record in records.values():
        arrays = load_npz(record)
        processed = apply_with_valid_mask(
            arrays["prediction"], arrays["valid_mask"], operation, record
        )
        add_counts(totals, confusion(processed, arrays["ground_truth"], arrays["valid_mask"]))
    return metrics_from_confusion(**totals)


def apply_with_valid_mask(
    prediction: np.ndarray,
    valid_mask: np.ndarray,
    operation: Callable[[np.ndarray, dict[str, Any]], np.ndarray],
    record: dict[str, Any],
) -> np.ndarray:
    """Isolate invalid pixels before and after any post-processing operation."""
    prediction_2d = np.asarray(prediction).squeeze().astype(bool)
    valid_2d = np.asarray(valid_mask).squeeze() > 0
    if prediction_2d.shape != valid_2d.shape:
        raise ValueError("Prediction and valid mask shapes differ")
    isolated = prediction_2d & valid_2d
    processed = np.asarray(operation(isolated, record)).squeeze().astype(bool)
    if processed.shape != valid_2d.shape:
        raise ValueError("Post-processed prediction and valid mask shapes differ")
    return processed & valid_2d


def _params_key(parameters: dict[str, Any]) -> str:
    return json.dumps(parameters, sort_keys=True, separators=(",", ":"))


def append_candidate(
    rows: list[dict[str, Any]], dataset: str, experiment: str, parameters: dict[str, Any],
    model_metrics: dict[str, dict[str, Any]], raw: dict[str, dict[str, Any]],
) -> None:
    mean_iou = float(np.mean([model_metrics[m]["iou"] for m in MODELS]))
    mean_f1 = float(np.mean([model_metrics[m]["f1"] for m in MODELS]))
    for model in MODELS:
        row = {"dataset": dataset, "model": model, "experiment": experiment,
               "parameters": _params_key(parameters), **model_metrics[model],
               **delta_metrics(model_metrics[model], raw[model]),
               "mean_model_flood_iou": mean_iou, "mean_model_f1": mean_f1}
        rows.append(row)


def select_candidate(rows: list[dict[str, Any]], experiment: str) -> dict[str, Any]:
    unique: dict[str, tuple[float, float]] = {}
    for row in rows:
        if row["experiment"] == experiment:
            unique[row["parameters"]] = (row["mean_model_flood_iou"], row["mean_model_f1"])
    if not unique:
        raise RuntimeError(f"No candidates for {experiment}")
    selected = max(unique, key=lambda key: (unique[key][0], unique[key][1]))
    return json.loads(selected)


def dem_context(record: dict[str, Any], expected_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    dem_path = Path(record["references"]["dem"])
    _assert_validation_path(dem_path)
    with rasterio.open(dem_path) as source:
        dem = source.read(1, masked=False).astype(np.float64)
        valid = np.isfinite(dem)
        if source.nodata is not None and np.isfinite(source.nodata):
            valid &= dem != source.nodata
        if dem.shape != expected_shape:
            raise ValueError(f"DEM/prediction shape mismatch for {dem_path}: {dem.shape} vs {expected_shape}")
        slope, valid, metadata = calculate_slope_degrees(dem, source.transform, source.crs, valid)
        valid_elevation = dem[valid]
        valid_slope = slope[valid]
        nodata = source.nodata
        if nodata is not None and not np.isfinite(nodata):
            nodata = None
        metadata.update({"sample_id": record["sample_id"], "dem_path": str(dem_path),
                         "transform": list(source.transform)[:6], "nodata": nodata,
                         "invalid_pixel_count": int((~valid).sum()),
                         "elevation_min": float(valid_elevation.min()),
                         "elevation_max": float(valid_elevation.max()),
                         "elevation_percentile_values": {
                             str(q): float(np.percentile(valid_elevation, q))
                             for q in (95, 97.5, 99)
                         },
                         "slope_min_degrees": float(valid_slope.min()),
                         "slope_max_degrees": float(valid_slope.max()),
                         "slope_percentiles_degrees": {
                             str(q): float(np.percentile(valid_slope, q))
                             for q in (50, 90, 95, 97.5, 99)
                         }})
    return dem, slope, valid, metadata


def component_statistics(records_by_model: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    result: dict[str, Any] = {"connectivity": 8, "models": {}}
    for model, records in records_by_model.items():
        sizes = []
        per_tile = []
        for record in records.values():
            arrays = load_npz(record)
            isolated_prediction = (
                np.asarray(arrays["prediction"]).squeeze().astype(bool)
                & (np.asarray(arrays["valid_mask"]).squeeze() > 0)
            )
            values = component_sizes(isolated_prediction)
            sizes.extend(values.tolist())
            per_tile.append({"sample_id": record["sample_id"], "component_count": int(values.size),
                             "flood_pixels": int(values.sum())})
        array = np.asarray(sizes, dtype=np.int64)
        result["models"][model] = {
            "component_count": int(array.size), "flood_pixels": int(array.sum()),
            "minimum": int(array.min()) if array.size else None,
            "maximum": int(array.max()) if array.size else None,
            "mean": float(array.mean()) if array.size else None,
            "percentiles": {str(q): float(np.percentile(array, q)) if array.size else None
                            for q in (25, 50, 75, 90, 95, 97.5, 99)},
            "counts_below_threshold": {str(t): int((array < t).sum()) for t in (4, 8, 16, 32, 64)},
            "per_tile": per_tile,
        }
    return result


def calibrate(root: Path, dataset: str, run_name: str = RUN_NAME) -> None:
    records = {
        m: load_manifest(validation_dir(root, m, dataset, run_name) / "manifest.jsonl")
        for m in MODELS
    }
    if set(records[MODELS[0]]) != set(records[MODELS[1]]):
        raise RuntimeError("U-Net and Swin-U-Net validation sample IDs differ")
    raw = {
        m: reproduce_raw_metrics(
            records[m],
            validation_dir(root, m, dataset, run_name) / "validation_metrics.json",
        )
        for m in MODELS
    }

    output = root / "outputs" / "postprocessing" / dataset / run_name / "validation_calibration"
    _assert_validation_path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    append_candidate(rows, dataset, "E0_raw_baseline", {}, raw, raw)

    for size in (3, 5):
        metrics = {m: evaluate_operation(records[m], lambda mask, _r, s=size: median_denoise(mask, s)) for m in MODELS}
        append_candidate(rows, dataset, "E1_median", {"kernel_size": size}, metrics, raw)
    selected_median = select_candidate(rows, "E1_median")

    for operation in ("opening", "closing", "opening_then_closing"):
        for size in (3, 5):
            metrics = {m: evaluate_operation(records[m], lambda mask, _r, op=operation, s=size: morphological_process(mask, op, s)) for m in MODELS}
            append_candidate(rows, dataset, "E2_morphology", {"operation": operation, "size": size}, metrics, raw)
    selected_morphology = select_candidate(rows, "E2_morphology")

    for threshold in (4, 8, 16, 32, 64):
        metrics = {m: evaluate_operation(records[m], lambda mask, _r, t=threshold: remove_small_objects(mask, t)) for m in MODELS}
        append_candidate(rows, dataset, "E3_small_objects", {"min_size": threshold, "connectivity": 8}, metrics, raw)
    selected_small = select_candidate(rows, "E3_small_objects")

    dem_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = {}
    first_model_records = records[MODELS[0]]
    for sample_id, record in first_model_records.items():
        shape = load_npz(record)["prediction"].squeeze().shape
        dem_cache[sample_id] = dem_context(record, shape)
    dem_stats = {"tiles": [context[3] for context in dem_cache.values()]}
    dem_stats["summary"] = {
        "crs_types": sorted({item["crs_type"] for item in dem_stats["tiles"]}),
        "column_pixel_size_metres_range": [min(item["column_pixel_size_metres"] for item in dem_stats["tiles"]), max(item["column_pixel_size_metres"] for item in dem_stats["tiles"])],
        "row_pixel_size_metres_range": [min(item["row_pixel_size_metres"] for item in dem_stats["tiles"]), max(item["row_pixel_size_metres"] for item in dem_stats["tiles"])],
    }

    dem_candidates = ([{"family": "slope_only", "slope_threshold": s} for s in (10, 15, 20)] +
                      [{"family": "relative_elevation_only", "elevation_percentile": p} for p in (95, 97.5, 99)] +
                      [{"family": "combined", "slope_threshold": s, "elevation_percentile": p}
                       for s in (10, 15, 20) for p in (95, 97.5, 99)])
    for parameters in dem_candidates:
        def dem_op(mask: np.ndarray, record: dict[str, Any], p=parameters) -> np.ndarray:
            dem, slope, valid, _meta = dem_cache[record["sample_id"]]
            return apply_dem_filter(mask, dem, slope, valid, **p)[0]
        metrics = {m: evaluate_operation(records[m], dem_op) for m in MODELS}
        append_candidate(rows, dataset, "E4_dem", parameters, metrics, raw)
    selected_dem = select_candidate(rows, "E4_dem")

    def classical(mask: np.ndarray, _record: dict[str, Any]) -> np.ndarray:
        result = median_denoise(mask, selected_median["kernel_size"])
        result = morphological_process(result, selected_morphology["operation"], selected_morphology["size"])
        return remove_small_objects(result, selected_small["min_size"])
    classical_metrics = {m: evaluate_operation(records[m], classical) for m in MODELS}
    classical_parameters = {"median": selected_median, "morphology": selected_morphology, "small_objects": selected_small}
    append_candidate(rows, dataset, "E5_classical_combined", classical_parameters, classical_metrics, raw)

    def final(mask: np.ndarray, record: dict[str, Any]) -> np.ndarray:
        result = classical(mask, record)
        dem, slope, valid, _meta = dem_cache[record["sample_id"]]
        return apply_dem_filter(result, dem, slope, valid, **selected_dem)[0]
    final_metrics = {m: evaluate_operation(records[m], final) for m in MODELS}
    append_candidate(rows, dataset, "E6_final_combined", {**classical_parameters, "dem": selected_dem}, final_metrics, raw)

    selected = {"dataset": dataset, "selection_scope": "shared_across_unet_and_swin_unet",
                "primary_score": "mean validation flood IoU", "tie_breaker": "mean validation F1",
                "denoising": selected_median, "morphology": selected_morphology,
                "small_object_removal": selected_small, "dem_filter": selected_dem}
    summary = {"dataset": dataset, "validation_only": True, "models": list(MODELS),
               "raw_safety_check": "passed_exact_confusion_counts", "sample_count": len(first_model_records),
               "selected_params": selected, "E5_metrics": classical_metrics, "E6_metrics": final_metrics}
    _write_json(output / "candidate_results.json", rows)
    _write_csv(output / "candidate_results.csv", rows)
    _write_json(output / "selected_params.json", selected)
    _write_json(output / "component_statistics.json", component_statistics(records))
    _write_json(output / "dem_statistics.json", dem_stats)
    _write_json(output / "calibration_summary.json", summary)
    print(f"Calibration complete: {output}")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validation-only post-processing calibration")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--run-name", default=RUN_NAME)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    calibrate(arguments.project_root.resolve(), arguments.dataset, arguments.run_name)
