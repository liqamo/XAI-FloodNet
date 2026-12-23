"""Apply validation-selected post-processing parameters to saved TEST masks.

This module is deliberately application-only: it loads one frozen parameter
file, has no candidate/search logic, and never performs model inference.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import rasterio

from evaluation.metric_core import metrics_from_confusion
from postprocessing.operations import (
    apply_dem_filter,
    calculate_slope_degrees,
    median_denoise,
    morphological_process,
    remove_small_objects,
)

MODELS = ("unet", "swin_unet")
SUPPORTED_MODELS = (*MODELS, "ultralight_vm_unet")
DATASETS = ("sen1floods11", "sturmflood")
RUN_NAME = "paper_prelim_v1"
COUNT_KEYS = ("tp", "tn", "fp", "fn")
EXPERIMENTS = (
    "E0_raw_baseline",
    "E1_median",
    "E2_morphology",
    "E3_small_objects",
    "E4_dem",
    "E5_classical_combined",
    "E6_final_combined",
)

# This is a safety contract, not a search space. Execution still reads the
# actual values from selected_params.json and aborts if they were changed.
FROZEN_PARAMETERS = {
    "sen1floods11": {
        "denoising": {"kernel_size": 3},
        "morphology": {"operation": "opening", "size": 3},
        "small_object_removal": {"connectivity": 8, "min_size": 16},
        "dem_filter": {"family": "slope_only", "slope_threshold": 20},
    },
    "sturmflood": {
        "denoising": {"kernel_size": 3},
        "morphology": {"operation": "opening", "size": 3},
        "small_object_removal": {"connectivity": 8, "min_size": 8},
        "dem_filter": {"family": "slope_only", "slope_threshold": 20},
    },
}

FROZEN_PARAMETERS_BY_RUN = {
    RUN_NAME: FROZEN_PARAMETERS,
    "paper_final_gpu_v1": {
        "sen1floods11": {
            "denoising": {"kernel_size": 3},
            "morphology": {"operation": "opening", "size": 3},
            "small_object_removal": {"connectivity": 8, "min_size": 4},
            "dem_filter": {"family": "slope_only", "slope_threshold": 20},
        },
        "sturmflood": {
            "denoising": {"kernel_size": 5},
            "morphology": {"operation": "opening", "size": 5},
            "small_object_removal": {"connectivity": 8, "min_size": 64},
            "dem_filter": {"family": "slope_only", "slope_threshold": 20},
        },
    },
}


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _assert_test_input(path: Path) -> None:
    parts = tuple(part.lower() for part in path.parts)
    if "validation" in parts or any(part.startswith("validation_") for part in parts):
        raise RuntimeError(f"Refusing validation input during TEST application: {path}")
    if "test" not in parts and "evaluation" not in parts:
        raise RuntimeError(f"Input is not recognisably TEST-scoped: {path}")


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_frozen_parameters(
    root: Path, dataset: str, run_name: str = RUN_NAME
) -> dict[str, Any]:
    if run_name not in FROZEN_PARAMETERS_BY_RUN:
        raise RuntimeError(f"No approved frozen-parameter contract for run: {run_name}")
    approved = FROZEN_PARAMETERS_BY_RUN[run_name][dataset]
    path = (
        root / "outputs" / "postprocessing" / dataset / run_name
        / "validation_calibration" / "selected_params.json"
    )
    selected = _read_json(path)
    if selected.get("dataset") != dataset:
        raise RuntimeError(f"Selected-parameter dataset mismatch in {path}")
    actual = {key: selected.get(key) for key in approved}
    if actual != approved:
        raise RuntimeError(
            f"Frozen parameters in {path} do not match the approved settings: "
            f"expected={approved!r}, actual={actual!r}"
        )
    return selected


def evaluation_dir(
    root: Path, model: str, dataset: str, run_name: str = RUN_NAME
) -> Path:
    return root / "outputs" / model / dataset / run_name / "evaluation"


def load_test_manifest(root: Path, path: Path) -> dict[str, dict[str, Any]]:
    _assert_test_input(path)
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            sample_id = record["sample_id"]
            if sample_id in records:
                raise ValueError(f"Duplicate TEST sample ID: {sample_id}")
            prediction_path = _resolve(root, record["prediction_file"])
            dem_path = _resolve(root, record["references"]["dem"])
            _assert_test_input(prediction_path)
            _assert_test_input(dem_path)
            if prediction_path.name != f"{sample_id}.npz":
                raise ValueError(f"Manifest prediction mismatch for {sample_id}")
            record["_prediction_path"] = prediction_path
            record["_dem_path"] = dem_path
            records[sample_id] = record
    if not records:
        raise RuntimeError(f"Empty TEST manifest: {path}")
    return records


def load_npz(record: dict[str, Any]) -> dict[str, np.ndarray]:
    path = record["_prediction_path"]
    with np.load(path, allow_pickle=False) as saved:
        required = {"prediction", "ground_truth", "valid_mask"}
        missing = required - set(saved.files)
        if missing:
            raise ValueError(f"Missing arrays in {path}: {sorted(missing)}")
        return {key: saved[key] for key in required}


def confusion(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict[str, int]:
    pred = np.asarray(prediction).squeeze().astype(bool)
    truth = np.asarray(target).squeeze() >= 0.5
    keep = np.asarray(valid).squeeze() > 0
    if pred.ndim != 2 or pred.shape != truth.shape or pred.shape != keep.shape:
        raise ValueError("Prediction, ground truth, and valid mask must be matching 2-D arrays")
    return {
        "tp": int((pred & truth & keep).sum()),
        "tn": int((~pred & ~truth & keep).sum()),
        "fp": int((pred & ~truth & keep).sum()),
        "fn": int((~pred & truth & keep).sum()),
    }


def _add_counts(total: dict[str, int], counts: dict[str, int]) -> None:
    for key in COUNT_KEYS:
        total[key] += counts[key]


def reproduce_raw_test_metrics(
    records: dict[str, dict[str, Any]], metrics_path: Path
) -> dict[str, Any]:
    """Recompute all raw TEST counts and require an exact saved-count match."""
    totals = {key: 0 for key in COUNT_KEYS}
    for record in records.values():
        arrays = load_npz(record)
        _add_counts(
            totals,
            confusion(arrays["prediction"], arrays["ground_truth"], arrays["valid_mask"]),
        )
    saved = _read_json(metrics_path)
    if saved.get("split") != "test" or saved.get("threshold") != 0.5:
        raise RuntimeError(f"Unexpected TEST baseline metadata in {metrics_path}")
    expected = saved.get("test", {})
    mismatch = {
        key: {"recomputed": totals[key], "saved": expected.get(key)}
        for key in COUNT_KEYS if totals[key] != expected.get(key)
    }
    if mismatch:
        raise RuntimeError(f"RAW TEST safety check failed for {metrics_path}: {mismatch}")
    return metrics_from_confusion(**totals)


def _mask2d(value: np.ndarray) -> np.ndarray:
    mask = np.asarray(value).squeeze()
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2-D mask, got {value.shape}")
    return mask.astype(bool, copy=False)


def _valid_step(mask: np.ndarray, valid: np.ndarray, operation: Any) -> np.ndarray:
    """Force invalid pixels false before and after one operation."""
    isolated = _mask2d(mask) & valid
    result = _mask2d(operation(isolated))
    if result.shape != valid.shape:
        raise ValueError("Post-processed prediction and valid mask shapes differ")
    return result & valid


def load_dem_context(record: dict[str, Any], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = record["_dem_path"]
    with rasterio.open(path) as source:
        dem = source.read(1, masked=False).astype(np.float64)
        valid_dem = np.isfinite(dem)
        if source.nodata is not None and np.isfinite(source.nodata):
            valid_dem &= dem != source.nodata
        if dem.shape != shape:
            raise ValueError(f"DEM/prediction shape mismatch for {path}: {dem.shape} vs {shape}")
        slope, valid_dem, _metadata = calculate_slope_degrees(
            dem, source.transform, source.crs, valid_dem
        )
    return dem, slope, valid_dem


def apply_experiments(
    prediction: np.ndarray,
    valid_mask: np.ndarray,
    parameters: dict[str, Any],
    dem_context: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, np.ndarray]:
    """Apply only the seven predefined E0--E6 experiment definitions."""
    valid = _mask2d(valid_mask)
    raw = _mask2d(prediction) & valid
    denoising = parameters["denoising"]
    morphology = parameters["morphology"]
    small = parameters["small_object_removal"]
    dem_params = parameters["dem_filter"]
    if small.get("connectivity") != 8:
        raise RuntimeError("Validated small-object operation requires 8-connectivity")
    dem, slope, valid_dem = dem_context

    def median(mask: np.ndarray) -> np.ndarray:
        return _valid_step(mask, valid, lambda item: median_denoise(item, denoising["kernel_size"]))

    def morph(mask: np.ndarray) -> np.ndarray:
        return _valid_step(
            mask, valid,
            lambda item: morphological_process(item, morphology["operation"], morphology["size"]),
        )

    def small_objects(mask: np.ndarray) -> np.ndarray:
        return _valid_step(mask, valid, lambda item: remove_small_objects(item, small["min_size"]))

    def dem_filter(mask: np.ndarray) -> np.ndarray:
        return _valid_step(
            mask, valid,
            lambda item: apply_dem_filter(item, dem, slope, valid_dem, **dem_params)[0],
        )

    e1 = median(raw)
    e2 = morph(raw)
    e3 = small_objects(raw)
    e4 = dem_filter(raw)
    e5 = small_objects(morph(median(raw)))
    e6 = dem_filter(e5)
    return dict(zip(EXPERIMENTS, (raw, e1, e2, e3, e4, e5, e6)))


def delta_metrics(metrics: dict[str, Any], raw: dict[str, Any]) -> dict[str, float | None]:
    return {
        "delta_iou": metrics["iou"] - raw["iou"],
        "delta_f1": metrics["f1"] - raw["f1"],
        "fp_reduction_percent": (
            100.0 * (raw["fp"] - metrics["fp"]) / raw["fp"] if raw["fp"] else 0.0
        ),
        "recall_change": metrics["recall"] - raw["recall"],
    }


def _experiment_parameters(parameters: dict[str, Any], experiment: str) -> dict[str, Any]:
    mapping = {
        "E0_raw_baseline": {},
        "E1_median": {"denoising": parameters["denoising"]},
        "E2_morphology": {"morphology": parameters["morphology"]},
        "E3_small_objects": {"small_object_removal": parameters["small_object_removal"]},
        "E4_dem": {"dem_filter": parameters["dem_filter"]},
        "E5_classical_combined": {key: parameters[key] for key in ("denoising", "morphology", "small_object_removal")},
        "E6_final_combined": {
            key: parameters[key]
            for key in ("denoising", "morphology", "small_object_removal", "dem_filter")
        },
    }
    return mapping[experiment]


def _save_mask(path: Path, prediction: np.ndarray, sample_id: str, experiment: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        prediction=prediction.astype(np.uint8),
        sample_id=np.asarray(sample_id),
        experiment=np.asarray(experiment),
    )


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def apply_dataset(
    root: Path,
    dataset: str,
    smoke_test: bool = False,
    run_name: str = RUN_NAME,
    models: tuple[str, ...] = MODELS,
    parameters_run_name: str | None = None,
) -> Path:
    parameters_run_name = parameters_run_name or run_name
    parameters = load_frozen_parameters(root, dataset, parameters_run_name)
    records_by_model = {
        model: load_test_manifest(
            root, evaluation_dir(root, model, dataset, run_name) / "manifest.jsonl"
        )
        for model in models
    }
    if any(
        set(records_by_model[models[0]]) != set(records_by_model[model])
        for model in models[1:]
    ):
        raise RuntimeError("Selected models' TEST sample IDs differ")

    raw_metrics = {
        model: reproduce_raw_test_metrics(
            records_by_model[model],
            evaluation_dir(root, model, dataset, run_name) / "test_metrics.json",
        )
        for model in models
    }
    for model in models:
        counts = {key: raw_metrics[model][key] for key in COUNT_KEYS}
        print(f"RAW TEST safety check passed: dataset={dataset} model={model} counts={counts}")

    output = root / "outputs" / "postprocessing" / dataset / run_name / "test_application"
    if smoke_test:
        output = output / "smoke_test"
    output.mkdir(parents=True, exist_ok=True)
    totals = {
        model: {experiment: {key: 0 for key in COUNT_KEYS} for experiment in EXPERIMENTS}
        for model in models
    }
    processed_sample_ids: list[str] = []

    sample_ids: Iterable[str] = records_by_model[models[0]]
    if smoke_test:
        sample_ids = [next(iter(sample_ids))]
    for sample_id in sample_ids:
        processed_sample_ids.append(sample_id)
        for model in models:
            record = records_by_model[model][sample_id]
            arrays = load_npz(record)
            shape = _mask2d(arrays["prediction"]).shape
            experiments = apply_experiments(
                arrays["prediction"], arrays["valid_mask"], parameters,
                load_dem_context(record, shape),
            )
            for experiment, prediction in experiments.items():
                _add_counts(
                    totals[model][experiment],
                    confusion(prediction, arrays["ground_truth"], arrays["valid_mask"]),
                )
                if experiment != "E0_raw_baseline":
                    _save_mask(
                        output / "processed_predictions" / model / experiment.split("_")[0] / f"{sample_id}.npz",
                        prediction, sample_id, experiment,
                    )

    rows: list[dict[str, Any]] = []
    for model in models:
        baseline = (
            metrics_from_confusion(**totals[model]["E0_raw_baseline"])
            if smoke_test else raw_metrics[model]
        )
        for experiment in EXPERIMENTS:
            metrics = baseline if (not smoke_test and experiment == "E0_raw_baseline") else metrics_from_confusion(**totals[model][experiment])
            deltas = ({"delta_iou": None, "delta_f1": None, "fp_reduction_percent": None, "recall_change": None}
                      if experiment == "E0_raw_baseline" else delta_metrics(metrics, baseline))
            rows.append({
                "dataset": dataset,
                "model": model,
                "experiment": experiment,
                "frozen_parameters": json.dumps(_experiment_parameters(parameters, experiment), sort_keys=True),
                **metrics,
                **deltas,
            })

    summary = {
        "dataset": dataset,
        "test_application_only": True,
        "tuning_or_selection_performed_on_test": False,
        "threshold": 0.5,
        "smoke_test": smoke_test,
        "processed_sample_count": len(processed_sample_ids),
        "processed_sample_ids": processed_sample_ids,
        "models": list(models),
        "selected_parameters_transferred_without_recalibration": parameters_run_name != run_name,
        "raw_safety_checks": {model: {key: raw_metrics[model][key] for key in COUNT_KEYS} for model in models},
        "selected_params_file": str(root / "outputs" / "postprocessing" / dataset / parameters_run_name / "validation_calibration" / "selected_params.json"),
        "frozen_parameters": {
            key: parameters[key]
            for key in FROZEN_PARAMETERS_BY_RUN[parameters_run_name][dataset]
        },
    }
    _write_csv(output / "test_results.csv", rows)
    _write_json(output / "test_results.json", rows)
    _write_json(output / "test_summary.json", summary)
    print(f"TEST post-processing {'smoke test' if smoke_test else 'application'} complete: {output}")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply frozen post-processing to saved TEST predictions")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--run-name", default=RUN_NAME)
    parser.add_argument("--model", choices=SUPPORTED_MODELS)
    parser.add_argument(
        "--parameters-run-name",
        default=None,
        help="Frozen validation-calibration run to transfer without recalibration",
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="After complete raw safety checks, process only one shared sample into smoke_test/",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    apply_dataset(
        args.project_root.resolve(),
        args.dataset,
        args.smoke_test,
        args.run_name,
        (args.model,) if args.model else MODELS,
        args.parameters_run_name,
    )
