"""Shared, read-only artifact validation helpers for final reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATASETS = ("sen1floods11", "sturmflood")
MODELS = ("unet", "swin_unet")
EXPERIMENTS = (
    "E0_raw_baseline", "E1_median", "E2_morphology", "E3_small_objects",
    "E4_dem", "E5_classical_combined", "E6_final_combined",
)
COUNT_KEYS = ("tp", "tn", "fp", "fn")
RUN_NAME = "paper_prelim_v1"


class IntegrityError(RuntimeError):
    """Raised before reporting output is written when artifacts disagree."""


def read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise IntegrityError(f"Cannot read required JSON {path}: {exc}") from exc


def read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                record = json.loads(line)
                sample_id = record.get("sample_id")
                if not sample_id or sample_id in records:
                    raise IntegrityError(
                        f"Missing/duplicate sample_id in {path} at line {line_number}: {sample_id!r}"
                    )
                records[sample_id] = record
    except OSError as exc:
        raise IntegrityError(f"Cannot read required manifest {path}: {exc}") from exc
    if not records:
        raise IntegrityError(f"Empty manifest: {path}")
    return records


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def evaluation_dir(root: Path, model: str, dataset: str, run_name: str = RUN_NAME) -> Path:
    return root / "outputs" / model / dataset / run_name / "evaluation"


def postprocessing_dir(root: Path, dataset: str, run_name: str = RUN_NAME) -> Path:
    return root / "outputs" / "postprocessing" / dataset / run_name


def experiment_parameters(selected: dict[str, Any], experiment: str) -> dict[str, Any]:
    keys = {
        "E0_raw_baseline": (),
        "E1_median": ("denoising",),
        "E2_morphology": ("morphology",),
        "E3_small_objects": ("small_object_removal",),
        "E4_dem": ("dem_filter",),
        "E5_classical_combined": ("denoising", "morphology", "small_object_removal"),
        "E6_final_combined": (
            "denoising", "morphology", "small_object_removal", "dem_filter"
        ),
    }[experiment]
    return {key: selected[key] for key in keys}


def validate_dataset(root: Path, dataset: str, run_name: str = RUN_NAME) -> dict[str, Any]:
    """Validate provenance, counts, IDs, masks, and frozen parameters."""
    pp_dir = postprocessing_dir(root, dataset, run_name)
    selected_path = pp_dir / "validation_calibration" / "selected_params.json"
    summary_path = pp_dir / "test_application" / "test_summary.json"
    results_path = pp_dir / "test_application" / "test_results.json"
    selected = read_json(selected_path)
    summary = read_json(summary_path)
    rows = read_json(results_path)

    parameter_keys = ("denoising", "morphology", "small_object_removal", "dem_filter")
    frozen = {key: selected.get(key) for key in parameter_keys}
    if selected.get("dataset") != dataset:
        raise IntegrityError(f"Validation parameter dataset mismatch: {selected_path}")
    if selected.get("selection_scope") != "shared_across_unet_and_swin_unet":
        raise IntegrityError(f"Unexpected validation selection scope: {selected_path}")
    if summary.get("dataset") != dataset or summary.get("smoke_test") is not False:
        raise IntegrityError(f"Unexpected full TEST summary metadata: {summary_path}")
    if summary.get("test_application_only") is not True or summary.get(
        "tuning_or_selection_performed_on_test"
    ) is not False:
        raise IntegrityError(f"TEST-only safety flags failed: {summary_path}")
    if summary.get("frozen_parameters") != frozen:
        raise IntegrityError(
            f"Frozen TEST parameters do not equal validation-selected parameters for {dataset}"
        )

    manifests: dict[str, dict[str, dict[str, Any]]] = {}
    raw_metrics: dict[str, dict[str, Any]] = {}
    for model in MODELS:
        eval_dir = evaluation_dir(root, model, dataset, run_name)
        manifests[model] = read_manifest(eval_dir / "manifest.jsonl")
        metrics = read_json(eval_dir / "test_metrics.json")
        raw_metrics[model] = metrics
        if (metrics.get("dataset"), metrics.get("model"), metrics.get("split")) != (
            dataset, model, "test"
        ):
            raise IntegrityError(f"Raw TEST metric identity mismatch: {eval_dir / 'test_metrics.json'}")
        if metrics.get("sample_count") != len(manifests[model]):
            raise IntegrityError(f"Raw TEST sample count mismatch for {dataset}/{model}")

    ids = set(manifests[MODELS[0]])
    if ids != set(manifests[MODELS[1]]):
        raise IntegrityError(f"U-Net and Swin-U-Net TEST IDs differ for {dataset}")
    if summary.get("processed_sample_count") != len(ids):
        raise IntegrityError(f"Processed sample count mismatch for {dataset}")
    if set(summary.get("processed_sample_ids", [])) != ids:
        raise IntegrityError(f"Processed sample IDs mismatch for {dataset}")

    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    if not isinstance(rows, list):
        raise IntegrityError(f"Expected a JSON row list: {results_path}")
    for row in rows:
        key = (row.get("model"), row.get("experiment"))
        if row.get("dataset") != dataset or key in indexed:
            raise IntegrityError(f"Duplicate/misidentified result row in {results_path}: {key}")
        indexed[key] = row
    expected_keys = {(model, experiment) for model in MODELS for experiment in EXPERIMENTS}
    if set(indexed) != expected_keys:
        raise IntegrityError(f"Missing/unexpected E0-E6 rows in {results_path}")

    for model in MODELS:
        raw = raw_metrics[model].get("test", {})
        e0 = indexed[(model, "E0_raw_baseline")]
        summary_counts = summary.get("raw_safety_checks", {}).get(model, {})
        for key in COUNT_KEYS:
            if raw.get(key) != e0.get(key) or raw.get(key) != summary_counts.get(key):
                raise IntegrityError(
                    f"E0/raw TEST {key} mismatch for {dataset}/{model}: "
                    f"raw={raw.get(key)!r}, E0={e0.get(key)!r}, summary={summary_counts.get(key)!r}"
                )
        for experiment in EXPERIMENTS:
            row = indexed[(model, experiment)]
            try:
                recorded_parameters = json.loads(row["frozen_parameters"])
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise IntegrityError(f"Invalid frozen_parameters for {dataset}/{model}/{experiment}") from exc
            if recorded_parameters != experiment_parameters(selected, experiment):
                raise IntegrityError(f"Parameter provenance mismatch for {dataset}/{model}/{experiment}")
        for experiment in EXPERIMENTS[1:]:
            exp_code = experiment.split("_")[0]
            mask_dir = pp_dir / "test_application" / "processed_predictions" / model / exp_code
            mask_ids = {path.stem for path in mask_dir.glob("*.npz")}
            if mask_ids != ids:
                raise IntegrityError(
                    f"Saved mask IDs mismatch for {dataset}/{model}/{exp_code}: "
                    f"expected={len(ids)}, actual={len(mask_ids)}"
                )

    return {
        "dataset": dataset,
        "sample_count": len(ids),
        "sample_ids": sorted(ids),
        "selected_parameters": frozen,
        "selected_parameters_path": str(selected_path.resolve()),
        "results_path": str(results_path.resolve()),
        "rows": rows,
        "manifests": manifests,
        "checks": {
            "e0_matches_raw_test_counts": True,
            "dataset_model_sample_counts_match": True,
            "sample_id_sets_match": True,
            "e1_e6_prediction_sets_complete": True,
            "frozen_parameters_match_validation_selection": True,
        },
    }


def validate_all(root: Path, run_name: str = RUN_NAME) -> dict[str, dict[str, Any]]:
    return {dataset: validate_dataset(root, dataset, run_name) for dataset in DATASETS}
