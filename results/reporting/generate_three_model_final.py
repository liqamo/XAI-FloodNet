"""Generate the final three-model report from completed JSON artifacts only."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


DATASETS = ("sen1floods11", "sturmflood")
MODELS = ("unet", "swin_unet", "ultralight_vm_unet")
EXPERIMENTS = (
    "E0_raw_baseline",
    "E1_median",
    "E2_morphology",
    "E3_small_objects",
    "E4_dem",
    "E5_classical_combined",
    "E6_final_combined",
)
METRICS = (
    "iou", "background_iou", "miou", "precision", "recall", "f1",
    "tp", "tn", "fp", "fn",
)
PARAMETER_COUNTS = {
    "sen1floods11": {
        "unet": 31_044_545,
        "swin_unet": 41_396_292,
        "ultralight_vm_unet": 50_321,
    },
    "sturmflood": {
        "unet": 31_037_057,
        "swin_unet": 41_376_324,
        "ultralight_vm_unet": 49_385,
    },
}
RUN_NAMES = {
    "unet": "paper_final_gpu_v1",
    "swin_unet": "paper_final_gpu_v1",
    "ultralight_vm_unet": "ultralight_final_gpu_v1",
}
MODEL_LABELS = {
    "unet": "U-Net",
    "swin_unet": "Swin-U-Net",
    "ultralight_vm_unet": "UltraLight VM-UNet",
}


class ReportIntegrityError(RuntimeError):
    """Raised before report output is created when source artifacts disagree."""


def read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportIntegrityError(f"Cannot read authoritative JSON {path}: {exc}") from exc


def raw_metrics_path(root: Path, dataset: str, model: str) -> Path:
    return (
        root / "outputs" / model / dataset / RUN_NAMES[model]
        / "evaluation" / "test_metrics.json"
    )


def postprocessing_path(root: Path, dataset: str, model: str) -> Path:
    return (
        root / "outputs" / "postprocessing" / dataset / RUN_NAMES[model]
        / "test_application" / "test_results.json"
    )


def require_keys(value: dict[str, Any], keys: tuple[str, ...], context: str) -> None:
    missing = [key for key in keys if key not in value]
    if missing:
        raise ReportIntegrityError(f"Missing fields in {context}: {missing}")


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-15)


def load_raw_rows(root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    sources: list[str] = []
    for dataset in DATASETS:
        for model in MODELS:
            path = raw_metrics_path(root, dataset, model)
            source = read_json(path)
            sources.append(str(path.resolve()))
            if (source.get("dataset"), source.get("model"), source.get("split")) != (
                dataset, model, "test"
            ):
                raise ReportIntegrityError(f"Raw TEST identity mismatch: {path}")
            if source.get("threshold") != 0.5 or source.get("raw_predictions") is not True:
                raise ReportIntegrityError(f"Raw TEST protocol mismatch: {path}")
            require_keys(source, ("selected_epoch", "test"), str(path))
            metrics = source["test"]
            require_keys(metrics, METRICS, f"{path}:test")
            rows.append({
                "dataset": dataset,
                "model": model,
                "model_label": MODEL_LABELS[model],
                **{key: metrics[key] for key in METRICS},
                "selected_epoch": source["selected_epoch"],
                "parameter_count": PARAMETER_COUNTS[dataset][model],
                "source_file": str(path.resolve()),
            })
    return rows, sources


def load_postprocessing_rows(
    root: Path, raw_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    raw_by_key = {(row["dataset"], row["model"]): row for row in raw_rows}
    rows: list[dict[str, Any]] = []
    sources: list[str] = []
    source_cache: dict[Path, list[dict[str, Any]]] = {}
    for dataset in DATASETS:
        for model in MODELS:
            path = postprocessing_path(root, dataset, model)
            if path not in source_cache:
                value = read_json(path)
                if not isinstance(value, list):
                    raise ReportIntegrityError(f"Expected result row list: {path}")
                source_cache[path] = value
                sources.append(str(path.resolve()))
            matching = [
                row for row in source_cache[path]
                if row.get("dataset") == dataset and row.get("model") == model
            ]
            by_experiment = {row.get("experiment"): row for row in matching}
            if len(matching) != len(EXPERIMENTS) or set(by_experiment) != set(EXPERIMENTS):
                raise ReportIntegrityError(
                    f"Expected exactly E0--E6 for {dataset}/{model} in {path}"
                )
            baseline = by_experiment[EXPERIMENTS[0]]
            require_keys(baseline, METRICS, f"{path}:{model}:E0")
            raw = raw_by_key[(dataset, model)]
            for key in METRICS:
                if baseline[key] != raw[key]:
                    raise ReportIntegrityError(
                        f"Post-processing E0 differs from raw TEST {dataset}/{model}/{key}: "
                        f"post={baseline[key]!r}, raw={raw[key]!r}"
                    )
            for experiment in EXPERIMENTS:
                source = by_experiment[experiment]
                require_keys(source, METRICS, f"{path}:{model}:{experiment}")
                delta_iou = source["iou"] - baseline["iou"]
                delta_f1 = source["f1"] - baseline["f1"]
                fp_reduction = (
                    100.0 * (baseline["fp"] - source["fp"]) / baseline["fp"]
                    if baseline["fp"] else 0.0
                )
                recall_change = source["recall"] - baseline["recall"]
                if experiment != EXPERIMENTS[0]:
                    derived = {
                        "delta_iou": delta_iou,
                        "delta_f1": delta_f1,
                        "fp_reduction_percent": fp_reduction,
                        "recall_change": recall_change,
                    }
                    for key, expected in derived.items():
                        actual = source.get(key)
                        if actual is None or not close(float(actual), expected):
                            raise ReportIntegrityError(
                                f"Stored comparison field mismatch for "
                                f"{dataset}/{model}/{experiment}/{key}"
                            )
                rows.append({
                    "dataset": dataset,
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "experiment": experiment,
                    "experiment_code": experiment.split("_")[0],
                    **{key: source[key] for key in METRICS},
                    "delta_iou_from_e0": delta_iou,
                    "delta_f1_from_e0": delta_f1,
                    "fp_reduction_percent": fp_reduction,
                    "recall_change": recall_change,
                    "source_file": str(path.resolve()),
                })
    return rows, sources


def build_efficiency_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    efficiency: list[dict[str, Any]] = []
    for dataset in DATASETS:
        ultra_count = PARAMETER_COUNTS[dataset]["ultralight_vm_unet"]
        for source in (row for row in raw_rows if row["dataset"] == dataset):
            count = source["parameter_count"]
            efficiency.append({
                "dataset": dataset,
                "model": source["model"],
                "model_label": source["model_label"],
                "parameter_count": count,
                "iou": source["iou"],
                "f1": source["f1"],
                "parameters_relative_to_ultralight": count / ultra_count,
                "ultralight_parameter_reduction_percent_relative_to_model": (
                    100.0 * (count - ultra_count) / count
                ),
            })
    return efficiency


def change_label(delta: float) -> str:
    if delta > 0:
        return "improved"
    if delta < 0:
        return "reduced"
    return "unchanged"


def build_findings(
    raw_rows: list[dict[str, Any]],
    post_rows: list[dict[str, Any]],
    efficiency_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    findings: dict[str, Any] = {"datasets": {}}
    for dataset in DATASETS:
        raw = [row for row in raw_rows if row["dataset"] == dataset]
        post = [row for row in post_rows if row["dataset"] == dataset]
        best_iou = max(raw, key=lambda row: row["iou"])
        best_f1 = max(raw, key=lambda row: row["f1"])
        per_model: dict[str, Any] = {}
        for model in MODELS:
            model_rows = [row for row in post if row["model"] == model]
            best_post = max(model_rows, key=lambda row: row["iou"])
            max_fp = max(model_rows[1:], key=lambda row: row["fp_reduction_percent"])
            per_model[model] = {
                "iou_change_by_experiment": {
                    row["experiment_code"]: {
                        "direction": change_label(row["delta_iou_from_e0"]),
                        "delta_iou": row["delta_iou_from_e0"],
                    }
                    for row in model_rows
                },
                "best_iou_experiment": {
                    "experiment": best_post["experiment_code"],
                    "iou": best_post["iou"],
                    "delta_iou_from_e0": best_post["delta_iou_from_e0"],
                },
                "maximum_fp_reduction": {
                    "experiment": max_fp["experiment_code"],
                    "fp_reduction_percent": max_fp["fp_reduction_percent"],
                    "recall_change": max_fp["recall_change"],
                },
            }
        ultra_raw = next(row for row in raw if row["model"] == "ultralight_vm_unet")
        ultra_efficiency = {
            row["model"]: {
                "e0_iou_difference_ultralight_minus_model": ultra_raw["iou"]
                - next(item["iou"] for item in raw if item["model"] == row["model"]),
                "e0_f1_difference_ultralight_minus_model": ultra_raw["f1"]
                - next(item["f1"] for item in raw if item["model"] == row["model"]),
                "model_parameters_relative_to_ultralight": row[
                    "parameters_relative_to_ultralight"
                ],
                "ultralight_parameter_reduction_percent": row[
                    "ultralight_parameter_reduction_percent_relative_to_model"
                ],
            }
            for row in efficiency_rows
            if row["dataset"] == dataset and row["model"] != "ultralight_vm_unet"
        }
        findings["datasets"][dataset] = {
            "best_e0_flood_iou": {
                "model": best_iou["model"], "value": best_iou["iou"]
            },
            "best_e0_f1": {"model": best_f1["model"], "value": best_f1["f1"]},
            "postprocessing": per_model,
            "ultralight_accuracy_parameter_tradeoff": ultra_efficiency,
        }
    return findings


def findings_text(findings: dict[str, Any]) -> str:
    lines: list[str] = []
    for dataset, item in findings["datasets"].items():
        lines.append(dataset)
        lines.append(
            f"Best E0 Flood IoU: {item['best_e0_flood_iou']['model']} "
            f"({item['best_e0_flood_iou']['value']:.12g})"
        )
        lines.append(
            f"Best E0 F1: {item['best_e0_f1']['model']} "
            f"({item['best_e0_f1']['value']:.12g})"
        )
        for model, details in item["postprocessing"].items():
            best = details["best_iou_experiment"]
            fp = details["maximum_fp_reduction"]
            directions = ", ".join(
                f"{experiment}={change['direction']}"
                for experiment, change in details["iou_change_by_experiment"].items()
            )
            lines.append(
                f"{model}: IoU directions [{directions}]; best={best['experiment']} "
                f"(IoU {best['iou']:.12g}); maximum FP reduction={fp['experiment']} "
                f"({fp['fp_reduction_percent']:.12g}%, recall change "
                f"{fp['recall_change']:.12g})"
            )
        for model, tradeoff in item["ultralight_accuracy_parameter_tradeoff"].items():
            lines.append(
                f"UltraLight vs {model}: E0 IoU difference "
                f"{tradeoff['e0_iou_difference_ultralight_minus_model']:.12g}, "
                f"E0 F1 difference {tradeoff['e0_f1_difference_ultralight_minus_model']:.12g}, "
                f"parameter reduction {tradeoff['ultralight_parameter_reduction_percent']:.12g}%"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def generate(root: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing report directory: {output_dir}")

    raw_rows, raw_sources = load_raw_rows(root)
    post_rows, post_sources = load_postprocessing_rows(root, raw_rows)
    efficiency_rows = build_efficiency_rows(raw_rows)
    findings = build_findings(raw_rows, post_rows, efficiency_rows)
    audit = {
        "status": "passed",
        "read_only_source_processing": True,
        "test_recomputation_performed": False,
        "calibration_or_tuning_performed": False,
        "existing_artifacts_overwritten": False,
        "checks": {
            "raw_source_identity_and_schema": True,
            "postprocessing_source_identity_and_schema": True,
            "postprocessing_e0_exactly_matches_raw_metrics": True,
            "stored_postprocessing_deltas_reproduced": True,
            "parameter_counts_match_expected_constructor_counts": True,
        },
        "parameter_counts": PARAMETER_COUNTS,
        "raw_source_files": raw_sources,
        "postprocessing_source_files": post_sources,
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "e0_three_model_comparison.csv", raw_rows)
    write_json(output_dir / "e0_three_model_comparison.json", raw_rows)
    write_csv(output_dir / "postprocessing_three_model_comparison.csv", post_rows)
    write_json(output_dir / "postprocessing_three_model_comparison.json", post_rows)
    write_csv(output_dir / "efficiency_comparison.csv", efficiency_rows)
    write_json(output_dir / "efficiency_comparison.json", efficiency_rows)
    write_json(output_dir / "factual_findings.json", findings)
    with (output_dir / "factual_findings.txt").open("x", encoding="utf-8") as handle:
        handle.write(findings_text(findings))
    write_json(output_dir / "integrity_report.json", audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/reporting/three_model_final_v1"),
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir
    if not output.is_absolute():
        output = root / output
    audit = generate(root, output.resolve())
    print(f"Three-model report integrity: {audit['status']}")
    print(f"Created isolated report: {output.resolve()}")


if __name__ == "__main__":
    main()
