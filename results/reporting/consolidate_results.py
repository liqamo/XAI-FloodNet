"""Create the final E0--E6 table from existing JSON artifacts only."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from reporting_common import COUNT_KEYS, EXPERIMENTS, MODELS, validate_all

FIELDS = (
    "Dataset", "Model", "Experiment", "IoU", "mIoU", "Precision", "Recall", "F1",
    "TP", "TN", "FP", "FN", "Delta IoU relative to E0", "Delta F1 relative to E0",
    "FP reduction %", "Recall change",
)


def consolidate(root: Path, output_dir: Path) -> tuple[list[dict], dict]:
    validated = validate_all(root)
    table: list[dict] = []
    for dataset, report in validated.items():
        by_key = {(row["model"], row["experiment"]): row for row in report["rows"]}
        for model in MODELS:
            baseline = by_key[(model, EXPERIMENTS[0])]
            for experiment in EXPERIMENTS:
                source = by_key[(model, experiment)]
                fp_reduction = (
                    0.0 if baseline["fp"] == 0
                    else 100.0 * (baseline["fp"] - source["fp"]) / baseline["fp"]
                )
                table.append({
                    "Dataset": dataset,
                    "Model": model,
                    "Experiment": experiment.split("_")[0],
                    "IoU": source["iou"], "mIoU": source["miou"],
                    "Precision": source["precision"], "Recall": source["recall"],
                    "F1": source["f1"],
                    "TP": source["tp"], "TN": source["tn"],
                    "FP": source["fp"], "FN": source["fn"],
                    "Delta IoU relative to E0": source["iou"] - baseline["iou"],
                    "Delta F1 relative to E0": source["f1"] - baseline["f1"],
                    "FP reduction %": fp_reduction,
                    "Recall change": source["recall"] - baseline["recall"],
                })
    audit = {
        "status": "passed",
        "table_rows": len(table),
        "table_columns": len(FIELDS),
        "datasets": {
            dataset: {
                "sample_count": report["sample_count"],
                "models": list(MODELS),
                "experiments": [item.split("_")[0] for item in EXPERIMENTS],
                "checks": report["checks"],
                "selected_parameters_path": report["selected_parameters_path"],
            }
            for dataset, report in validated.items()
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "consolidated_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(table)
    (output_dir / "consolidated_results.json").write_text(
        json.dumps(table, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output_dir / "integrity_report.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8"
    )
    return table, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir.resolve() if args.output_dir else root / "results" / "reporting"
    table, audit = consolidate(root, output)
    print(f"Integrity checks passed; wrote {len(table)} rows x {len(FIELDS)} columns to {output}")
    for dataset, details in audit["datasets"].items():
        print(f"  {dataset}: {details['sample_count']} shared TEST samples")


if __name__ == "__main__":
    main()
