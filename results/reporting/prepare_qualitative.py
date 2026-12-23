"""Deterministically select cases and optionally render comparison figures.

Selection consumes existing raw and E6 masks; rendering may also show one existing
E1--E4 mask selected by a deterministic category-specific display rule.
No inference, post-processing, calibration, or parameter selection is performed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .reporting_common import MODELS, RUN_NAME, postprocessing_dir, resolve, validate_all

INDIVIDUAL_EXPERIMENTS = ("E1", "E2", "E3", "E4")


def mask2d(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value).squeeze()
    if result.ndim != 2:
        raise ValueError(f"Expected a 2-D mask, got {value.shape}")
    return result


def load_raw(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        required = {"prediction", "ground_truth", "valid_mask"}
        if not required.issubset(saved.files):
            raise RuntimeError(f"Missing raw arrays in {path}: {sorted(required - set(saved.files))}")
        return tuple(mask2d(saved[key]) > 0 for key in ("prediction", "ground_truth", "valid_mask"))


def load_processed(path: Path, expected_id: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as saved:
        if "prediction" not in saved.files:
            raise RuntimeError(f"Missing processed prediction in {path}")
        if "sample_id" in saved.files and str(saved["sample_id"].item()) != expected_id:
            raise RuntimeError(f"Processed prediction sample ID mismatch in {path}")
        return mask2d(saved["prediction"]) > 0


def counts(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> dict[str, int | float]:
    pred, truth = pred & valid, truth & valid
    tp = int((pred & truth).sum()); fp = int((pred & ~truth & valid).sum())
    fn = int((~pred & truth & valid).sum())
    denom = tp + fp + fn
    return {
        "tp": tp, "fp": fp, "fn": fn, "iou": tp / denom if denom else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
    }


def processed_path(root: Path, dataset: str, run_name: str, model: str,
                   experiment: str, sample_id: str) -> Path:
    return (postprocessing_dir(root, dataset, run_name) / "test_application" /
            "processed_predictions" / model / experiment / f"{sample_id}.npz")


def score_samples(root: Path, validated: dict[str, dict[str, Any]], run_name: str) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for dataset, report in validated.items():
        for sample_id in report["sample_ids"]:
            item: dict[str, Any] = {"dataset": dataset, "sample_id": sample_id, "models": {}}
            totals = {
                "baseline_iou": 0.0, "fp_removed": 0, "tp_removed": 0,
                "changed": 0, "truth_pixels": 0,
            }
            for model in MODELS:
                record = report["manifests"][model][sample_id]
                raw, truth, valid = load_raw(resolve(root, record["prediction_file"]))
                final_path = processed_path(root, dataset, run_name, model, "E6", sample_id)
                final = load_processed(final_path, sample_id) & valid
                raw_stats, final_stats = counts(raw, truth, valid), counts(final, truth, valid)
                changed = int(((raw ^ final) & valid).sum())
                fp_removed = int(raw_stats["fp"] - final_stats["fp"])
                tp_removed = int(raw_stats["tp"] - final_stats["tp"])
                individuals = {}
                for experiment in INDIVIDUAL_EXPERIMENTS:
                    prediction = load_processed(
                        processed_path(root, dataset, run_name, model, experiment, sample_id), sample_id
                    ) & valid
                    stats = counts(prediction, truth, valid)
                    individuals[experiment] = {
                        **stats,
                        "fp_removed": int(raw_stats["fp"] - stats["fp"]),
                        "tp_removed": int(raw_stats["tp"] - stats["tp"]),
                        "changed_valid_pixels": int(((raw ^ prediction) & valid).sum()),
                    }
                item["models"][model] = {
                    "raw": raw_stats, "E6": final_stats, "fp_removed": fp_removed,
                    "tp_removed": tp_removed, "changed_valid_pixels": changed,
                    "individual_experiments": individuals,
                }
                totals["baseline_iou"] += float(raw_stats["iou"])
                totals["fp_removed"] += fp_removed
                totals["tp_removed"] += tp_removed
                totals["changed"] += changed
                totals["truth_pixels"] += int((truth & valid).sum())
            item.update({
                "mean_raw_iou": totals["baseline_iou"] / len(MODELS),
                "total_fp_removed": totals["fp_removed"],
                "total_tp_removed": totals["tp_removed"],
                "total_changed_valid_pixels": totals["changed"],
                "total_ground_truth_flood_pixels": totals["truth_pixels"],
            })
            scored.append(item)
    return scored


def select_candidates(scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pick one unique case per dataset/category using explicit stable rankings."""
    definitions = (
        ("strong_baseline", "highest mean raw IoU across both models among samples containing ground-truth flood",
         lambda x: (-x["mean_raw_iou"], x["sample_id"])),
        ("false_positive_reduction", "largest total E6 false-positive reduction across both models",
         lambda x: (-x["total_fp_removed"], x["total_tp_removed"], x["sample_id"])),
        ("little_effect", "fewest valid pixels changed by E6 among samples containing ground-truth flood",
         lambda x: (x["total_changed_valid_pixels"], x["sample_id"])),
        ("failure_tradeoff", "largest total true-positive removal by E6 across both models",
         lambda x: (-x["total_tp_removed"], x["sample_id"])),
    )
    selected: list[dict[str, Any]] = []
    for dataset in sorted({item["dataset"] for item in scored}):
        pool = [item for item in scored if item["dataset"] == dataset]
        used: set[str] = set()
        for category, rationale, ordering in definitions:
            available = [item for item in pool if item["sample_id"] not in used]
            if category in {"strong_baseline", "little_effect"}:
                available = [item for item in available if item["total_ground_truth_flood_pixels"] > 0]
            if not available:
                raise RuntimeError(f"No eligible samples for {dataset}/{category}")
            winner = sorted(available, key=ordering)[0]
            used.add(winner["sample_id"])
            selected.append({"category": category, "selection_rule": rationale, **winner})
    return selected


def write_selection(output_dir: Path, selected: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "selection_version": 1,
        "prediction_comparison": "E0 raw versus frozen E6 final combined",
        "deterministic_tie_breaker": "lexicographically smallest sample_id",
        "unique_within_dataset": True,
        "candidates": selected,
    }
    (output_dir / "qualitative_candidates.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    fields = ("dataset", "category", "sample_id", "selection_rule", "mean_raw_iou",
              "total_fp_removed", "total_tp_removed", "total_changed_valid_pixels",
              "total_ground_truth_flood_pixels")
    with (output_dir / "qualitative_candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        writer.writerows({key: item[key] for key in fields} for item in selected)


def relevant_experiment(category: str, evidence: dict[str, Any]) -> str:
    rows = evidence["individual_experiments"]
    if category == "strong_baseline":
        key = lambda experiment: (-rows[experiment]["iou"], INDIVIDUAL_EXPERIMENTS.index(experiment))
    elif category == "false_positive_reduction":
        key = lambda experiment: (-rows[experiment]["fp_removed"], rows[experiment]["tp_removed"], INDIVIDUAL_EXPERIMENTS.index(experiment))
    elif category == "little_effect":
        key = lambda experiment: (rows[experiment]["changed_valid_pixels"], INDIVIDUAL_EXPERIMENTS.index(experiment))
    else:
        key = lambda experiment: (-rows[experiment]["tp_removed"], INDIVIDUAL_EXPERIMENTS.index(experiment))
    return sorted(INDIVIDUAL_EXPERIMENTS, key=key)[0]


def write_model_report(output_dir: Path, selected: list[dict[str, Any]]) -> None:
    fields = ("dataset", "model", "category", "sample_id", "e0_iou", "relevant_experiment",
              "refined_iou", "e0_fp", "refined_fp", "e0_recall", "refined_recall", "reason_selected")
    rows = []
    for item in selected:
        for model in MODELS:
            evidence = item["models"][model]
            experiment = relevant_experiment(item["category"], evidence)
            refined = evidence["individual_experiments"][experiment]
            rows.append({
                "dataset": item["dataset"], "model": model, "category": item["category"],
                "sample_id": item["sample_id"], "e0_iou": evidence["raw"]["iou"],
                "relevant_experiment": experiment, "refined_iou": refined["iou"],
                "e0_fp": evidence["raw"]["fp"], "refined_fp": refined["fp"],
                "e0_recall": evidence["raw"]["recall"], "refined_recall": refined["recall"],
                "reason_selected": item["selection_rule"],
            })
    (output_dir / "selection_report.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    with (output_dir / "selection_report.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def robust_scale(array: np.ndarray, valid: np.ndarray) -> np.ndarray:
    data = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(data) & valid
    if not finite.any(): return np.zeros_like(data)
    low, high = np.percentile(data[finite], (2, 98))
    if high <= low: return np.zeros_like(data)
    return np.clip((data - low) / (high - low), 0, 1)


def render_candidate(root: Path, candidate: dict[str, Any], output_dir: Path, terrain: str,
    run_name: str, validated: dict[str, dict[str, Any]]) -> Path:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import rasterio
    except ImportError as exc:
        raise RuntimeError("Rendering requires matplotlib and rasterio; selection does not") from exc
    dataset, sample_id = candidate["dataset"], candidate["sample_id"]
    records = validated[dataset]["manifests"]
    first = records[MODELS[0]][sample_id]
    raw_u, truth, valid = load_raw(resolve(root, first["prediction_file"]))
    raw_s, truth_s, valid_s = load_raw(resolve(root, records[MODELS[1]][sample_id]["prediction_file"]))
    if not np.array_equal(truth, truth_s) or not np.array_equal(valid, valid_s):
        raise RuntimeError(f"Ground truth/valid masks differ between models for {dataset}/{sample_id}")
    finals = [load_processed(processed_path(root, dataset, run_name, model, "E6", sample_id), sample_id) & valid for model in MODELS]
    relevant = [relevant_experiment(candidate["category"], candidate["models"][model]) for model in MODELS]
    individual = [load_processed(processed_path(root, dataset, run_name, model, experiment, sample_id), sample_id) & valid
                  for model, experiment in zip(MODELS, relevant)]
    refs = first["references"]
    input_key = "s2" if "s2" in refs else "s1"
    with rasterio.open(resolve(root, refs[input_key])) as src:
        bands = src.read()
    if input_key == "s2" and bands.shape[0] >= 4:
        image = np.dstack([robust_scale(bands[i - 1], valid) for i in (4, 3, 2)])
        input_title = "Sentinel-2 RGB"
    else:
        image = robust_scale(bands[0], valid); input_title = "Sentinel-1 band 1"
    panels: list[tuple[str, np.ndarray, str]] = [
        (input_title, image, "gray"), ("Ground truth", truth & valid, "Blues"),
        ("U-Net E0 raw", raw_u & valid, "Blues"), (f"U-Net {relevant[0]}", individual[0], "Blues"),
        ("U-Net E6", finals[0], "Blues"), ("Swin-U-Net E0 raw", raw_s & valid, "Blues"),
        (f"Swin-U-Net {relevant[1]}", individual[1], "Blues"), ("Swin-U-Net E6", finals[1], "Blues"),
    ]
    if terrain != "none" and "dem" in refs:
        with rasterio.open(resolve(root, refs["dem"])) as src:
            dem = src.read(1)
            transform, crs, nodata = src.transform, src.crs, src.nodata
        if terrain == "slope":
            from postprocessing.operations import calculate_slope_degrees
            valid_dem = np.isfinite(dem)
            if nodata is not None and np.isfinite(nodata): valid_dem &= dem != nodata
            dem, _valid_dem, _metadata = calculate_slope_degrees(
                dem.astype(float), transform, crs, valid_dem
            )
        panels.append((terrain.upper(), np.ma.masked_where(~valid, dem), "terrain"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6), constrained_layout=True)
    for axis, (title, data, cmap) in zip(axes, panels):
        axis.imshow(data, cmap=None if data.ndim == 3 else cmap, interpolation="nearest")
        axis.set_title(title); axis.axis("off")
    fig.suptitle(f"{dataset} | {sample_id} | {candidate['category']}", fontsize=12)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{dataset}__{candidate['category']}__{sample_id}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--render", action="store_true", help="Render candidates after selection (off by default)")
    parser.add_argument("--terrain", choices=("none", "dem", "slope"), default="slope")
    parser.add_argument("--run-name", default=RUN_NAME)
    args = parser.parse_args(); root = args.project_root.resolve()
    output = args.output_dir.resolve() if args.output_dir else root / "results" / "reporting"
    validated = validate_all(root, args.run_name)
    selected = select_candidates(score_samples(root, validated, args.run_name)); write_selection(output, selected)
    write_model_report(output, selected)
    print(f"Integrity checks passed; wrote {len(selected)} deterministic candidates to {output}")
    for item in selected:
        print(f"  {item['dataset']} {item['category']}: {item['sample_id']} ({item['selection_rule']})")
    if args.render:
        figure_dir = output / "qualitative_figures"
        for item in selected: print(f"  rendered {render_candidate(root, item, figure_dir, args.terrain, args.run_name, validated)}")
    else:
        print("No figures rendered (use --render only after candidate verification).")


if __name__ == "__main__":
    main()
