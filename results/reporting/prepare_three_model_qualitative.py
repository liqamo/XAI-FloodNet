"""Render fixed three-model qualitative cases from completed predictions only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


MODELS = ("unet", "swin_unet", "ultralight_vm_unet")
MODEL_LABELS = {
    "unet": "U-Net",
    "swin_unet": "Swin-U-Net",
    "ultralight_vm_unet": "UltraLight VM-UNet",
}
RUN_NAMES = {
    "unet": "paper_final_gpu_v1",
    "swin_unet": "paper_final_gpu_v1",
    "ultralight_vm_unet": "ultralight_final_gpu_v1",
}
FIXED_CASES = (
    ("sen1floods11", "strong_baseline", "Sri-Lanka_534068"),
    ("sen1floods11", "false_positive_reduction", "India_1018327"),
    ("sen1floods11", "little_effect", "Paraguay_34417"),
    ("sen1floods11", "failure_tradeoff", "Pakistan_849790"),
    ("sturmflood", "strong_baseline", "EMSR501_AOI01_01_06_2_2"),
    ("sturmflood", "false_positive_reduction", "EMSR333_06CIANCIANA_3_4_1_1"),
    ("sturmflood", "little_effect", "EMSR332_01VERONA_04_01_2_2"),
    ("sturmflood", "failure_tradeoff", "EMSR501_AOI01_06_03_1_2"),
)
PANEL_LAYOUT = (
    "input", "ground_truth",
    "unet_e0", "unet_e6",
    "swin_unet_e0", "swin_unet_e6",
    "ultralight_vm_unet_e0", "ultralight_vm_unet_e6",
    "dem_slope",
)


class QualitativeIntegrityError(RuntimeError):
    """Raised before rendering when completed artifacts are missing or inconsistent."""


def resolve(root: Path, value: str | Path) -> Path:
    # Completed manifests contain both Windows and POSIX separators.
    normalized = str(value).replace("\\", "/")
    path = Path(normalized)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def manifest_path(root: Path, dataset: str, model: str) -> Path:
    return (
        root / "outputs" / model / dataset / RUN_NAMES[model]
        / "evaluation" / "manifest.jsonl"
    )


def processed_path(root: Path, dataset: str, model: str, sample_id: str) -> Path:
    return (
        root / "outputs" / "postprocessing" / dataset / RUN_NAMES[model]
        / "test_application" / "processed_predictions" / model / "E6"
        / f"{sample_id}.npz"
    )


def read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line)
            sample_id = record.get("sample_id")
            if not sample_id or sample_id in records:
                raise QualitativeIntegrityError(
                    f"Missing or duplicate sample ID in {path} at line {line_number}"
                )
            records[sample_id] = record
    if not records:
        raise QualitativeIntegrityError(f"Empty TEST manifest: {path}")
    return records


def mask2d(value: np.ndarray, context: str) -> np.ndarray:
    result = np.asarray(value).squeeze()
    if result.ndim != 2:
        raise QualitativeIntegrityError(f"Expected a 2-D mask for {context}: {value.shape}")
    return result > 0


def load_raw(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        required = {"prediction", "ground_truth", "valid_mask"}
        missing = required - set(saved.files)
        if missing:
            raise QualitativeIntegrityError(f"Missing raw arrays in {path}: {sorted(missing)}")
        return tuple(
            mask2d(saved[key], f"{path}:{key}")
            for key in ("prediction", "ground_truth", "valid_mask")
        )


def load_e6(path: Path, sample_id: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as saved:
        if "prediction" not in saved.files:
            raise QualitativeIntegrityError(f"Missing E6 prediction in {path}")
        if "sample_id" in saved.files and str(saved["sample_id"].item()) != sample_id:
            raise QualitativeIntegrityError(f"E6 sample ID mismatch in {path}")
        if "experiment" in saved.files and str(saved["experiment"].item()) != "E6_final_combined":
            raise QualitativeIntegrityError(f"Expected frozen E6 artifact: {path}")
        return mask2d(saved["prediction"], str(path))


def robust_scale(array: np.ndarray, valid: np.ndarray) -> np.ndarray:
    data = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(data) & valid
    if not finite.any():
        return np.zeros_like(data)
    low, high = np.percentile(data[finite], (2, 98))
    if high <= low:
        return np.zeros_like(data)
    return np.clip((data - low) / (high - low), 0, 1)


def prepare_cases(root: Path) -> list[dict[str, Any]]:
    datasets = {dataset for dataset, _category, _sample_id in FIXED_CASES}
    manifests = {
        (dataset, model): read_manifest(manifest_path(root, dataset, model))
        for dataset in datasets for model in MODELS
    }
    prepared: list[dict[str, Any]] = []
    for order, (dataset, category, sample_id) in enumerate(FIXED_CASES, 1):
        model_data: dict[str, Any] = {}
        reference_truth: np.ndarray | None = None
        reference_valid: np.ndarray | None = None
        for model in MODELS:
            try:
                record = manifests[(dataset, model)][sample_id]
            except KeyError as exc:
                raise QualitativeIntegrityError(
                    f"Fixed sample missing from {dataset}/{model}: {sample_id}"
                ) from exc
            raw_path = resolve(root, record["prediction_file"])
            e6_path = processed_path(root, dataset, model, sample_id).resolve()
            raw, truth, valid = load_raw(raw_path)
            e6 = load_e6(e6_path, sample_id)
            if e6.shape != raw.shape:
                raise QualitativeIntegrityError(f"E0/E6 shape mismatch for {dataset}/{model}/{sample_id}")
            if reference_truth is None:
                reference_truth, reference_valid = truth, valid
            elif not np.array_equal(reference_truth, truth) or not np.array_equal(reference_valid, valid):
                raise QualitativeIntegrityError(
                    f"Ground truth/valid mask differs across models for {dataset}/{sample_id}"
                )
            model_data[model] = {
                "raw": raw & valid,
                "e6": e6 & valid,
                "raw_source": str(raw_path),
                "e6_source": str(e6_path),
                "record": record,
            }
        first_record = model_data["unet"]["record"]
        refs = first_record["references"]
        input_key = "s2" if "s2" in refs else "s1"
        input_path = resolve(root, refs[input_key])
        dem_path = resolve(root, refs["dem"])
        if not input_path.is_file() or not dem_path.is_file():
            raise QualitativeIntegrityError(
                f"Missing input/DEM source for {dataset}/{sample_id}"
            )
        prepared.append({
            "order": order,
            "dataset": dataset,
            "category": category,
            "sample_id": sample_id,
            "truth": reference_truth,
            "valid": reference_valid,
            "models": model_data,
            "input_key": input_key,
            "input_source": str(input_path),
            "dem_source": str(dem_path),
        })
    return prepared


def render_case(case: dict[str, Any], output_dir: Path) -> tuple[Path, dict[str, Any]]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import rasterio
    except ImportError as exc:
        raise RuntimeError(
            "Rendering requires the Windows xai-floodnet environment with matplotlib and rasterio"
        ) from exc
    from postprocessing.operations import calculate_slope_degrees

    valid = case["valid"]
    with rasterio.open(case["input_source"]) as source:
        bands = source.read()
    if case["input_key"] == "s2" and bands.shape[0] >= 4:
        image = np.dstack([robust_scale(bands[index - 1], valid) for index in (4, 3, 2)])
        input_title = "Sentinel-2 RGB"
    else:
        image = robust_scale(bands[0], valid)
        input_title = "Sentinel-1 band 1"

    with rasterio.open(case["dem_source"]) as source:
        dem = source.read(1, masked=False).astype(float)
        valid_dem = np.isfinite(dem)
        if source.nodata is not None and np.isfinite(source.nodata):
            valid_dem &= dem != source.nodata
        slope, _valid_dem, _metadata = calculate_slope_degrees(
            dem, source.transform, source.crs, valid_dem
        )

    panels: list[tuple[str, np.ndarray, str]] = [
        (input_title, image, "gray"),
        ("Ground truth", case["truth"] & valid, "Blues"),
    ]
    for model in MODELS:
        panels.extend((
            (f"{MODEL_LABELS[model]} E0 raw", case["models"][model]["raw"], "Blues"),
            (f"{MODEL_LABELS[model]} E6", case["models"][model]["e6"], "Blues"),
        ))
    panels.append(("SLOPE", np.ma.masked_where(~(valid_dem & valid), slope), "terrain"))

    fig, axes = plt.subplots(
        1, len(panels), figsize=(3.2 * len(panels), 3.6), constrained_layout=True
    )
    for axis, (title, data, cmap) in zip(axes, panels):
        axis.imshow(data, cmap=None if data.ndim == 3 else cmap, interpolation="nearest")
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(
        f"{case['dataset']} | {case['sample_id']} | {case['category']}", fontsize=12
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / (
        f"{case['order']:02d}__{case['dataset']}__{case['category']}__{case['sample_id']}.png"
    )
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite qualitative figure: {path}")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    provenance = {
        "order": case["order"],
        "dataset": case["dataset"],
        "category": case["category"],
        "sample_id": case["sample_id"],
        "figure": str(path.resolve()),
        "panel_layout": list(PANEL_LAYOUT),
        "input_source": case["input_source"],
        "ground_truth_source": case["models"]["unet"]["raw_source"],
        "dem_source": case["dem_source"],
        "models": {
            model: {
                "run_name": RUN_NAMES[model],
                "e0_source": case["models"][model]["raw_source"],
                "e6_source": case["models"][model]["e6_source"],
            }
            for model in MODELS
        },
    }
    return path, provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/reporting/three_model_final_v1/qualitative"),
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the eight fixed cases and all panel sources without rendering",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Render only the first fixed case into a smoke_test child directory",
    )
    args = parser.parse_args()
    if args.validate_only and args.smoke_test:
        parser.error("--validate-only and --smoke-test are mutually exclusive")
    root = args.project_root.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    cases = prepare_cases(root)
    print(f"Validated {len(cases)} prespecified qualitative cases and all E0/E6 sources")
    if args.validate_only:
        return

    render_output = output / "smoke_test" if args.smoke_test else output
    selected = cases[:1] if args.smoke_test else cases
    manifest_path = render_output / "qualitative_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite qualitative manifest: {manifest_path}")
    provenances = []
    for case in selected:
        path, provenance = render_case(case, render_output)
        provenances.append(provenance)
        print(f"Rendered {path}")
    payload = {
        "selection_policy": "prespecified fixed transfer from existing U-Net/Swin TEST qualitative selection",
        "test_sample_reselection_performed": False,
        "inference_performed": False,
        "postprocessing_performed": False,
        "displayed_prediction_experiments": ["E0_raw_baseline", "E6_final_combined"],
        "panel_layout": list(PANEL_LAYOUT),
        "dpi": 300,
        "figures": provenances,
    }
    render_output.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
