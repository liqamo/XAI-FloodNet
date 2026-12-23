"""Final-run-safe SHAP runner for supported XAI-FloodNet combinations.

This module performs explanation only. It never trains, evaluates a split, applies
post-processing, reads E1--E6 masks, or uses DEM as model input.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import shap
import torch

from dataloaders.sen1floods11_dataset import Sen1Floods11Dataset
from dataloaders.sturm_flood_dataset import STURMFloodDataset
from evaluate import construct_model_input, load_checkpoint
from xai.roi_wrapper import FixedROIMeanLogitWrapper
from xai.run_sen1_unet_smoke import streaming_gradient_shap


SEED = 42
BACKGROUND_SIZE = 16
NSAMPLES = 64
METHOD = "GradientExplainer"
TARGET_NAME = "mean_raw_logit_gt_flood_roi"
TARGET_FORMULA = "mean(raw_flood_logit[h,w] for valid ground-truth flood pixels)"
DATA_ROOTS = {
    "sen1floods11": Path("datasets/clean/Sen1Floods11_Clean"),
    "sturmflood": Path("datasets/clean/STURM-FLOOD-Clean"),
}
INPUT_SHAPES = {
    "sen1floods11": (15, 512, 512),
    "sturmflood": (2, 128, 128),
}
CHANNEL_NAMES = {
    "sen1floods11": [
        "S2_B1", "S2_B2", "S2_B3", "S2_B4", "S2_B5", "S2_B6", "S2_B7",
        "S2_B8", "S2_B8A", "S2_B9", "S2_B10", "S2_B11", "S2_B12",
        "S1_VV", "S1_VH",
    ],
    "sturmflood": ["channel_0", "channel_1"],
}


def stable_hash(dataset: str, split: str, sample_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{dataset}:{split}:{sample_id}".encode()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def expected_checkpoint(root: Path, model: str, dataset: str, run_name: str) -> Path:
    return root / "outputs" / model / dataset / run_name / "checkpoints" / f"{model}_best.pt"


def expected_evaluation(root: Path, model: str, dataset: str, run_name: str) -> Path:
    return root / "outputs" / model / dataset / run_name / "evaluation"


def expected_output(root: Path, model: str, dataset: str, run_name: str) -> Path:
    return (root / "outputs" / "xai" / dataset / model / run_name /
            "gradient_explainer" / TARGET_NAME)


def resolve_contract(args: argparse.Namespace) -> dict[str, Path]:
    root = args.project_root.resolve()
    checkpoint = (args.checkpoint or expected_checkpoint(root, args.model, args.dataset, args.run_name)).resolve()
    canonical_checkpoint = expected_checkpoint(root, args.model, args.dataset, args.run_name).resolve()
    if checkpoint != canonical_checkpoint:
        raise ValueError(
            "Checkpoint must be the requested run's canonical BEST checkpoint: "
            f"expected {canonical_checkpoint}, found {checkpoint}"
        )
    data_root = (args.data_root or (root / DATA_ROOTS[args.dataset])).resolve()
    output = (args.output_root or expected_output(root, args.model, args.dataset, args.run_name)).resolve()
    canonical_output = expected_output(root, args.model, args.dataset, args.run_name).resolve()
    if output != canonical_output:
        raise ValueError(
            "Output root must follow the isolated final-run convention: "
            f"expected {canonical_output}, found {output}"
        )
    evaluation = expected_evaluation(root, args.model, args.dataset, args.run_name).resolve()
    for label, path in (("checkpoint", checkpoint), ("data root", data_root),
                        ("saved E0 evaluation", evaluation)):
        if not path.exists():
            raise FileNotFoundError(f"Required {label} does not exist: {path}")
    return {"root": root, "checkpoint": checkpoint, "data_root": data_root,
            "output": output, "evaluation": evaluation}


def make_dataset(name: str, root: Path, split: str):
    if name == "sen1floods11":
        return Sen1Floods11Dataset(root, split=split)
    return STURMFloodDataset(root, split=split)


def sample_paths(dataset: Any) -> list[Path]:
    return list(dataset.tiles if hasattr(dataset, "tiles") else dataset.samples)


def select_background_indices(name: str, dataset: Any) -> list[int]:
    paths = sample_paths(dataset)
    if name == "sen1floods11":
        grouped: dict[str, list[int]] = defaultdict(list)
        for index, path in enumerate(paths):
            grouped[path.name.split("_", 1)[0]].append(index)
        for indices in grouped.values():
            indices.sort(key=lambda i: (stable_hash(name, "train", paths[i].name), paths[i].name))
        countries = sorted(grouped, key=lambda country: (
            hashlib.sha256(f"{SEED}:{name}:train-country:{country}".encode()).hexdigest(), country
        ))
        selected: list[int] = []
        offset = 0
        while len(selected) < BACKGROUND_SIZE:
            before = len(selected)
            for country in countries:
                if offset < len(grouped[country]):
                    selected.append(grouped[country][offset])
                    if len(selected) == BACKGROUND_SIZE:
                        break
            if len(selected) == before:
                raise RuntimeError("Insufficient TRAIN samples for 16 backgrounds")
            offset += 1
        return selected
    return sorted(range(len(paths)), key=lambda i: (
        stable_hash(name, "train", paths[i].name), paths[i].name
    ))[:BACKGROUND_SIZE]


def model_input(name: str, sample: dict[str, Any]) -> torch.Tensor:
    if name == "sen1floods11":
        batch = {"s2": sample["s2"].unsqueeze(0), "s1": sample["s1"].unsqueeze(0)}
    else:
        batch = {"image": sample["image"].unsqueeze(0)}
    return construct_model_input(name, batch)[0]


def eligible_test_indices(name: str, dataset: Any) -> list[int]:
    paths = sample_paths(dataset)
    ranked = sorted(range(len(paths)), key=lambda i: (
        stable_hash(name, "test", paths[i].name), paths[i].name
    ))
    eligible = []
    for index in ranked:
        sample = dataset[index]
        if bool(((sample["mask"] > 0) & (sample["valid_mask"] > 0)).any().item()):
            eligible.append(index)
    if not eligible:
        raise RuntimeError("No TEST sample contains a valid ground-truth flood ROI")
    return eligible


def canonicalize(values: Any, shape: tuple[int, int, int]) -> np.ndarray:
    if isinstance(values, list):
        if len(values) != 1:
            raise ValueError(f"Expected one SHAP output, found {len(values)}")
        values = values[0]
    array = np.asarray(values)
    candidates = [array]
    if array.ndim and array.shape[0] == 1:
        candidates.append(array[0])
    if array.ndim and array.shape[-1] == 1:
        candidates.append(array[..., 0])
        if array.shape[0] == 1:
            candidates.append(array[0, ..., 0])
    for candidate in candidates:
        if candidate.shape == shape:
            return np.asarray(candidate, dtype=np.float32)
    raise ValueError(f"Cannot canonicalize SHAP shape {array.shape} to {shape}")


def contribution_rows(name: str, values: np.ndarray) -> list[dict[str, Any]]:
    total = float(np.abs(values).sum())
    rows = []
    for index, (channel, item) in enumerate(zip(CHANNEL_NAMES[name], values, strict=True)):
        absolute = float(np.abs(item).sum())
        rows.append({
            "channel_index": index, "channel": channel,
            "signed_shap_sum": float(item.sum()), "mean_absolute_shap": float(np.abs(item).mean()),
            "total_absolute_shap": absolute,
            "fraction_total_absolute_attribution": absolute / total if total else 0.0,
        })
    return rows


def modality_rows(name: str, values: np.ndarray) -> list[dict[str, Any]]:
    if name != "sen1floods11":
        return []
    total = float(np.abs(values).sum())
    groups = (("Sentinel-2 optical", "0-12", values[:13]),
              ("Sentinel-1 SAR", "13-14", values[13:]))
    return [{
        "modality": label, "channel_indices": indices,
        "total_absolute_shap": float(np.abs(group).sum()),
        "fraction_total_absolute_attribution": float(np.abs(group).sum()) / total if total else 0.0,
        "signed_shap_sum": float(group.sum()),
    } for label, indices, group in groups]


def expected_manifests(
    args: argparse.Namespace,
    paths: dict[str, Path],
    checkpoint_metadata: dict[str, Any],
    background_ids: list[str],
    selected_ids: list[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    background_manifest = {
        "dataset": args.dataset, "split": "train", "seed": SEED,
        "selection": "deterministic SHA256 ranking; Sen1 country-balanced round-robin",
        "ordered_sample_ids": background_ids,
    }
    test_manifest = {
        "dataset": args.dataset, "split": "test", "seed": SEED, "mode": args.mode,
        "eligibility": "at least one valid ground-truth flood pixel",
        "ordered_sample_ids": selected_ids,
    }
    protocol = {
        "run_name": args.run_name, "dataset": args.dataset, "model": args.model,
        "checkpoint": str(paths["checkpoint"]),
        "checkpoint_sha256": sha256_file(paths["checkpoint"]),
        "checkpoint_epoch": checkpoint_metadata.get("epoch"), "method": METHOD, "seed": SEED,
        "background_size": BACKGROUND_SIZE, "nsamples": NSAMPLES, "target": TARGET_FORMULA,
        "channels": CHANNEL_NAMES[args.dataset], "input_shape": list(INPUT_SHAPES[args.dataset]),
        "sen1_streaming_required": args.dataset == "sen1floods11",
        "dem_input": False, "postprocessing_used": False, "e1_e6_masks_used": False,
        "python_executable": sys.executable,
    }
    return background_manifest, test_manifest, protocol


def validate_completed_sample(
    directory: Path,
    sample_id: str,
    args: argparse.Namespace,
    paths: dict[str, Path],
) -> tuple[bool, str]:
    """Validate one existing sample without changing it; supports pre-resume artifacts."""
    required = {"shap_values.npz", "target.json", "channel_contributions.csv", "run_metadata.json"}
    if args.dataset == "sen1floods11":
        required.add("modality_contributions.csv")
    missing = sorted(name for name in required if not (directory / name).is_file())
    if missing:
        return False, f"missing files: {missing}"
    try:
        with np.load(directory / "shap_values.npz", allow_pickle=False) as saved:
            values = np.asarray(saved["shap_values"])
            identity = {
                "sample_id": str(saved["sample_id"].item()),
                "dataset": str(saved["dataset"].item()),
                "model": str(saved["model"].item()),
                "background_size": int(saved["background_size"].item()),
                "nsamples": int(saved["nsamples"].item()),
                "dem_included": bool(saved["dem_included"].item()),
            }
        expected_identity = {
            "sample_id": sample_id, "dataset": args.dataset, "model": args.model,
            "background_size": BACKGROUND_SIZE, "nsamples": NSAMPLES, "dem_included": False,
        }
        if identity != expected_identity:
            return False, f"NPZ identity/protocol mismatch: {identity}"
        if values.shape != INPUT_SHAPES[args.dataset] or not np.isfinite(values).all():
            return False, f"invalid SHAP shape or values: {values.shape}"

        target = read_json(directory / "target.json")
        if (target.get("definition") != TARGET_FORMULA or
                target.get("roi_definition") != "(ground_truth > 0) & (valid_mask > 0)" or
                target.get("sigmoid_in_explained_function") is not False or
                target.get("threshold_in_explained_function") is not False or
                int(target.get("roi_pixel_count", 0)) <= 0 or
                not np.isfinite(float(target.get("raw_logit_target_value")))):
            return False, "target metadata mismatch"

        metadata = read_json(directory / "run_metadata.json")
        required_metadata = {
            "sample_id": sample_id, "split": "test", "method": METHOD, "seed": SEED,
            "background_size": BACKGROUND_SIZE, "nsamples": NSAMPLES, "target": TARGET_FORMULA,
            "checkpoint": str(paths["checkpoint"]), "raw_e0_logits_match": True,
            "model_eval_after_shap": True, "parameters_unchanged": True,
            "roi_unchanged": True, "all_shap_values_finite": True,
            "dem_input": False, "postprocessing_used": False, "e1_e6_masks_used": False,
        }
        if any(metadata.get(key) != value for key, value in required_metadata.items()):
            return False, "run metadata mismatch"
        # Older completed artifacts predate these redundant fields; their dataset/model
        # identity is still required above in NPZ and run identity in top-level protocol.
        for key, value in (("dataset", args.dataset), ("model", args.model),
                           ("run_name", args.run_name)):
            if key in metadata and metadata[key] != value:
                return False, f"run metadata {key} mismatch"

        with (directory / "channel_contributions.csv").open("r", newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if [row.get("channel") for row in rows] != CHANNEL_NAMES[args.dataset]:
            return False, "channel contribution order/count mismatch"
        numeric_fields = ("signed_shap_sum", "mean_absolute_shap", "total_absolute_shap",
                          "fraction_total_absolute_attribution")
        if not all(np.isfinite(float(row[field])) for row in rows for field in numeric_fields):
            return False, "non-finite channel contribution"
        if args.dataset == "sen1floods11":
            with (directory / "modality_contributions.csv").open(
                "r", newline="", encoding="utf-8"
            ) as stream:
                modality = list(csv.DictReader(stream))
            if [row.get("modality") for row in modality] != ["Sentinel-2 optical", "Sentinel-1 SAR"]:
                return False, "modality contribution mismatch"
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return False, f"unreadable or invalid artifact: {exc}"
    return True, "valid"


def validate_resume_root(
    destination: Path,
    expected_background: dict[str, Any],
    expected_test: dict[str, Any],
    expected_protocol: dict[str, Any],
) -> None:
    if (destination / "completed_run.json").exists():
        raise FileExistsError(f"Run is already complete; refusing resume: {destination}")
    for filename, expected in (
        ("background_manifest.json", expected_background),
        ("test_sample_manifest.json", expected_test),
        ("protocol.json", expected_protocol),
    ):
        path = destination / filename
        if not path.is_file() or read_json(path) != expected:
            raise RuntimeError(f"Resume metadata does not exactly match: {path}")


def quarantine_incomplete(directory: Path, destination: Path) -> None:
    quarantine = destination / "incomplete_samples"
    quarantine.mkdir(exist_ok=True)
    target = quarantine / directory.name
    if target.exists():
        raise FileExistsError(f"Incomplete-sample quarantine already exists: {target}")
    directory.rename(target)


def explain_one(args: argparse.Namespace, paths: dict[str, Path], model: torch.nn.Module,
                background: torch.Tensor, dataset: Any, index: int, destination: Path) -> dict[str, Any]:
    sample = dataset[index]
    sample_id = str(sample["sample_id"])
    device = next(model.parameters()).device
    input_tensor = model_input(args.dataset, sample).unsqueeze(0).to(device)
    roi = ((sample["mask"] > 0) & (sample["valid_mask"] > 0)).bool().to(device)
    expected_shape = INPUT_SHAPES[args.dataset]
    if tuple(input_tensor.shape[1:]) != expected_shape or input_tensor.dtype != torch.float32:
        raise ValueError(f"Input contract failure for {sample_id}: {tuple(input_tensor.shape)}")
    if not bool(torch.isfinite(input_tensor).all().item()) or not bool(roi.any().item()):
        raise ValueError(f"Non-finite input or empty ROI for {sample_id}")
    parameter_before = tensor_hash(model)
    roi_before = hashlib.sha256(roi.cpu().numpy().tobytes()).hexdigest()
    if args.dataset == "sturmflood":
        deterministic_was_enabled = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(False)
            with torch.no_grad():
                # Final STURM E0 was evaluated sequentially with batch size 4. Recreate
                # that CUDA batch context for provenance only because batch-size-dependent
                # convolution numerics can differ from singleton inference. The final
                # incomplete batch uses only its true remaining samples.
                batch_start = (index // 4) * 4
                batch_stop = min(batch_start + 4, len(dataset))
                evaluation_batch = torch.stack([
                    model_input(args.dataset, dataset[item_index])
                    for item_index in range(batch_start, batch_stop)
                ]).to(device)
                provenance_logits = model(evaluation_batch)[index - batch_start]
        finally:
            torch.use_deterministic_algorithms(deterministic_was_enabled)
    else:
        # Final Sen1 E0 used batch size 1, matching the explained singleton.
        with torch.no_grad():
            provenance_logits = model(input_tensor)[0]
    saved_path = paths["evaluation"] / "predictions" / f"{sample_id}.npz"
    with np.load(saved_path, allow_pickle=False) as saved:
        saved_logits = np.asarray(saved["logits"], dtype=np.float32)
    recomputed = provenance_logits.detach().cpu().numpy().astype(np.float32)
    # Real UltraLight/Mamba CUDA re-execution was audited at 5e-6 absolute
    # tolerance; retain the established stricter check for U-Net/Swin-U-Net.
    raw_logit_atol = 5e-6 if args.model == "ultralight_vm_unet" else 1e-6
    if not np.allclose(recomputed, saved_logits, rtol=1e-5, atol=raw_logit_atol):
        raise RuntimeError(f"Raw E0 logit mismatch for {sample_id}; max abs difference="
                           f"{float(np.max(np.abs(recomputed - saved_logits)))}; "
                           f"rtol=1e-05, atol={raw_logit_atol}")
    wrapper = FixedROIMeanLogitWrapper(model, roi).to(device).eval()
    with torch.no_grad():
        target = float(wrapper(input_tensor).item())
        background_expected = float(np.mean([
            wrapper(item.unsqueeze(0)).item() for item in background
        ], dtype=np.float64))
    explainer = shap.GradientExplainer(wrapper, background, batch_size=1)
    started = time.perf_counter()
    try:
        if args.dataset == "sen1floods11":
            raw_values = streaming_gradient_shap(explainer, input_tensor, NSAMPLES, SEED)
            execution = "streaming_one_interpolation_at_a_time"
        else:
            raw_values = explainer.shap_values(input_tensor, nsamples=NSAMPLES, rseed=SEED)
            execution = "standard_gradient_explainer"
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    finally:
        # GradientExplainer owns a wrapper/model reference and its internal gradient
        # path creates very large temporary CUDA allocations for Sen1. Drop the
        # explainer before collecting Python cycles, then release cached blocks only
        # after collection so no previous-sample CUDA state survives into the next.
        del explainer
        model.zero_grad(set_to_none=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
    runtime = time.perf_counter() - started
    values = canonicalize(raw_values, expected_shape)
    if values.shape[0] != expected_shape[0] or not np.isfinite(values).all():
        raise ValueError(f"Invalid SHAP values for {sample_id}")
    roi_after = hashlib.sha256(wrapper.roi.cpu().numpy().tobytes()).hexdigest()
    if roi_after != roi_before or tensor_hash(model) != parameter_before:
        raise RuntimeError(f"ROI or model parameters changed while explaining {sample_id}")
    if model.training or wrapper.training:
        raise RuntimeError("Model or wrapper left eval mode")
    rows = contribution_rows(args.dataset, values)
    modalities = modality_rows(args.dataset, values)
    destination.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(destination / "shap_values.npz", shap_values=values,
                        sample_id=np.asarray(sample_id), dataset=np.asarray(args.dataset),
                        model=np.asarray(args.model), background_size=np.asarray(BACKGROUND_SIZE),
                        nsamples=np.asarray(NSAMPLES), dem_included=np.asarray(False))
    save_json(destination / "target.json", {
        "definition": TARGET_FORMULA, "roi_definition": "(ground_truth > 0) & (valid_mask > 0)",
        "roi_pixel_count": int(roi.sum().item()), "roi_sha256": roi_before,
        "raw_logit_target_value": target, "sigmoid_in_explained_function": False,
        "threshold_in_explained_function": False,
    })
    with (destination / "channel_contributions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    if modalities:
        with (destination / "modality_contributions.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(modalities[0])); writer.writeheader(); writer.writerows(modalities)
    metadata = {
        "sample_id": sample_id, "dataset": args.dataset, "model": args.model,
        "run_name": args.run_name, "split": "test", "method": METHOD, "seed": SEED,
        "background_size": BACKGROUND_SIZE, "nsamples": NSAMPLES, "target": TARGET_FORMULA,
        "input_shape": list(input_tensor.shape), "checkpoint": str(paths["checkpoint"]),
        "raw_e0_logits_file": str(saved_path), "raw_e0_logits_match": True,
        "gradient_explainer_execution": execution, "runtime_seconds": runtime,
        "model_eval_after_shap": not model.training, "parameters_unchanged": True,
        "roi_unchanged": True, "all_shap_values_finite": True,
        "dem_input": False, "postprocessing_used": False, "e1_e6_masks_used": False,
        "background_expected_value": background_expected,
        "shap_sum": float(values.sum(dtype=np.float64)), "modality_contributions": modalities,
    }
    save_json(destination / "run_metadata.json", metadata)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATA_ROOTS), required=True)
    parser.add_argument(
        "--model", choices=("unet", "swin_unet", "ultralight_vm_unet"), required=True
    )
    parser.add_argument("--run_name", default="paper_final_gpu_v1")
    parser.add_argument("--checkpoint", type=Path, help="Must resolve to the canonical BEST checkpoint")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output_root", type=Path, help="Must follow the isolated XAI output convention")
    parser.add_argument("--mode", choices=("smoke", "full"), required=True,
                        help="smoke explains exactly one deterministic TEST sample; full explains every eligible TEST sample")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true",
                        help="Resume an incomplete run after strict artifact validation")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    paths = resolve_contract(args)
    destination = paths["output"] / ("smoke_test" if args.mode == "smoke" else "final")
    if destination.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite XAI output: {destination}")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    train = make_dataset(args.dataset, paths["data_root"], "train")
    background_indices = select_background_indices(args.dataset, train)
    backgrounds = [train[index] for index in background_indices]
    background_ids = [str(sample["sample_id"]) for sample in backgrounds]
    background = torch.stack([model_input(args.dataset, sample) for sample in backgrounds]).to(device)
    del backgrounds; gc.collect()
    if tuple(background.shape) != (BACKGROUND_SIZE, *INPUT_SHAPES[args.dataset]):
        raise ValueError(f"Background contract failure: {tuple(background.shape)}")
    test = make_dataset(args.dataset, paths["data_root"], "test")
    indices = eligible_test_indices(args.dataset, test)
    if args.mode == "smoke":
        indices = indices[:1]
    model, checkpoint_metadata = load_checkpoint(paths["checkpoint"], args.model, args.dataset, device)
    selected_ids = [sample_paths(test)[index].name for index in indices]
    manifests = expected_manifests(
        args, paths, checkpoint_metadata, background_ids, selected_ids
    )
    completed: set[str] = set()
    if destination.exists():
        validate_resume_root(destination, *manifests)
        allowed = set(selected_ids) | {"incomplete_samples"}
        unexpected = sorted(path.name for path in destination.iterdir()
                            if path.is_dir() and path.name not in allowed)
        if unexpected:
            raise RuntimeError(f"Unexpected directories in resume destination: {unexpected}")
        for sample_id in selected_ids:
            sample_dir = destination / sample_id
            if not sample_dir.exists():
                continue
            valid, reason = validate_completed_sample(sample_dir, sample_id, args, paths)
            if valid:
                completed.add(sample_id)
            else:
                print(f"Quarantining incomplete sample {sample_id}: {reason}")
                quarantine_incomplete(sample_dir, destination)
    else:
        destination.mkdir(parents=True, exist_ok=False)
        for filename, payload in zip(
            ("background_manifest.json", "test_sample_manifest.json", "protocol.json"),
            manifests, strict=True,
        ):
            save_json(destination / filename, payload)
    results = []
    for index, sample_id in zip(indices, selected_ids, strict=True):
        if sample_id in completed:
            continue
        results.append(explain_one(args, paths, model, background, test, index, destination / sample_id))
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
    save_json(destination / "completed_run.json", {
        "complete": True, "mode": args.mode, "processed_sample_count": len(selected_ids),
        "processed_sample_ids": selected_ids,
    })
    print(json.dumps({"output": str(destination), "processed_now": len(results),
                      "resumed_completed": len(completed),
                      "processed_total": len(selected_ids)}, indent=2))


if __name__ == "__main__":
    main()
