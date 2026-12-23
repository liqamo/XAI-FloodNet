"""Evaluation-only entry point for trained flood segmentation models.

This script deliberately has no training path. It loads an explicitly selected
official evaluation split, restores an existing best checkpoint, accumulates the
project's standard metrics, and saves unmodified per-sample model outputs for
later analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from dataloaders.sen1floods11_dataset import Sen1Floods11Dataset
from dataloaders.sturm_flood_dataset import STURMFloodDataset
from evaluation.metrics import confusion_counts, metrics_from_confusion


SUPPORTED_MODELS = ("unet", "swin_unet", "ultralight_vm_unet")
SUPPORTED_DATASETS = ("sen1floods11", "sturmflood")
SUPPORTED_SPLITS = ("validation", "test")
INPUT_CHANNELS = {"sen1floods11": 15, "sturmflood": 2}
INPUT_CONTRACTS = {
    "sen1floods11": (
        "13 normalized S2 channels followed by 2 normalized S1 channels"
    ),
    "sturmflood": "2 unnormalized float32 Sentinel-1 channels from batch['image']",
}
THRESHOLD = 0.5


def build_model(model_name: str, input_channels: int) -> torch.nn.Module:
    """Construct the same architecture used by the shared training protocol."""
    if model_name == "unet":
        from models.baselines.unet import UNet

        return UNet(in_channels=input_channels, out_channels=1)
    if model_name == "swin_unet":
        from models.proposed.swin_unet import SwinUNet

        return SwinUNet(in_channels=input_channels, out_channels=1)
    if model_name == "ultralight_vm_unet":
        from models.proposed.ultralight_vm_unet import UltraLight_VM_UNet

        return UltraLight_VM_UNet(input_channels=input_channels, num_classes=1)
    raise ValueError(f"Unsupported model: {model_name}")


def load_checkpoint(
    checkpoint_path: Path,
    model_name: str,
    dataset_name: str,
    device: torch.device,
    dem_input_enabled: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load and validate a training checkpoint without restoring training state."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(
            str(checkpoint_path), map_location="cpu", weights_only=False, mmap=True
        )
    except TypeError:  # PyTorch versions before the weights_only argument.
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Expected a training checkpoint containing model_state_dict: {checkpoint_path}"
        )

    if dem_input_enabled and dataset_name != "sen1floods11":
        raise ValueError("DEM input is only supported for native Sen1Floods11.")
    saved_dem = checkpoint.get("effective_run_config", {}).get("dem_input", {"enabled": False})
    if saved_dem.get("enabled", False) != dem_input_enabled:
        raise ValueError("Checkpoint DEM input mismatch")
    input_channels = 16 if dem_input_enabled else INPUT_CHANNELS[dataset_name]
    expected = {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "input_channels": input_channels,
    }
    for key, expected_value in expected.items():
        actual_value = checkpoint.get(key)
        if actual_value != expected_value:
            raise ValueError(
                f"Checkpoint {key} mismatch: expected {expected_value!r}, "
                f"found {actual_value!r}"
            )

    model = build_model(model_name, input_channels)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    metadata = {
        key: value
        for key, value in checkpoint.items()
        if key
        not in {"model_state_dict", "optimizer_state_dict", "scheduler_state_dict"}
    }
    del checkpoint
    model.to(device)
    model.eval()
    return model, metadata


def create_evaluation_dataset(
    dataset_name: str, data_root: Path, split: str, dem_input_enabled: bool = False
) -> torch.utils.data.Dataset:
    """Instantiate an existing official split with the project's dataset class."""
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported evaluation split: {split}")
    if dataset_name == "sen1floods11":
        return Sen1Floods11Dataset(data_root, split=split, dem_input_enabled=dem_input_enabled)
    if dataset_name == "sturmflood":
        if dem_input_enabled:
            raise ValueError("DEM input is only supported for native Sen1Floods11.")
        return STURMFloodDataset(data_root, split=split)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def construct_model_input(dataset_name: str, batch: dict[str, Any]) -> torch.Tensor:
    """Preserve each dataset's exact input construction from training."""
    if dataset_name == "sen1floods11":
        if "image" in batch:
            return batch["image"]
        return torch.cat([batch["s2"], batch["s1"]], dim=1)
    if dataset_name == "sturmflood":
        return batch["image"]
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def prediction_references(
    dataset_name: str,
    dataset: torch.utils.data.Dataset,
    sample_id: str,
) -> dict[str, str]:
    """Return source identifiers, including DEM only as a later-use reference."""
    if dataset_name == "sen1floods11":
        sample_dir = dataset.split_root / sample_id
        return {
            "s1": str(sample_dir / "sentinel1.tif"),
            "s2": str(sample_dir / "sentinel2.tif"),
            "dem": str(sample_dir / "dem.tif"),
            "label": str(sample_dir / "label.tif"),
        }
    if dataset_name == "sturmflood":
        sample_dir = dataset.root / dataset.split / sample_id
        return {
            "s1": str(sample_dir / "sentinel1.tif"),
            "dem": str(sample_dir / "dem.tif"),
            "label": str(sample_dir / "label.tif"),
        }
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def resolve_data_root(args: argparse.Namespace, training_config: dict[str, Any]) -> Path:
    """Resolve roots without changing Sen1Floods11's existing default behavior."""
    if args.root:
        return Path(args.root)
    if args.dataset == "sen1floods11":
        return Path(training_config["data"]["root"])
    with Path(args.paths_config).open("r", encoding="utf-8") as file:
        paths_config = yaml.safe_load(file)
    return Path(paths_config["datasets"][args.dataset]["clean"])


def ensure_fresh_output(
    evaluation_dir: Path, split: str
) -> tuple[Path, Path, Path]:
    """Refuse to replace or mix evaluation artifacts from another run."""
    # Preserve the established test layout exactly. Validation is isolated in a
    # named child directory so it can never collide with legacy test artifacts.
    output_dir = evaluation_dir if split == "test" else evaluation_dir / split
    metrics_path = output_dir / f"{split}_metrics.json"
    manifest_path = output_dir / "manifest.jsonl"
    predictions_dir = output_dir / "predictions"
    conflicts = [path for path in (metrics_path, manifest_path) if path.exists()]
    if predictions_dir.exists() and any(predictions_dir.iterdir()):
        conflicts.append(predictions_dir)
    if conflicts:
        rendered = ", ".join(str(path) for path in conflicts)
        raise FileExistsError(
            f"Evaluation output already exists; refusing to overwrite: {rendered}"
        )
    predictions_dir.mkdir(parents=True, exist_ok=True)
    return metrics_path, manifest_path, predictions_dir


def evaluate(args: argparse.Namespace) -> None:
    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    data_root = resolve_data_root(args, config)
    dem_input = getattr(args, "dem_input", None)
    if dem_input is None:
        dem_input = config.get("dem_input", {}).get("enabled", False)
    if not isinstance(dem_input, bool):
        raise ValueError("dem_input.enabled must be a YAML boolean")
    batch_size = args.batch_size or int(config["training"]["batch_size"])
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(config["training"]["num_workers"])
    )
    checkpoint_path = Path(
        args.checkpoint
        or Path("outputs")
        / args.model
        / args.dataset
        / args.run_name
        / "checkpoints"
        / f"{args.model}_best.pt"
    )
    evaluation_dir = (
        Path("outputs") / args.model / args.dataset / args.run_name / "evaluation"
    )
    metrics_path, manifest_path, predictions_dir = ensure_fresh_output(
        evaluation_dir, args.split
    )

    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, checkpoint = load_checkpoint(
        checkpoint_path, args.model, args.dataset, device, dem_input_enabled=dem_input
    )

    # Use the exact dataset class and split name selected by each project loader.
    evaluation_dataset = create_evaluation_dataset(
        args.dataset, data_root, args.split, dem_input_enabled=dem_input
    )
    if dem_input:
        saved_stats = checkpoint["effective_run_config"]["dem_input"].get("normalization")
        if saved_stats != evaluation_dataset.dem_normalization:
            raise ValueError("Checkpoint DEM normalization mismatch")
    evaluation_loader = DataLoader(
        evaluation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    totals = {key: 0 for key in ("tp", "tn", "fp", "fn")}
    sample_count = 0

    with manifest_path.open("x", encoding="utf-8") as manifest, torch.no_grad():
        for batch in evaluation_loader:
            images = construct_model_input(args.dataset, batch).to(device)
            masks = batch["mask"].to(device)
            valid_masks = batch["valid_mask"].to(device)
            logits = model(images)

            expected_shape = masks.shape
            if logits.shape != expected_shape:
                raise RuntimeError(
                    f"Model output shape {tuple(logits.shape)} does not match "
                    f"mask shape {tuple(expected_shape)}"
                )

            counts = confusion_counts(logits, masks, valid_masks, THRESHOLD)
            for key in totals:
                totals[key] += counts[key]

            probabilities = torch.sigmoid(logits)
            predictions = probabilities >= THRESHOLD
            for index, sample_id in enumerate(batch["sample_id"]):
                prediction_path = predictions_dir / f"{sample_id}.npz"
                if prediction_path.exists():
                    raise FileExistsError(
                        f"Duplicate sample ID or existing prediction: {prediction_path}"
                    )
                np.savez_compressed(
                    prediction_path,
                    logits=logits[index].detach().cpu().numpy().astype(np.float32),
                    probabilities=probabilities[index]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32),
                    prediction=predictions[index]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.uint8),
                    ground_truth=masks[index]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.uint8),
                    valid_mask=valid_masks[index]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.uint8),
                )
                record = {
                    "sample_id": sample_id,
                    "prediction_file": str(prediction_path),
                    "references": prediction_references(
                        args.dataset, evaluation_dataset, sample_id
                    ),
                }
                manifest.write(json.dumps(record) + "\n")
                sample_count += 1

    split_metrics = metrics_from_confusion(**totals)
    result = {
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "raw_predictions": True,
        "post_processing": None,
        "dem_used_as_model_input": dem_input,
        "input_channels": 16 if dem_input else INPUT_CHANNELS[args.dataset],
        "input_contract": INPUT_CONTRACTS[args.dataset] + (" followed by 1 training-normalized DEM channel" if dem_input else ""),
        "threshold": THRESHOLD,
        "metric_aggregation": (
            f"global confusion counts over valid {args.split} pixels"
        ),
        "selected_checkpoint": str(checkpoint_path),
        "selected_epoch": checkpoint.get("epoch"),
        "checkpoint_validation_metrics": checkpoint.get("validation_metrics"),
        "sample_count": sample_count,
        args.split: split_metrics,
    }
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"Model: {args.model} | Dataset: {args.dataset} "
        f"| Split: {args.split} | Device: {device}"
    )
    print(f"Samples: {sample_count}")
    print(f"{args.split.capitalize()} metrics: {metrics_path}")
    print(f"Raw predictions: {predictions_dir}")
    print(f"Manifest: {manifest_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained checkpoint on an explicitly selected existing split"
        )
    )
    parser.add_argument("--model", choices=SUPPORTED_MODELS, required=True)
    parser.add_argument(
        "--dataset", choices=SUPPORTED_DATASETS, default="sen1floods11"
    )
    parser.add_argument(
        "--split",
        choices=SUPPORTED_SPLITS,
        required=True,
        help="Official dataset split to evaluate (must be explicit)",
    )
    parser.add_argument("--run_name", default="paper_prelim_v1")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--paths_config", default="configs/paths.yaml")
    parser.add_argument("--root", default=None, help="Override the configured clean dataset root")
    parser.add_argument("--checkpoint", default=None, help="Override the best checkpoint path")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--dem_input", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
