"""Isolated raw-E0 cross-dataset evaluator for the S1 band-order study."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataloaders.sen1floods11_dataset import Sen1Floods11Dataset
from dataloaders.sturm_flood_dataset import STURMFloodDataset
from evaluate import build_model
from evaluation.metrics import confusion_counts, metrics_from_confusion

DATASETS = ("sen1floods11", "sturmflood")
MODELS = ("unet", "swin_unet", "ultralight_vm_unet")
HYPOTHESES = ("H1", "H2")
THRESHOLD = 0.5
PROJECT_ROOT = Path(__file__).resolve().parent
STURM_ULTRALIGHT_REUSE_CHECKPOINT = (
    PROJECT_ROOT / "outputs" / "ultralight_vm_unet" / "sturmflood"
    / "ultralight_final_gpu_v1" / "checkpoints" / "ultralight_vm_unet_best.pt"
)
STURM_ULTRALIGHT_SOURCE_RECORD = (
    PROJECT_ROOT / "outputs" / "cross_dataset" / "cross_dataset_s1_v1"
    / "source_validation" / "sturmflood" / "ultralight_vm_unet"
    / "source_validation_metrics.json"
)


def target_order(source: str, target: str, hypothesis: str) -> tuple[str, list[str]]:
    if source == "sen1floods11" and target == "sturmflood":
        return ("native" if hypothesis == "H1" else "swapped",
                ["channel_0", "channel_1"] if hypothesis == "H1" else ["channel_1", "channel_0"])
    if source == "sturmflood" and target == "sen1floods11":
        return ("native", ["VV", "VH"] if hypothesis == "H1" else ["VH", "VV"])
    raise ValueError("Source and target datasets must be different.")


def load_target(root: Path, source: str, target: str, hypothesis: str):
    mode, _ = target_order(source, target, hypothesis)
    if target == "sturmflood":
        return STURMFloodDataset(root, "test", channel_order=mode)
    return Sen1Floods11Dataset(root, "test", input_mode="s1_fixed")


def model_input(batch: dict, source: str, target: str, hypothesis: str) -> torch.Tensor:
    image = batch["image"]
    if source == "sturmflood" and target == "sen1floods11" and hypothesis == "H2":
        image = image[:, [1, 0], ...]
    return image


def _same_number(actual, expected) -> bool:
    return isinstance(actual, (int, float)) and math.isclose(
        float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12
    )


def _validate_sturm_ultralight_reuse(path: Path, checkpoint: dict) -> dict:
    if path.resolve() != STURM_ULTRALIGHT_REUSE_CHECKPOINT.resolve():
        raise ValueError("Only the audited STURM UltraLight checkpoint may use the reuse compatibility path.")
    config = checkpoint.get("effective_run_config", {})
    exact = {
        "model_name": (checkpoint.get("model_name"), "ultralight_vm_unet"),
        "dataset_name": (checkpoint.get("dataset_name"), "sturmflood"),
        "input_channels": (checkpoint.get("input_channels"), 2),
        "selected_epoch": (checkpoint.get("epoch"), 2),
        "seed": (checkpoint.get("seed"), 42),
        "config_model": (config.get("model"), "ultralight_vm_unet"),
        "config_dataset": (config.get("dataset"), "sturmflood"),
        "run_name": (config.get("run_name"), "ultralight_final_gpu_v1"),
        "config_seed": (config.get("seed"), 42),
        "epochs": (config.get("epochs"), 50),
        "batch_size": (config.get("batch_size"), 4),
        "num_workers": (config.get("num_workers"), 0),
        "config_input_channels": (config.get("input_channels"), 2),
        "max_train_batches": (config.get("max_train_batches"), None),
        "max_val_batches": (config.get("max_val_batches"), None),
        "checkpoint_selection_metric": (
            config.get("checkpoint_selection_metric"),
            "highest validation flood-class IoU",
        ),
        "test_evaluation_enabled": (config.get("test_evaluation_enabled"), False),
    }
    mismatches = {key: values for key, values in exact.items() if values[0] != values[1]}
    numeric = {
        "validation_flood_iou": (
            checkpoint.get("validation_metrics", {}).get("iou"), 0.5188458202663042
        ),
        "learning_rate": (config.get("learning_rate"), 1e-4),
        "weight_decay": (config.get("weight_decay"), 1e-5),
        "bce_weight": (config.get("bce_weight"), 0.5),
        "dice_weight": (config.get("dice_weight"), 0.5),
        "gradient_clip_max_norm": (config.get("gradient_clip_max_norm"), 1.0),
    }
    mismatches.update({key: values for key, values in numeric.items() if not _same_number(*values)})
    if mismatches:
        raise ValueError(f"Audited STURM UltraLight checkpoint mismatch (actual, required): {mismatches}")
    return {
        "source_dataset": "sturmflood",
        "model": "ultralight_vm_unet",
        "selected_epoch": 2,
        "source_validation_flood_iou": checkpoint["validation_metrics"]["iou"],
        "checkpoint": str(STURM_ULTRALIGHT_REUSE_CHECKPOINT.relative_to(PROJECT_ROOT)),
        "source_representation": "released two-channel values, direct/native",
        "target_domain_tuning": False,
        "reused_existing_checkpoint": True,
        "reason_for_reuse": (
            "The native STURM source representation is identical to the established "
            "STURM cross-dataset source representation."
        ),
        "protocol_run_name": "cross_dataset_s1_v1",
    }


def _write_source_registration(record: dict) -> None:
    path = STURM_ULTRALIGHT_SOURCE_RECORD
    content = json.dumps(record, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Refusing to overwrite conflicting source registration: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def validate_source_checkpoint(path: Path, checkpoint: dict, model_name: str, source: str) -> dict | None:
    expected = {"model_name": model_name, "dataset_name": source, "input_channels": 2}
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"Checkpoint {key} mismatch: expected {value!r}, found {checkpoint.get(key)!r}")
    config = checkpoint.get("effective_run_config", {})
    approved = (
        config.get("target_domain_tuning") is False
        and config.get("representation") == "fixed_sturm_style_db_rescaling"
    )
    if approved:
        return None
    if model_name == "ultralight_vm_unet" and source == "sturmflood":
        return _validate_sturm_ultralight_reuse(path, checkpoint)
    raise ValueError("Checkpoint does not declare the approved cross-dataset contract.")


def load_source_checkpoint(path: Path, model_name: str, source: str, device: torch.device):
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    reuse_record = validate_source_checkpoint(path, checkpoint, model_name, source)
    if reuse_record is not None:
        _write_source_registration(reuse_record)
    model = build_model(model_name, 2)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint


def run(args: argparse.Namespace) -> None:
    if args.source_dataset == args.target_dataset:
        raise ValueError("Cross-dataset evaluation requires different source and target datasets.")
    if args.run_name != "cross_dataset_s1_v1":
        raise ValueError("This final protocol requires run_name=cross_dataset_s1_v1.")
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint_path = Path(args.checkpoint).resolve()
    model, checkpoint = load_source_checkpoint(checkpoint_path, args.model, args.source_dataset, device)
    dataset = load_target(Path(args.target_root), args.source_dataset, args.target_dataset, args.hypothesis)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    direction = f"{args.source_dataset}_to_{args.target_dataset}"
    output_dir = Path("outputs/cross_dataset") / args.run_name / "cross_evaluation" / direction / args.model / args.hypothesis
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite cross-dataset output: {output_dir}")
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(parents=True)
    totals = {key: 0 for key in ("tp", "tn", "fp", "fn")}
    count = 0
    with torch.no_grad():
        for batch in loader:
            images = model_input(batch, args.source_dataset, args.target_dataset, args.hypothesis).to(device)
            masks = batch["mask"].to(device)
            valid = batch["valid_mask"].to(device)
            logits = model(images)
            batch_counts = confusion_counts(logits, masks, valid, THRESHOLD)
            for key in totals:
                totals[key] += batch_counts[key]
            probabilities = torch.sigmoid(logits)
            predictions = probabilities >= THRESHOLD
            for i, sample_id in enumerate(batch["sample_id"]):
                np.savez_compressed(
                    predictions_dir / f"{sample_id}.npz",
                    logits=logits[i].cpu().numpy().astype(np.float32),
                    probabilities=probabilities[i].cpu().numpy().astype(np.float32),
                    prediction=predictions[i].cpu().numpy().astype(np.uint8),
                    ground_truth=masks[i].cpu().numpy().astype(np.uint8),
                    valid_mask=valid[i].cpu().numpy().astype(np.uint8),
                )
                count += 1
    _, requested_target_order = target_order(args.source_dataset, args.target_dataset, args.hypothesis)
    source_order = ["VV", "VH"] if args.source_dataset == "sen1floods11" else ["channel_0", "channel_1"]
    metadata = {
        "source_dataset": args.source_dataset, "target_dataset": args.target_dataset,
        "model": args.model, "run_name": args.run_name,
        "band_order_hypothesis": args.hypothesis, "hypothesis_is_confirmed": False,
        "source_tensor_order": source_order, "target_tensor_order": requested_target_order,
        "model_input_order": source_order, "input_channels": 2,
        "representation": "fixed_sturm_style_db_rescaling", "transform": "y = (dB + 30) / 40",
        "clipping": False, "checkpoint": str(checkpoint_path),
        "checkpoint_selection_dataset": args.source_dataset,
        "checkpoint_selection_metric": "highest validation flood-class IoU",
        "selected_epoch": checkpoint.get("epoch"), "seed": 42, "threshold": THRESHOLD,
        "target_domain_tuning": False, "split": "test", "raw_predictions": True,
        "post_processing": None, "dem_used_as_model_input": False,
        "sample_count": count, "test": metrics_from_confusion(**totals),
    }
    (output_dir / "test_metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one frozen raw-E0 cross-dataset TEST evaluation.")
    parser.add_argument("--source_dataset", choices=DATASETS, required=True)
    parser.add_argument("--target_dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--hypothesis", choices=HYPOTHESES, required=True)
    parser.add_argument("--run_name", default="cross_dataset_s1_v1")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--target_root", required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
