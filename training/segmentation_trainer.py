from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from evaluation.metrics import confusion_counts, metrics_from_confusion
from losses.segmentation_loss import CombinedLoss


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(rng_state: dict) -> None:
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch_cpu"].cpu())
    cuda_state = rng_state.get("torch_cuda")
    if cuda_state is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Resume checkpoint contains CUDA RNG state, but CUDA is unavailable.")
        if len(cuda_state) != torch.cuda.device_count():
            raise RuntimeError(
                "Resume checkpoint CUDA device count does not match the current machine: "
                f"checkpoint={len(cuda_state)}, current={torch.cuda.device_count()}"
            )
        torch.cuda.set_rng_state_all([state.cpu() for state in cuda_state])


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def atomic_json_save(payload: list | dict, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def validate_resume_checkpoint(
    checkpoint: dict,
    model_name: str,
    dataset_name: str,
    effective_config: dict,
) -> None:
    required_keys = {
        "checkpoint_type",
        "model_name",
        "dataset_name",
        "completed_epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "current_learning_rate",
        "best_validation_iou",
        "best_epoch",
        "training_history",
        "rng_state",
        "effective_run_config",
    }
    missing = sorted(required_keys.difference(checkpoint))
    if missing:
        raise ValueError(f"Resume checkpoint is missing required keys: {missing}")
    if checkpoint["checkpoint_type"] != "last_training_state":
        raise ValueError("--resume requires a last-training-state checkpoint.")
    if checkpoint["model_name"] != model_name:
        raise ValueError(
            f"Resume model mismatch: expected {model_name!r}, "
            f"found {checkpoint['model_name']!r}"
        )
    if checkpoint["dataset_name"] != dataset_name:
        raise ValueError(
            f"Resume dataset mismatch: expected {dataset_name!r}, "
            f"found {checkpoint['dataset_name']!r}"
        )

    # Older frozen-baseline checkpoints predate the augmentation option.
    saved_config = {"augmentation": {"enabled": False}, "dem_input": {"enabled": False}, **checkpoint["effective_run_config"]}
    effective_config = {"dem_input": {"enabled": False}, **effective_config}
    # The requested total epoch count may be extended when resuming. All
    # scientific settings and batch caps must remain identical.
    ignored_keys = {"epochs"}
    mismatches = {
        key: (saved_config.get(key), effective_config.get(key))
        for key in effective_config
        if key not in ignored_keys and saved_config.get(key) != effective_config.get(key)
    }
    if mismatches:
        raise ValueError(f"Resume configuration mismatch: {mismatches}")

    completed_epoch = int(checkpoint["completed_epoch"])
    history = checkpoint["training_history"]
    if len(history) != completed_epoch:
        raise ValueError(
            "Resume history length does not match completed epoch: "
            f"history={len(history)}, completed_epoch={completed_epoch}"
        )

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_loaders(dataset: str, root: str | Path, batch_size: int, num_workers: int, cross_dataset_s1: bool = False, augmentation_enabled: bool = False, dem_input_enabled: bool = False):
    if dem_input_enabled and (dataset != "sen1floods11" or cross_dataset_s1):
        raise ValueError("DEM input is only supported for native Sen1Floods11.")
    if augmentation_enabled and (dataset != "sen1floods11" or cross_dataset_s1):
        raise ValueError("Augmentation is only supported for 15-channel Sen1Floods11 training.")
    if dataset == "sen1floods11":
        from dataloaders.sen1floods11_loader import create_sen1floods11_loaders
        return create_sen1floods11_loaders(
            root, batch_size, num_workers,
            input_mode="s1_fixed" if cross_dataset_s1 else "multimodal",
            augmentation_enabled=augmentation_enabled,
            dem_input_enabled=dem_input_enabled,
        )
    if dataset == "sturmflood":
        from dataloaders.sturm_flood_loader import create_sturm_flood_loaders
        return create_sturm_flood_loaders(root, batch_size, num_workers, channel_order="native")
    raise ValueError(f"Unsupported dataset: {dataset}")


def build_model(model_name: str, in_channels: int) -> torch.nn.Module:
    if model_name == "unet":
        from models.baselines.unet import UNet
        return UNet(in_channels=in_channels, out_channels=1)
    if model_name == "swin_unet":
        from models.proposed.swin_unet import SwinUNet
        return SwinUNet(in_channels=in_channels, out_channels=1)
    if model_name == "ultralight_vm_unet":
        from models.proposed.ultralight_vm_unet import UltraLight_VM_UNet
        return UltraLight_VM_UNet(input_channels=in_channels, num_classes=1)
    raise ValueError(f"Unsupported model: {model_name}")


def run_epoch(
    model,
    loader,
    loss_fn,
    device,
    optimizer=None,
    max_batches=None,
    gradient_clip_max_norm=None,
):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    batches = 0
    totals = {key: 0 for key in ("tp", "tn", "fp", "fn")}


    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        if "image" in batch:
            # STURM-Flood already provides the model input as "image".
            images = batch["image"].to(device)

        elif "s2" in batch and "s1" in batch:
            # Sen1Floods11: 13 Sentinel-2 channels + 2 Sentinel-1 channels.
            images = torch.cat(
                [batch["s2"], batch["s1"]],
                dim=1,
            ).to(device)

        else:
            raise KeyError(
                f"Batch does not contain a supported model input. "
                f"Available keys: {list(batch.keys())}"
            )

        masks = batch["mask"].to(device)
        valid_masks = batch["valid_mask"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_fn(logits, masks, valid_masks)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), gradient_clip_max_norm
                )
                optimizer.step()
        counts = confusion_counts(logits.detach(), masks, valid_masks)
        for key in totals:
            totals[key] += counts[key]
        total_loss += loss.item()
        batches += 1

    if batches == 0:
        raise RuntimeError("No batches were processed.")
    return {"loss": total_loss / batches, **metrics_from_confusion(**totals)}


def parse_args(model_name: str):
    parser = argparse.ArgumentParser(description=f"Train {model_name} with the shared protocol")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--dataset", choices=["sen1floods11", "sturmflood"], required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_val_batches", type=int, default=None)
    parser.add_argument("--run_name", default="main")
    parser.add_argument("--run_test", action="store_true")
    parser.add_argument("--dem_input", action=argparse.BooleanOptionalAction, default=None,
                        help="Append training-normalized DEM for native Sen1Floods11 (default: false).")
    parser.add_argument(
        "--augmentation", action=argparse.BooleanOptionalAction, default=None,
        help="Enable training-only Sen1Floods11 flips and 90-degree rotations (default: config, false).",
    )
    parser.add_argument(
        "--cross_dataset_s1", action="store_true",
        help="Use the approved two-channel cross-dataset S1 contract and isolated output root.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to a last-training-state checkpoint; continue from the next epoch.",
    )
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    training_config = config["training"]
    if args.dem_input is None:
        args.dem_input = config.get("dem_input", {}).get("enabled", False)
    if not isinstance(args.dem_input, bool):
        parser.error("dem_input.enabled must be a YAML boolean")
    if args.dem_input and (args.dataset != "sen1floods11" or args.cross_dataset_s1):
        parser.error("DEM input is only supported for native Sen1Floods11.")
    if args.augmentation is None:
        args.augmentation = config.get("augmentation", {}).get("enabled", False)
    if not isinstance(args.augmentation, bool):
        parser.error("augmentation.enabled must be a YAML boolean")
    if args.augmentation and (args.dataset != "sen1floods11" or args.cross_dataset_s1):
        parser.error("Augmentation is only supported for 15-channel Sen1Floods11 training.")
    args.epochs = args.epochs if args.epochs is not None else int(training_config["epochs"])
    args.batch_size = (
        args.batch_size if args.batch_size is not None else int(training_config["batch_size"])
    )
    args.lr = args.lr if args.lr is not None else float(training_config["learning_rate"])
    args.num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(training_config["num_workers"])
    )
    return args, config


def train(model_name: str) -> None:
    args, config = parse_args(model_name)
    training_config = config["training"]
    scheduler_config = training_config["scheduler"]
    seed = int(config["seed"])
    weight_decay = float(training_config["weight_decay"])
    bce_weight = float(training_config["bce_weight"])
    dice_weight = float(training_config["dice_weight"])
    gradient_clip_max_norm = float(training_config["gradient_clip_max_norm"])
    if args.cross_dataset_s1:
        expected_batch_size = 1 if args.dataset == "sen1floods11" else 4
        required = {
            "run_name": (args.run_name, "cross_dataset_s1_v1"),
            "seed": (seed, 42),
            "epochs": (args.epochs, 50),
            "batch_size": (args.batch_size, expected_batch_size),
            "learning_rate": (args.lr, 1e-4),
            "weight_decay": (weight_decay, 1e-5),
            "bce_weight": (bce_weight, 0.5),
            "dice_weight": (dice_weight, 0.5),
            "gradient_clip_max_norm": (gradient_clip_max_norm, 1.0),
            "num_workers": (args.num_workers, 0),
        }
        mismatches = {key: values for key, values in required.items() if values[0] != values[1]}
        if mismatches:
            raise ValueError(f"Cross-dataset final protocol mismatch (actual, required): {mismatches}")
        if args.run_test:
            raise ValueError("Cross-dataset source training must not run source TEST evaluation.")
        if args.max_train_batches is not None or args.max_val_batches is not None:
            raise ValueError("Cross-dataset final training does not permit batch caps.")
    if scheduler_config["type"] != "ReduceLROnPlateau":
        raise ValueError(f"Unsupported scheduler type: {scheduler_config['type']}")
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_channels = 2 if args.cross_dataset_s1 else (15 if args.dataset == "sen1floods11" else 2)
    if args.dem_input:
        in_channels = 16
    train_loader, val_loader, test_loader = get_loaders(
        args.dataset, args.root, args.batch_size, args.num_workers, args.cross_dataset_s1,
        augmentation_enabled=args.augmentation,
        dem_input_enabled=args.dem_input,
    )
    model = build_model(model_name, in_channels).to(device)
    loss_fn = CombinedLoss(bce_weight=bce_weight, dice_weight=dice_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=str(scheduler_config["mode"]),
        factor=float(scheduler_config["factor"]),
        patience=int(scheduler_config["patience"]),
    )
    if args.cross_dataset_s1:
        output_dir = (
            Path("outputs") / "cross_dataset" / args.run_name / "training"
            / args.dataset / model_name
        )
    else:
        output_dir = Path("outputs") / model_name / args.dataset / args.run_name
    if (args.augmentation or args.dem_input) and args.resume is None and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing output with an ablation run: {output_dir}. "
            "Choose a new --run_name."
        )
    if args.cross_dataset_s1 and args.resume is None and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite cross-dataset training output: {output_dir}")
    checkpoint_dir = output_dir / "checkpoints"
    metrics_dir = output_dir / "metrics"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{model_name}_best.pt"
    last_checkpoint_path = checkpoint_dir / f"{model_name}_last.pt"
    history_path = metrics_dir / "training_history.json"
    capped_run = args.max_train_batches is not None or args.max_val_batches is not None
    effective_config = {
        "model": model_name,
        "dataset": args.dataset,
        "run_name": args.run_name,
        "seed": seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": weight_decay,
        "bce_weight": bce_weight,
        "dice_weight": dice_weight,
        "gradient_clip_max_norm": gradient_clip_max_norm,
        "scheduler": {
            "type": scheduler_config["type"],
            "mode": scheduler_config["mode"],
            "factor": float(scheduler_config["factor"]),
            "patience": int(scheduler_config["patience"]),
        },
        "num_workers": args.num_workers,
        "input_channels": in_channels,
        "checkpoint_selection_metric": "highest validation flood-class IoU",
        "test_evaluation_enabled": bool(args.run_test and not capped_run),
        "max_train_batches": args.max_train_batches,
        "max_val_batches": args.max_val_batches,
    }
    if args.dataset == "sen1floods11" and not args.cross_dataset_s1:
        effective_config["augmentation"] = {"enabled": args.augmentation}
        effective_config["dem_input"] = {"enabled": args.dem_input}
        if args.dem_input:
            effective_config["dem_input"]["normalization"] = train_loader.dataset.dem_normalization
    if args.cross_dataset_s1:
        source_order = (
            ["VV", "VH"] if args.dataset == "sen1floods11"
            else ["channel_0", "channel_1"]
        )
        effective_config.update({
            "source_dataset": args.dataset,
            "target_dataset": None,
            "band_order_hypothesis": None,
            "hypothesis_is_confirmed": False,
            "source_tensor_order": source_order,
            "target_tensor_order": None,
            "model_input_order": source_order,
            "representation": "fixed_sturm_style_db_rescaling",
            "transform": "y = (dB + 30) / 40",
            "clipping": False,
            "checkpoint": str(checkpoint_path),
            "checkpoint_selection_dataset": args.dataset,
            "threshold": 0.5,
            "target_domain_tuning": False,
        })
    run_config_path = metrics_dir / "run_config.json"
    if args.resume is None:
        run_config_path.write_text(
            json.dumps(effective_config, indent=2), encoding="utf-8"
        )
    history = []
    best_val_iou = -1.0
    best_epoch = None
    start_epoch = 1

    if args.resume is not None:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_checkpoint = torch.load(
            resume_path, map_location=device, weights_only=False
        )
        validate_resume_checkpoint(
            resume_checkpoint, model_name, args.dataset, effective_config
        )
        model.load_state_dict(resume_checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        history = list(resume_checkpoint["training_history"])
        best_val_iou = float(resume_checkpoint["best_validation_iou"])
        best_epoch = resume_checkpoint["best_epoch"]
        start_epoch = int(resume_checkpoint["completed_epoch"]) + 1
        restore_rng_state(resume_checkpoint["rng_state"])
        if start_epoch > args.epochs:
            raise ValueError(
                f"Resume checkpoint already completed epoch {start_epoch - 1}; "
                f"requested total epochs is {args.epochs}."
            )
        print(
            f"Resuming from {resume_path} | completed epoch={start_epoch - 1} "
            f"| next epoch={start_epoch} | best epoch={best_epoch} "
            f"| best validation IoU={best_val_iou:.6f}"
        )

    print(f"Model: {model_name} | Dataset: {args.dataset} | Device: {device}")
    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            loss_fn,
            device,
            optimizer,
            args.max_train_batches,
            gradient_clip_max_norm,
        )
        val_metrics = run_epoch(
            model, val_loader, loss_fn, device, max_batches=args.max_val_batches
        )
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step(val_metrics["loss"])
        next_learning_rate = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "learning_rate": learning_rate,
            "next_learning_rate": next_learning_rate,
            "train": train_metrics,
            "validation": val_metrics,
        })
        print(
            f"Epoch {epoch}/{args.epochs} | train loss={train_metrics['loss']:.4f} "
            f"iou={train_metrics['iou']:.4f} | val loss={val_metrics['loss']:.4f} "
            f"iou={val_metrics['iou']:.4f} | lr={learning_rate:.6g}"
        )
        if val_metrics["iou"] > best_val_iou:
            best_val_iou = val_metrics["iou"]
            best_epoch = epoch
            torch.save({
                "model_name": model_name,
                "dataset_name": args.dataset,
                "epoch": epoch,
                "seed": seed,
                "input_channels": in_channels,
                "optimizer": "AdamW",
                "learning_rate": args.lr,
                "weight_decay": weight_decay,
                "effective_run_config": effective_config,
                "validation_metrics": val_metrics,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            }, checkpoint_path)
        atomic_json_save(history, history_path)
        atomic_torch_save({
            "checkpoint_type": "last_training_state",
            "model_name": model_name,
            "dataset_name": args.dataset,
            "completed_epoch": epoch,
            "seed": seed,
            "input_channels": in_channels,
            "optimizer": "AdamW",
            "current_learning_rate": optimizer.param_groups[0]["lr"],
            "best_validation_iou": best_val_iou,
            "best_epoch": best_epoch,
            "effective_run_config": effective_config,
            "training_history": history,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "rng_state": capture_rng_state(),
        }, last_checkpoint_path)

    if capped_run:
        print("Capped sanity run complete; final test evaluation was skipped.")
        print(f"Best checkpoint: {checkpoint_path}")
        print(f"Last training state: {last_checkpoint_path}")
        print(f"History: {history_path}")
        return

    if not args.run_test:
        if args.cross_dataset_s1:
            source_validation_dir = (
                Path("outputs") / "cross_dataset" / args.run_name
                / "source_validation" / args.dataset / model_name
            )
            source_validation_dir.mkdir(parents=True, exist_ok=True)
            best_record = history[int(best_epoch) - 1]
            source_order = (
                ["VV", "VH"] if args.dataset == "sen1floods11"
                else ["channel_0", "channel_1"]
            )
            atomic_json_save({
                "source_dataset": args.dataset,
                "target_dataset": None,
                "model": model_name,
                "run_name": args.run_name,
                "band_order_hypothesis": None,
                "hypothesis_is_confirmed": False,
                "source_tensor_order": source_order,
                "target_tensor_order": None,
                "model_input_order": source_order,
                "input_channels": 2,
                "representation": "fixed_sturm_style_db_rescaling",
                "transform": "y = (dB + 30) / 40",
                "clipping": False,
                "checkpoint": str(checkpoint_path),
                "checkpoint_selection_dataset": args.dataset,
                "checkpoint_selection_metric": "highest validation flood-class IoU",
                "seed": seed,
                "threshold": 0.5,
                "target_domain_tuning": False,
                "selected_epoch": best_epoch,
                "validation": best_record["validation"],
            }, source_validation_dir / "source_validation_metrics.json")
        print("Test evaluation was not requested; use --run_test to enable it.")
        print(f"Best checkpoint: {checkpoint_path}")
        print(f"Last training state: {last_checkpoint_path}")
        print(f"History: {history_path}")
        return

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = run_epoch(model, test_loader, loss_fn, device)
    test_path = metrics_dir / "test_metrics.json"
    test_path.write_text(json.dumps({
        "selected_checkpoint": str(checkpoint_path),
        "selected_epoch": checkpoint["epoch"],
        "selection_metric": "validation flood-class IoU",
        "test": test_metrics,
    }, indent=2), encoding="utf-8")
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Last training state: {last_checkpoint_path}")
    print(f"History: {history_path}")
    print(f"Test metrics: {test_path}")
