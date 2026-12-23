from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader

from dataloaders.sturm_flood_dataset import STURMFloodDataset


def create_sturm_flood_loaders(
    root: str | Path,
    batch_size: int = 4,
    num_workers: int = 0,
    channel_order: str = "native",
):
    root = Path(root)

    train_dataset = STURMFloodDataset(
        root,
        split="train",
        channel_order=channel_order,
    )

    validation_dataset = STURMFloodDataset(
        root,
        split="validation",
        channel_order=channel_order,
    )

    test_dataset = STURMFloodDataset(
        root,
        split="test",
        channel_order=channel_order,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return (
        train_loader,
        validation_loader,
        test_loader,
    )
