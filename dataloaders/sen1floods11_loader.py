from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader

from dataloaders.sen1floods11_dataset import Sen1Floods11Dataset


def create_sen1floods11_loaders(
    root: str | Path,
    batch_size: int = 2,
    num_workers: int = 0,
    input_mode: str = "multimodal",
    augmentation_enabled: bool = False,
    dem_input_enabled: bool = False,
    dem_normalization_path: str | Path | None = None,
):
    """
    Create train, validation, and test DataLoaders
    for the cleaned Sen1Floods11 dataset.
    """

    root = Path(root)
    if dem_input_enabled:
        if input_mode != "multimodal":
            raise ValueError("DEM input is only supported for native Sen1Floods11.")
        from dataloaders.dem_normalization import prepare_statistics
        dem_normalization_path = Path(dem_normalization_path) if dem_normalization_path else root / "dem_normalization.json"
        prepare_statistics(root, dem_normalization_path)
    dem_options = dict(dem_input_enabled=dem_input_enabled, dem_normalization_path=dem_normalization_path)

    train_dataset = Sen1Floods11Dataset(
        root,
        split="train",
        input_mode=input_mode,
        augmentation_enabled=augmentation_enabled,
        **dem_options,
    )

    validation_dataset = Sen1Floods11Dataset(
        root,
        split="validation",
        **dem_options,
        input_mode=input_mode,
    )

    test_dataset = Sen1Floods11Dataset(
        root,
        split="test",
        **dem_options,
        input_mode=input_mode,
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

    return train_loader, validation_loader, test_loader
