from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


class STURMFloodDataset(Dataset):
    """
    Dataset loader for the cleaned STURM-Flood dataset.

    Input:
        Sentinel-1 with 2 channels.

    Target:
        Binary flood mask.

    DEM:
        Kept separately for later DEM validation.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        channel_order: str = "native",
    ):
        self.root = Path(root)
        self.split = split
        if channel_order not in {"native", "swapped"}:
            raise ValueError(f"Unsupported STURM channel order: {channel_order}")
        self.channel_order = channel_order

        split_dir = self.root / split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"STURM-Flood split not found: {split_dir}"
            )

        self.samples = sorted(
            [
                path
                for path in split_dir.iterdir()
                if path.is_dir()
            ]
        )

        if not self.samples:
            raise RuntimeError(
                f"No STURM-Flood samples found in {split_dir}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _read_raster(path: Path) -> np.ndarray:
        with rasterio.open(path) as src:
            return src.read()

    def __getitem__(self, index: int):
        sample_dir = self.samples[index]

        sentinel1_path = sample_dir / "sentinel1.tif"
        label_path = sample_dir / "label.tif"
        dem_path = sample_dir / "dem.tif"

        if not sentinel1_path.exists():
            raise FileNotFoundError(
                f"Sentinel-1 file not found: {sentinel1_path}"
            )

        if not label_path.exists():
            raise FileNotFoundError(
                f"Label file not found: {label_path}"
            )

        if not dem_path.exists():
            raise FileNotFoundError(
                f"DEM file not found: {dem_path}"
            )

        sentinel1 = self._read_raster(sentinel1_path)
        label = self._read_raster(label_path)
        dem = self._read_raster(dem_path)

        if sentinel1.shape[0] != 2:
            raise ValueError(
                f"Expected 2 Sentinel-1 channels, "
                f"got {sentinel1.shape}"
            )

        if label.shape[0] != 1:
            raise ValueError(
                f"Expected 1 label channel, "
                f"got {label.shape}"
            )

        if dem.shape[0] != 1:
            raise ValueError(
                f"Expected 1 DEM channel, "
                f"got {dem.shape}"
            )

        if sentinel1.shape[-2:] != label.shape[-2:]:
            raise ValueError(
                "Sentinel-1 and label rasters are not aligned"
            )

        if sentinel1.shape[-2:] != dem.shape[-2:]:
            raise ValueError(
                "Sentinel-1 and DEM rasters are not aligned"
            )

        # The STURM cleaning contract specifies no normalization.
        sentinel1 = sentinel1.astype(np.float32)
        if self.channel_order == "swapped":
            sentinel1 = sentinel1[[1, 0], ...]
        dem = dem.astype(np.float32)

        # Binary label: floodmap > 0.
        label = (label > 0).astype(np.float32)

        if not np.isfinite(sentinel1).all():
            raise ValueError(
                f"Non-finite Sentinel-1 values found in "
                f"{sample_dir}"
            )

        if not np.isfinite(dem).all():
            raise ValueError(
                f"Non-finite DEM values found in "
                f"{sample_dir}"
            )

        image = torch.from_numpy(
            sentinel1.copy()
        )

        mask = torch.from_numpy(
            label.copy()
        )

        dem_tensor = torch.from_numpy(
            dem.copy()
        )

        valid_mask = torch.ones_like(mask)

        return {
            "image": image,
            "s1": image.clone(),
            "dem": dem_tensor,
            "mask": mask,
            "valid_mask": valid_mask,
            "sample_id": sample_dir.name,
        }
