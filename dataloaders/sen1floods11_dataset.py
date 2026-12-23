from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


class Sen1Floods11Dataset(Dataset):
    """
    Dataset loader for the cleaned Sen1Floods11 dataset.

    Returns:
        s2:         [13, H, W] normalized Sentinel-2 tensor
        s1:         [2, H, W] normalized Sentinel-1 tensor
        dem:        [1, H, W] DEM tensor
        mask:       [1, H, W] binary flood mask
        valid_mask: [1, H, W] 1 for valid labels, 0 for ignore pixels
        sample_id:  tile identifier
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        input_mode: str = "multimodal",
        augmentation_enabled: bool = False,
        dem_input_enabled: bool = False,
        dem_normalization_path: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.split_root = self.root / split
        if input_mode not in {"multimodal", "s1_fixed"}:
            raise ValueError(f"Unsupported Sen1Floods11 input mode: {input_mode}")
        self.input_mode = input_mode
        if dem_input_enabled and input_mode != "multimodal":
            raise ValueError("DEM input is only supported for native Sen1Floods11.")
        self.dem_input_enabled = dem_input_enabled
        self.dem_normalization = None
        if dem_input_enabled:
            from dataloaders.dem_normalization import load_statistics
            self.dem_normalization = load_statistics(
                Path(dem_normalization_path) if dem_normalization_path else self.root / "dem_normalization.json"
            )
        if augmentation_enabled and input_mode != "multimodal":
            raise ValueError("Augmentation is only supported for 15-channel Sen1Floods11.")
        self.augmentation_enabled = augmentation_enabled and split == "train"

        if not self.split_root.exists():
            raise FileNotFoundError(
                f"Split directory does not exist: {self.split_root}"
            )

        normalization_path = self.root / "normalization.json"

        if not normalization_path.exists():
            raise FileNotFoundError(
                f"Normalization file not found: {normalization_path}"
            )

        with normalization_path.open("r", encoding="utf-8") as f:
            normalization = json.load(f)

        self.s2_mean = np.asarray(
            normalization["means"]["S2L1C"],
            dtype=np.float32,
        )

        self.s2_std = np.asarray(
            normalization["stds"]["S2L1C"],
            dtype=np.float32,
        )

        self.s1_mean = np.asarray(
            normalization["means"]["S1GRD"],
            dtype=np.float32,
        )

        self.s1_std = np.asarray(
            normalization["stds"]["S1GRD"],
            dtype=np.float32,
        )

        if len(self.s2_mean) != 13 or len(self.s2_std) != 13:
            raise ValueError("Sen1Floods11 Sentinel-2 must contain 13 bands.")

        if len(self.s1_mean) != 2 or len(self.s1_std) != 2:
            raise ValueError("Sen1Floods11 Sentinel-1 must contain 2 bands.")

        self.tiles = sorted(
            p for p in self.split_root.iterdir() if p.is_dir()
        )

        if not self.tiles:
            raise RuntimeError(
                f"No tile directories found in: {self.split_root}"
            )

    def __len__(self) -> int:
        return len(self.tiles)

    @staticmethod
    def _read_raster(path: Path) -> np.ndarray:
        with rasterio.open(path) as src:
            data = src.read()

        return data

    def _normalize(
        self,
        image: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> np.ndarray:
        image = image.astype(np.float32)

        # Replace non-finite image values with zero,
        # according to the preprocessing contract.
        image = np.nan_to_num(
            image,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        mean = mean[:, None, None]
        std = std[:, None, None]

        return (image - mean) / std

    def __getitem__(self, index: int) -> dict:
        tile_dir = self.tiles[index]

        sample_id = tile_dir.name

        s1_path = tile_dir / "sentinel1.tif"
        s2_path = tile_dir / "sentinel2.tif"
        dem_path = tile_dir / "dem.tif"
        label_path = tile_dir / "label.tif"

        required = [s1_path, dem_path, label_path]
        if self.input_mode == "multimodal":
            required.append(s2_path)

        for path in required:
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing required file: {path}"
                )

        s1 = self._read_raster(s1_path)
        s2 = self._read_raster(s2_path) if self.input_mode == "multimodal" else None
        dem = self._read_raster(dem_path)
        label = self._read_raster(label_path)

        if s1.shape[0] != 2:
            raise ValueError(
                f"{sample_id}: expected 2 Sentinel-1 bands, "
                f"got {s1.shape[0]}"
            )

        if s2 is not None and s2.shape[0] != 13:
            raise ValueError(
                f"{sample_id}: expected 13 Sentinel-2 bands, "
                f"got {s2.shape[0]}"
            )

        if dem.shape[0] != 1:
            raise ValueError(
                f"{sample_id}: expected 1 DEM band, "
                f"got {dem.shape[0]}"
            )

        if label.shape[0] != 1:
            raise ValueError(
                f"{sample_id}: expected 1 label band, "
                f"got {label.shape[0]}"
            )

        spatial_shapes = {
            s1.shape[-2:],
            dem.shape[-2:],
            label.shape[-2:],
        }
        if s2 is not None:
            spatial_shapes.add(s2.shape[-2:])

        if len(spatial_shapes) != 1:
            raise ValueError(
                f"{sample_id}: raster dimensions are not aligned: "
                f"S1={s1.shape[-2:]}, "
                f"S2={None if s2 is None else s2.shape[-2:]}, "
                f"DEM={dem.shape[-2:]}, "
                f"label={label.shape[-2:]}"
            )

        if self.input_mode == "multimodal":
            s2 = self._normalize(s2, self.s2_mean, self.s2_std)
            s1 = self._normalize(s1, self.s1_mean, self.s1_std)
        else:
            # Cross-dataset S1-only contract. Raw order is authoritatively
            # [VV, VH]. Preserve values outside [0, 1]: clipping is forbidden.
            s1 = s1.astype(np.float32)
            s1 = np.nan_to_num(s1, nan=0.0, posinf=0.0, neginf=0.0)
            s1 = (s1 + np.float32(30.0)) / np.float32(40.0)

        normalized_dem = None
        if self.dem_input_enabled:
            from dataloaders.dem_normalization import normalize_dem
            normalized_dem = normalize_dem(tile_dir, self.dem_normalization)

        if self.augmentation_enabled and self.dem_input_enabled:
            s2, s1, label, normalized_dem = self._augment(s2, s1, label, normalized_dem)
        elif self.augmentation_enabled:
            s2, s1, label = self._augment(s2, s1, label)

        # Label semantics:
        # -1 = ignore
        #  0 = non-water
        #  1 = water
        label_values = label[0]

        valid_mask = (label_values != -1).astype(np.float32)

        mask = np.where(
            label_values == 1,
            1.0,
            0.0,
        ).astype(np.float32)

        # Keep DEM as a separate input for later DEM validation.
        dem = dem.astype(np.float32)

        result = {
            "s1": torch.from_numpy(s1.copy()),
            "dem": torch.from_numpy(dem.copy()),
            "mask": torch.from_numpy(mask[None, ...]),
            "valid_mask": torch.from_numpy(valid_mask[None, ...]),
            "sample_id": sample_id,
        }
        if self.input_mode == "multimodal":
            result["s2"] = torch.from_numpy(s2.copy())
            if self.dem_input_enabled:
                result["image"] = torch.cat([
                    result["s2"], result["s1"], torch.from_numpy(normalized_dem.copy())
                ])
        else:
            result["image"] = result["s1"]
        return result

    @staticmethod
    def _augment(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
        """Permute spatial pixels together using the project's seeded torch RNG."""
        horizontal = torch.rand(()).item() < 0.5
        vertical = torch.rand(()).item() < 0.5
        k = int(torch.randint(4, ()).item())
        transformed = []
        for array in arrays:
            if horizontal:
                array = np.flip(array, axis=-1)
            if vertical:
                array = np.flip(array, axis=-2)
            # Copy removes negative strides introduced by flips/rotations.
            transformed.append(np.rot90(array, k, axes=(-2, -1)).copy())
        return tuple(transformed)
