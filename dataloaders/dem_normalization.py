"""Training-only DEM statistics; evaluation never creates this metadata."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import rasterio

NODATA_HANDLING = "exclude raster-masked/nodata/non-finite pixels from statistics; fill normalized DEM with 0 (training mean)"


def read_aligned_dem(tile: Path) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(tile / "dem.tif") as dem:
        if dem.count != 1 or dem.crs is None:
            raise ValueError(f"{tile}: DEM requires one band and a CRS")
        for name in ("sentinel1.tif", "sentinel2.tif", "label.tif"):
            with rasterio.open(tile / name) as reference:
                # Express error in pixels, tolerating only serialization noise.
                relative = ~reference.transform * dem.transform
                if (reference.shape != dem.shape or reference.crs != dem.crs
                        or not np.allclose(tuple(relative), (1, 0, 0, 0, 1, 0, 0, 0, 1),
                                           rtol=0, atol=1e-6)):
                    raise ValueError(f"{tile}: DEM is not spatially aligned with {name}")
        values = dem.read(1).astype(np.float64)
        valid = (dem.read_masks(1) != 0) & np.isfinite(values)
        if dem.nodata is not None:
            valid &= values != dem.nodata
    return values, valid


def validate_statistics(stats: dict) -> dict:
    if (stats.get("source_split") != "train"
            or stats.get("nodata_handling") != NODATA_HANDLING
            or stats.get("valid_pixel_count", 0) <= 0
            or not np.isfinite(stats.get("mean", np.nan))
            or not np.isfinite(stats.get("std", np.nan))
            or stats["std"] <= 0):
        raise ValueError("Invalid training DEM normalization metadata")
    return stats


def load_statistics(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return validate_statistics(json.load(file))


def prepare_statistics(root: Path, path: Path) -> dict:
    """Called only by training loader setup; always scan root/train, never other splits."""
    tiles = sorted(p for p in (root / "train").iterdir() if p.is_dir())
    if path.exists():
        stats = load_statistics(path)
        if stats.get("training_tiles") != [p.name for p in tiles]:
            raise ValueError("DEM normalization training tile manifest mismatch")
        return stats
    count, mean, m2 = 0, 0.0, 0.0
    for tile in tiles:
        values, valid = read_aligned_dem(tile)
        values = values[valid]
        n = values.size
        if not n:
            continue
        tile_mean = float(values.mean())
        delta = tile_mean - mean
        total = count + n
        m2 += float(np.square(values - tile_mean).sum()) + delta * delta * count * n / total
        mean += delta * n / total
        count = total
    stats = validate_statistics({
        "mean": mean, "std": float(np.sqrt(m2 / count)) if count else 0.0,
        "valid_pixel_count": int(count), "source_split": "train",
        "nodata_handling": NODATA_HANDLING, "variance": "population (ddof=0)",
        "training_tiles": [p.name for p in tiles],
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(stats, file, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return stats


def normalize_dem(tile: Path, stats: dict) -> np.ndarray:
    values, valid = read_aligned_dem(tile)
    result = np.zeros(values.shape, dtype=np.float32)
    result[valid] = ((values[valid] - stats["mean"]) / stats["std"]).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{tile}: non-finite normalized DEM")
    return result[None]
