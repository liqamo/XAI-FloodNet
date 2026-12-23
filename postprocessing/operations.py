"""Binary-mask and DEM post-processing operations.

All mask functions return boolean arrays and never mutate their inputs.  DEM is
used only here, after inference; it is never exposed to a model.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from scipy import ndimage


def _binary_2d(mask: np.ndarray) -> np.ndarray:
    result = np.asarray(mask).squeeze()
    if result.ndim != 2:
        raise ValueError(f"Expected a 2-D mask (optionally singleton-banded), got {mask.shape}")
    return result.astype(bool, copy=False)


def _square(size: int) -> np.ndarray:
    if size not in (3, 5):
        raise ValueError("Structuring/filter size must be 3 or 5")
    return np.ones((size, size), dtype=bool)


def median_denoise(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    """Median filter a saved binary prediction mask."""
    return ndimage.median_filter(
        _binary_2d(mask).astype(np.uint8), size=kernel_size, mode="nearest"
    ).astype(bool)


def morphological_process(mask: np.ndarray, operation: str, size: int) -> np.ndarray:
    """Apply square-structuring-element binary morphology."""
    binary = _binary_2d(mask)
    structure = _square(size)
    if operation == "opening":
        return ndimage.binary_opening(binary, structure=structure)
    if operation == "closing":
        return ndimage.binary_closing(binary, structure=structure)
    if operation == "opening_then_closing":
        opened = ndimage.binary_opening(binary, structure=structure)
        return ndimage.binary_closing(opened, structure=structure)
    raise ValueError(f"Unsupported morphology operation: {operation}")


EIGHT_CONNECTIVITY = np.ones((3, 3), dtype=np.uint8)


def component_sizes(mask: np.ndarray) -> np.ndarray:
    """Return foreground connected-component sizes using 8-connectivity."""
    labels, count = ndimage.label(_binary_2d(mask), structure=EIGHT_CONNECTIVITY)
    if count == 0:
        return np.empty(0, dtype=np.int64)
    return np.bincount(labels.ravel(), minlength=count + 1)[1:].astype(np.int64)


def remove_small_objects(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Remove 8-connected flood components containing fewer than min_size pixels."""
    if min_size <= 0:
        raise ValueError("min_size must be positive")
    labels, count = ndimage.label(_binary_2d(mask), structure=EIGHT_CONNECTIVITY)
    if count == 0:
        return np.zeros(labels.shape, dtype=bool)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = sizes >= min_size
    keep[0] = False
    return keep[labels]


def _pixel_basis_metres(
    transform: Any, crs: Any, height: int, width: int
) -> np.ndarray:
    """Return a 2x2 matrix mapping (column,row) pixel offsets to metres."""
    values = np.asarray(tuple(transform)[:6], dtype=float)
    if values.size != 6 or not np.isfinite(values).all():
        raise ValueError("DEM affine transform is missing or non-finite")
    a, b, _c, d, e, f = values
    basis = np.array([[a, b], [d, e]], dtype=float)
    if abs(np.linalg.det(basis)) <= np.finfo(float).eps:
        raise ValueError("DEM affine transform is singular")
    if crs is None:
        raise ValueError("DEM has no CRS; defensible slope cannot be calculated")

    if crs.is_projected:
        units = (getattr(crs, "linear_units", None) or "").lower()
        factor = getattr(crs, "linear_units_factor", None)
        if factor is None:
            raise ValueError("Projected DEM CRS does not expose a linear-unit conversion")
        # rasterio versions expose either a number or (unit name, factor).
        factor = factor[1] if isinstance(factor, tuple) else factor
        if not np.isfinite(float(factor)) or float(factor) <= 0:
            raise ValueError("Projected DEM CRS has an invalid linear-unit conversion")
        if "metre" not in units and "meter" not in units and not math.isclose(float(factor), 1.0):
            raise ValueError(f"Projected DEM units are not metres: {units!r}")
        return basis * float(factor)

    if not crs.is_geographic:
        raise ValueError("DEM CRS is neither projected nor geographic")

    # Convert angular pixel vectors to metres at tile-centre latitude using the
    # reference ellipsoid radii of curvature. This is accurate for these small
    # tiles and preserves affine rotation/shear.
    center_col = width / 2.0
    center_row = height / 2.0
    center_lat = d * center_col + e * center_row + f
    if not np.isfinite(center_lat) or abs(center_lat) >= 89.0:
        raise ValueError(f"Geographic DEM center latitude is unsuitable: {center_lat}")
    # Rasterio's CRS wrapper does not consistently expose ellipsoid fields, so
    # read the authoritative SPHEROID parameters from its WKT representation.
    match = re.search(
        r'SPHEROID\["[^"]+",\s*([0-9.eE+-]+),\s*([0-9.eE+-]+)', crs.to_wkt()
    )
    if match is None:
        raise ValueError("Geographic DEM CRS WKT lacks reference-ellipsoid parameters")
    semi_major = float(match.group(1))
    inv_flattening = float(match.group(2))
    if not np.isfinite([semi_major, inv_flattening]).all() or semi_major <= 0 or inv_flattening <= 0:
        raise ValueError("Geographic DEM CRS lacks a valid reference ellipsoid")
    flattening = 1.0 / inv_flattening
    eccentricity_sq = flattening * (2.0 - flattening)
    latitude = math.radians(center_lat)
    denominator = math.sqrt(1.0 - eccentricity_sq * math.sin(latitude) ** 2)
    prime_vertical = semi_major / denominator
    meridional = semi_major * (1.0 - eccentricity_sq) / denominator**3
    metres_per_degree_lon = math.pi / 180.0 * prime_vertical * math.cos(latitude)
    metres_per_degree_lat = math.pi / 180.0 * meridional
    return np.array(
        [[a * metres_per_degree_lon, b * metres_per_degree_lon],
         [d * metres_per_degree_lat, e * metres_per_degree_lat]], dtype=float
    )


def calculate_slope_degrees(
    dem: np.ndarray, transform: Any, crs: Any, valid_mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Calculate terrain slope in degrees from a georeferenced elevation grid."""
    elevation = np.asarray(dem, dtype=np.float64).squeeze()
    if elevation.ndim != 2:
        raise ValueError(f"Expected a 2-D DEM, got {dem.shape}")
    valid = np.isfinite(elevation)
    if valid_mask is not None:
        valid &= _binary_2d(valid_mask)
    if valid.sum() < 4:
        raise ValueError("DEM has too few valid pixels for slope calculation")
    filled = elevation.copy()
    if not valid.all():
        # Nearest-valid fill prevents NaNs contaminating neighbouring gradients;
        # originally invalid pixels remain excluded from filtering/statistics.
        indices = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        filled[~valid] = filled[tuple(indices[:, ~valid])]
    basis = _pixel_basis_metres(
        transform, crs, elevation.shape[0], elevation.shape[1]
    )
    dz_drow, dz_dcol = np.gradient(filled)
    # [dz/dcol,dz/drow] = [dz/dx,dz/dy] @ basis
    world_gradient = np.stack((dz_dcol, dz_drow), axis=-1) @ np.linalg.inv(basis)
    slope = np.degrees(np.arctan(np.linalg.norm(world_gradient, axis=-1)))
    slope[~valid] = np.nan
    col_res = float(np.linalg.norm(basis[:, 0]))
    row_res = float(np.linalg.norm(basis[:, 1]))
    metadata = {
        "crs": str(crs),
        "crs_type": "projected" if crs.is_projected else "geographic_ellipsoid_conversion",
        "column_pixel_size_metres": col_res,
        "row_pixel_size_metres": row_res,
        "valid_pixel_count": int(valid.sum()),
    }
    return slope, valid, metadata


def apply_dem_filter(
    mask: np.ndarray,
    dem: np.ndarray,
    slope_degrees: np.ndarray,
    valid_dem: np.ndarray,
    family: str,
    slope_threshold: float | None = None,
    elevation_percentile: float | None = None,
) -> tuple[np.ndarray, float | None]:
    """Remove predicted flood pixels meeting the selected DEM rule."""
    result = _binary_2d(mask).copy()
    valid = _binary_2d(valid_dem)
    removal = np.zeros(result.shape, dtype=bool)
    elevation_threshold = None
    if family in ("slope_only", "combined"):
        if slope_threshold is None:
            raise ValueError("slope_threshold is required")
        removal |= valid & np.isfinite(slope_degrees) & (slope_degrees > slope_threshold)
    if family in ("relative_elevation_only", "combined"):
        if elevation_percentile is None:
            raise ValueError("elevation_percentile is required")
        values = np.asarray(dem, dtype=float).squeeze()[valid]
        elevation_threshold = float(np.percentile(values, elevation_percentile))
        removal |= valid & (np.asarray(dem).squeeze() > elevation_threshold)
    if family not in ("slope_only", "relative_elevation_only", "combined"):
        raise ValueError(f"Unsupported DEM filter family: {family}")
    result[removal] = False
    return result, elevation_threshold
