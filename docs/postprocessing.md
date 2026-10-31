# Post-processing methodology

## Separation from inference

DEM-derived slope filtering is applied to predicted masks after model inference. DEM is never a model input. The specified slope threshold is 20 degrees. Post-processing may reduce false positives, but can also remove valid flooded regions; the net effect must be measured on the evaluation data.

## Experiment definitions

| ID | Definition |
|---|---|
| E0 | Raw model prediction |
| E1 | Median filtering |
| E2 | Morphological opening |
| E3 | Small-object removal |
| E4 | DEM slope filtering |
| E5 | Median + opening + small-object removal |
| E6 | E5 + DEM slope filtering |

## Dataset-specific parameters

| Parameter | Sen1Floods11 | STURM-Flood |
|---|---:|---:|
| Median kernel | 3×3 | 5×5 |
| Opening kernel | 3×3 | 5×5 |
| Connected components | 8-connectivity | 8-connectivity |
| Minimum object size | 4 pixels | 64 pixels |
| DEM | Copernicus DEM GLO-30 | SRTM |
| Slope threshold | 20° | 20° |

## Implementation details pending verification

The original code is not present. Verify the binary thresholding point, median-filter border mode, structuring element shape, whether removal is based on pixel count or area after resampling, slope algorithm and units, DEM reprojection/resampling, nodata and edge handling, and exact operation ordering in E5/E6. No post-processing metric results have been provided.
