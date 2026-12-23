# Post-processing methodology

## Separation from inference

The main models receive imagery alone. The [test script](../postprocessing/apply_postprocessing_test.py) operates on saved predictions. **E1–E4 are independent variants of E0.** Each starts from the same thresholded mask.

| ID | Input | Operation |
| --- | --- | --- |
| E0 | Model logits | Sigmoid ≥ 0.5 |
| E1 | E0 | Median filter |
| E2 | E0 | Morphological opening |
| E3 | E0 | Remove connected flood components smaller than the minimum size |
| E4 | E0 | Remove flood predictions where valid, finite DEM slope exceeds 20° |
| E5 | E0 | Median filter → opening → small-object removal |
| E6 | E5 | Apply the same slope rule as E4 |

**E0 versus E4** tests slope filtering alone. **E5 versus E6** holds spatial processing fixed and measures the incremental effect of slope filtering. **E0 versus E6** measures the entire pipeline.

The combined post-processing pipeline reduced false-positive counts across all six native evaluations, accompanied by lower recall and flood IoU. Adding DEM slope filtering after classical spatial processing produced further false-positive reductions, with a small IoU improvement observed only for UltraLight VM-UNet on STURM-Flood.

The added slope filter also removed true positives in every comparison. Flood IoU fell in the other five cases. See the [paired test counts](results.md#filtering-trade-off).

## Dataset-specific parameters

| Parameter | Sen1Floods11 | STURM-Flood |
|---|---:|---:|
| Median kernel | 3×3 | 5×5 |
| Opening kernel | 3×3 | 5×5 |
| Connected components | 8-connectivity | 8-connectivity |
| Minimum object size | 4 pixels | 64 pixels |
| DEM | Copernicus DEM GLO-30 | SRTM |
| Slope threshold | 20° | 20° |

## Validation and test separation

[Calibration](../postprocessing/calibrate_postprocessing.py) compares candidate settings using saved validation predictions from U-Net and Swin-U-Net. Candidates include median kernels of 3 or 5 pixels, opening, closing or opening followed by closing at either size, and minimum component sizes of 4, 8, 16, 32 or 64 pixels. The terrain search considers slope thresholds of 10°, 15° and 20°, elevation percentiles of 95, 97.5 and 99, and their combinations.

Each family is selected independently. Selection uses mean validation flood IoU with mean F1 as the tie-breaker. The table above describes the frozen paper_final_gpu_v1 settings.

[Operations](../postprocessing/operations.py) use nearest-edge median padding and connected-component sizes in pixels. Slope comes from elevation gradients transformed using the raster grid, then converted to degrees. E4 removes predicted positives on valid slopes above 20 degrees. E6 applies the terrain filter after E5. See the [test table](../results/metrics/native_test.csv) for the trade-off.

Validation masks invalid labels around the complete E5 or E6 sequence. Test application masks them at each step. The [effect on metrics is unknown](reproducibility.md#invalid-pixels-in-combined-filtering).

After both reference models have been calibrated and the third model evaluated, transfer the frozen settings without tuning on UltraLight test data.

```sh
python -m postprocessing.apply_postprocessing_test --dataset sen1floods11 --model ultralight_vm_unet --run-name ultralight_final_gpu_v1 --parameters-run-name paper_final_gpu_v1
```

For STURM-Flood repeat the validation, test and transfer sequence with `--dataset sturmflood`. If a fresh calibration differs from the frozen contract, report the difference and keep the new experiment separate.
