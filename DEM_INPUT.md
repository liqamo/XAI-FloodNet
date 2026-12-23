# Native Sen1Floods11 DEM ablation

`dem_input.enabled: false` in `configs/training.yaml` preserves the original
15-channel input. `--dem_input` enables 13 S2 + 2 S1 + 1 DEM channels for all
three shared training entry points. `--no-dem_input` overrides an enabled config.
STURM-Flood and the cross-dataset S1 contract reject DEM input.

For A0-D1, use a new run name and explicitly disable augmentation:

```sh
python train.py --dataset sen1floods11 --root datasets/clean/Sen1Floods11_Clean --run_name a0_d1_v1 --dem_input --no-augmentation
python train_swin_unet.py --dataset sen1floods11 --root datasets/clean/Sen1Floods11_Clean --run_name a0_d1_v1 --dem_input --no-augmentation
python train_ultralight_vm_unet.py --dataset sen1floods11 --root datasets/clean/Sen1Floods11_Clean --run_name a0_d1_v1 --dem_input --no-augmentation
```

These examples inherit the existing training configuration. Preserve any batch-size
or other CLI overrides used by the corresponding baseline when comparing runs.
No training is performed by the statistics computation.

## Data audit and normalization

All 251 training, 86 validation, and 89 test DEMs were inspected before editing:
one float32 band, 512 x 512, NaN nodata, with zero actual invalid/non-finite DEM
pixels. Dimensions and CRS match S1, S2, and labels. The maximum affine coefficient
difference was 6.423897871976614e-18 (serialization noise).

The saved training artifact contains mean **154.4105343766658**, population std
**141.18650448286556**, and **65,798,144** valid pixels from the 251 training tiles.

When DEM is enabled, grid checks require matching shape/CRS and an identity
relative pixel transform within 1e-6. Misaligned data raises an error; it is never
silently resized or reprojected.

The training loader creates `dem_normalization.json` in the clean dataset root
only if absent. It scans only `root/train`, using float64 merged population
moments over valid DEM pixels. Raster masks, declared nodata, NaN, and infinities
are excluded. Label ignore pixels do not exclude otherwise valid elevation:
normalization uses the training input distribution and does not use labels.
Zero variance or no valid pixels raises an error.

The JSON records mean, std, valid pixel count, source split `train`, invalid-value
policy, and sorted training tile IDs. Existing metadata is reused and its tile
manifest checked at training setup. Treat this file and the dataset as immutable
experiment artifacts: tile IDs do not detect edits to raster contents.
Validation/test dataset construction only reads the JSON and fails if it is
missing; it never computes statistics. Normalized DEM is `(elevation-mean)/std`,
float32. Invalid elevation becomes normalized zero (training-mean imputation).
Non-finite normalized outputs raise an error before reaching the model.

S1/S2 normalization and label/mask construction are unchanged. Raw `sample['dem']`
is retained for existing post-processing consumers. Only DEM-enabled samples
add `sample['image']`, containing the 16-channel tensor. When augmentation is on,
the normalized DEM shares the exact S2/S1/label flip and rotation draw. Raw DEM
retains its historical untransformed representation; use `image[-1]` for the model
channel. Validation/test never augment.

## Tracking, resume, and evaluation

Native run configs record `input_channels`, `dem_input.enabled`, and (when enabled)
the full normalization metadata under `dem_input.normalization`. Both best and
last checkpoints embed that same config. Resume rejects DEM-mode or statistics
changes. Legacy configs without a DEM setting mean disabled. New DEM runs refuse
to overwrite nonempty output directories.

Standalone evaluation also requires the explicit/config DEM option and the saved
JSON, and checks its contents against the checkpoint:

```sh
python evaluate.py --model unet --dataset sen1floods11 --root datasets/clean/Sen1Floods11_Clean --run_name a0_d1_v1 --split test --dem_input
```

Augmentation and DEM are independent: A0-D0 (both off), A1-D0 (augmentation only),
A0-D1 (DEM only), A1-D1 (both on). All retain the existing model architectures
apart from input-channel count, split, seed, loss, optimizer, scheduler, threshold,
epochs, and highest-validation-flood-IoU checkpoint selection.

## Verification

`python -m unittest discover -s tests -v` passed all 36 tests in the existing
WSL `ultralight-vmunet` CUDA/Mamba environment. This includes real 16-channel
forward passes for all three models, all four augmentation/DEM combinations,
invalid-value and alignment failures, statistics reuse, legacy/resume checks,
and the pre-existing augmentation, STURM, cross-dataset, and UltraLight tests.
One real sample from each split also produced a finite 16 x 512 x 512 input.
No training experiment was run.
