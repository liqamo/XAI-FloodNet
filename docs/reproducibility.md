# Limitations and reproducibility

This release supports inspection of the implementation and [42 native test records](../results/metrics/native_test.csv). **Full reproduction of the original experiments requires additional data and artifacts.** The [usage examples](../README.md#run-the-pipeline) assume prepared inputs and the appropriate environment.

## What is missing

| Stage | Available here | Required for exact replication |
| --- | --- | --- |
| Data preparation | [Clean tile layout](datasets.md), loaders and reported split sizes | Original imagery, labels, raw-to-clean procedure, split manifests, normalization files and preprocessing provenance records |
| Terrain | Slope calculation, filter settings and [optional input checks](../DEM_INPUT.md) | Original aligned DEM tiles and complete alignment procedure. The exact resampling and reprojection history is unknown. |
| Training | [Configuration](../configs/training.yaml), training scripts and documented overrides | Original checkpoints, run configurations, logs and compatible software environments, including the UltraLight CUDA/Mamba build |
| Evaluation and filtering | [Aggregate results and source descriptions](../results/metrics/README.md) | Saved predictions, manifests, validation calibration artifacts and original evaluation outputs |
| Transfer and attribution | [Cross-dataset protocol](methodology.md#cross-dataset-study) and [SHAP target](explainability.md) | Corresponding checkpoints, evaluation records, selected samples and attribution outputs. Quantitative findings cannot be verified from the native CSV. |

The public implementation covers loading prepared tiles. It does not fully document the original raw-to-clean workflow or DEM alignment. Original split manifests and some preprocessing records remain unavailable. Matching tile counts or passing grid checks alone cannot establish identical inputs.

## Event overlap

Sen1Floods11 has flood events represented across splits. A held-out tile can belong to an event also represented during training. Native scores therefore describe the documented tile splits. Generalization to entirely unseen events remains unknown. The separate radar transfer protocol changes datasets and does not resolve event overlap in the native evaluation.

## Invalid pixels in combined filtering

Both [training validation](../training/segmentation_trainer.py) and [standalone evaluation](../evaluate.py) pass valid-label masks to the [pixel counter](../evaluation/metrics.py). The distinction concerns **when invalid pixels are cleared during E5 and E6**.

- [Validation calibration](../postprocessing/calibrate_postprocessing.py) applies `apply_with_valid_mask` around the complete combined operation. Intermediate spatial results can retain predictions at ignored locations until the sequence ends.
- [Test application](../postprocessing/apply_postprocessing_test.py) uses `_valid_step` before and after each operation, clearing ignored locations between stages.

Intermediate values could affect neighboring valid pixels or connected components. The direction and magnitude of any effect on selection or scores are unknown. Sen1Floods11 uses −1 for ignored labels. The STURM-Flood loader marks every label pixel valid. DEM validity is a separate condition for terrain filtering.

## Interpreting new runs

For an independent replication, record tile and event membership, normalization statistics, DEM grid transformations, environment versions, command-line overrides and checkpoint identifiers. Keep new outputs separate from historical files. The test application checks frozen filter settings, so a different validation selection may prevent direct reuse. The published results provide no uncertainty estimates across seeds or events.
