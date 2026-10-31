# Research methodology

## Scope

XAI-FloodNet compares flood segmentation models on Sen1Floods11 and STURM-Flood, investigates input-attribution explanations using SHAP GradientExplainer, and evaluates mask post-processing including DEM-derived slope filtering. DEM data is not passed to a segmentation model.

## Experimental sequence

1. Load satellite image channels and flood masks using dataset-specific preprocessing. Exact source data versions, splits, normalization, geospatial alignment, nodata masking, and label conventions are **pending verification**.
2. Train U-Net, Swin-U-Net, and UltraLight VM-UNet under the final settings documented in the README.
3. Select the best checkpoint by validation Flood IoU.
4. Evaluate raw predictions as E0 and report Flood IoU, Background IoU, mIoU, precision, recall, and F1.
5. Compare E1–E6 post-processing variants against E0. Their metric results have not been supplied.
6. Apply SHAP GradientExplainer to model predictions. Explainer background data, output target, and presentation method are pending verification.

## Final training settings

Seed 42; maximum 50 epochs; AdamW; learning rate 0.0001; weight decay 0.00001; loss 0.5 Masked BCEWithLogits plus 0.5 Masked Dice; ReduceLROnPlateau; gradient clipping 1.0; batch size 1 for Sen1Floods11 and 4 for STURM-Flood; no final-experiment augmentation. Checkpoint selection uses validation Flood IoU.

Scheduler arguments, checkpoint tie handling, threshold selection, evaluation split, and metric aggregation are **pending verification**.

## Interpretation

Swin-U-Net has the best supplied Sen1Floods11 Flood IoU (0.8419), while U-Net has the best supplied STURM-Flood Flood IoU (0.6411). These are native E0 values; they do not establish that post-processing improves performance. See [experimental results](results.md).
