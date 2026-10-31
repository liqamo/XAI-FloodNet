# Experimental results

## Scope and provenance

The tables below contain the author-supplied verified **native E0 results before post-processing**. Evaluation split, aggregation convention, and run-to-run variability were not included in the supplied information and remain pending verification. Values are reproduced as provided. No TP, TN, FP, or FN counts are inferred.

## Sen1Floods11

| Metric | U-Net | Swin-U-Net | UltraLight VM-UNet |
|---|---:|---:|---:|
| Flood IoU | 0.8247 | **0.8419** | 0.7927 |
| Background IoU | 0.9729 | **0.9765** | 0.9689 |
| mIoU | 0.8988 | **0.9092** | 0.8808 |
| Precision | 0.9049 | **0.9406** | 0.9211 |
| Recall | **0.9030** | 0.8893 | 0.8504 |
| F1 | 0.9040 | **0.9142** | 0.8844 |

Swin-U-Net achieved the highest Flood IoU (0.8419).

## STURM-Flood

| Metric | U-Net | Swin-U-Net | UltraLight VM-UNet |
|---|---:|---:|---:|
| Flood IoU | **0.6411** | 0.6144 | 0.5979 |
| Background IoU | **0.9028** | 0.8998 | 0.8952 |
| mIoU | **0.7719** | 0.7571 | 0.7466 |
| Precision | 0.7516 | **0.7653** | 0.7555 |
| Recall | **0.8134** | 0.7570 | 0.7414 |
| F1 | **0.7813** | 0.7611 | 0.7484 |

U-Net achieved the highest Flood IoU (0.6411). Swin-U-Net's precision was highest (0.7653), but Flood IoU was not.

## Metric definitions

For a binary flood class, common definitions are `IoU = TP / (TP + FP + FN)`, `precision = TP / (TP + FP)`, `recall = TP / (TP + FN)`, and `F1 = 2 × precision × recall / (precision + recall)`. Background IoU is computed for the background class under the same general IoU definition; mIoU commonly averages class IoUs. These are standard interpretations, not a verified description of the project's exact masking, zero-division, pixel aggregation, or averaging implementation. Confirm those details from source before reproducing values.

## Results not supplied

No post-processing E1–E6 metric table, SHAP result, confusion matrix, uncertainty estimate, per-event breakdown, or prediction visualization has been supplied. Do not describe any post-processing variant as an improvement based on the E0 results alone.
