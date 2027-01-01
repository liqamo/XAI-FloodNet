# Experimental results

These native E0 values come from saved test evaluations at a sigmoid threshold of 0.5. The [aggregate CSV](../results/metrics/native_test.csv) contains all 42 native E0–E6 records. See the [metric provenance](../results/metrics/README.md) and [flood IoU tables](#flood-iou-by-variant).

The original repository rounded Sen1Floods11 U-Net F1 to 0.9040. Direct rounding of the saved 0.9039499887845363 gives 0.9039.

## Sen1Floods11

| Metric | U-Net | Swin-U-Net | UltraLight VM-UNet |
|---|---:|---:|---:|
| Flood IoU | 0.8247 | **0.8419** | 0.7927 |
| Background IoU | 0.9729 | **0.9765** | 0.9689 |
| mIoU | 0.8988 | **0.9092** | 0.8808 |
| Precision | 0.9049 | **0.9406** | 0.9211 |
| Recall | **0.9030** | 0.8893 | 0.8504 |
| F1 | 0.9039 | **0.9142** | 0.8844 |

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

For a binary flood class, the definitions are `IoU = TP / (TP + FP + FN)`, `precision = TP / (TP + FP)`, `recall = TP / (TP + FN)`, and `F1 = 2 × precision × recall / (precision + recall)`. Background IoU is computed for the background class as `TN / (TN + FP + FN)`. mIoU averages the two class IoUs. The [metric implementation](../evaluation/metric_core.py) pools valid-pixel counts over the split before computing each ratio. Zero denominators return zero.

## Flood IoU by variant

The tables reproduce the CSV’s `iou` values at their stored precision. [E1–E4](postprocessing.md) each start from E0. E5 combines the spatial filters and E6 adds slope filtering to E5.

### Sen1Floods11 variants

| Variant | U-Net | Swin-U-Net | UltraLight VM-UNet |
| --- | ---: | ---: | ---: |
| E0 | 0.8247342543996709 | 0.8419339889961983 | 0.792686514901432 |
| E1 | 0.8238902912846202 | 0.8383458438418282 | 0.7915873268610956 |
| E2 | 0.8238920052883195 | 0.8317920378302743 | 0.7890305306847031 |
| E3 | 0.8247865438799988 | 0.841712066912675 | 0.7925939598559109 |
| E4 | 0.8245309661810127 | 0.8416654275312401 | 0.792562462628498 |
| E5 | 0.8227680491738516 | 0.8316348595365385 | 0.7887235298643552 |
| E6 | 0.8225709508444755 | 0.8313944690068544 | 0.7886062936448344 |

### STURM-Flood variants

| Variant | U-Net | Swin-U-Net | UltraLight VM-UNet |
| --- | ---: | ---: | ---: |
| E0 | 0.6410531874705133 | 0.6143654528138429 | 0.5979180721088506 |
| E1 | 0.6409610665968621 | 0.6172726778610896 | 0.5975286214571444 |
| E2 | 0.6412365041088326 | 0.6087875214210532 | 0.5948523691811342 |
| E3 | 0.6416165287739538 | 0.614175669256478 | 0.5972772488247664 |
| E4 | 0.6403431179832164 | 0.6143091838176523 | 0.5983593800013978 |
| E5 | 0.6395924870705364 | 0.6106264732067299 | 0.5945051605199155 |
| E6 | 0.6387443812372767 | 0.6101407072011679 | 0.594754565833676 |

## Filtering trade-off

The combined post-processing pipeline reduced false-positive counts across all six native evaluations, accompanied by lower recall and flood IoU. Adding DEM slope filtering after classical spatial processing produced further false-positive reductions, with a small IoU improvement observed only for UltraLight VM-UNet on STURM-Flood.

For example, the full E0-to-E6 pipeline on STURM-Flood with Swin-U-Net removed 13.63% of false positives and lost 2.45 percentage points of recall.

Each cell reads **E5 → E6**. Counts and flood IoU are transcribed directly from the [native CSV](../results/metrics/native_test.csv). The CSV’s delta columns use E0 as their reference.

| Dataset | Model | False positives | True positives | Flood IoU |
| --- | --- | ---: | ---: | ---: |
| Sen1Floods11 | U-Net | 225952 → 225691 | 2297212 → 2296447 | 0.8227680491738516 → 0.8225709508444755 |
| Sen1Floods11 | Swin-U-Net | 130045 → 129979 | 2242209 → 2241506 | 0.8316348595365385 → 0.8313944690068544 |
| Sen1Floods11 | UltraLight VM-UNet | 176282 → 176062 | 2162982 → 2162487 | 0.7887235298643552 → 0.7886062936448344 |
| STURM-Flood | U-Net | 2394400 → 2366633 | 7708077 → 7680120 | 0.6395924870705364 → 0.6387443812372767 |
| STURM-Flood | Swin-U-Net | 1970552 → 1935795 | 7100179 → 7073324 | 0.6106264732067299 → 0.6101407072011679 |
| STURM-Flood | UltraLight VM-UNet | 2207552 → 2156635 | 7053623 → 7026299 | 0.5945051605199155 → 0.594754565833676 |

The slope filter removed some true positives in all six comparisons. Flood IoU declined in five. The [experiment definitions](postprocessing.md) distinguish this comparison from the complete E0-to-E6 pipeline. These single-run summaries provide no estimate of variability across seeds or events.
