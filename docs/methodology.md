# Research methodology

## Native training and evaluation

The main comparison pairs each of the [three architectures](models.md) with each dataset. Native means that training, checkpoint selection and testing use the corresponding splits of one dataset. Sen1Floods11 supplies 13 Sentinel-2 bands followed by VV and VH. STURM-Flood supplies two Sentinel-1 bands in released order. Both loaders read aligned DEM tiles separately. Only imagery enters the networks in these six runs.

For each [clean dataset](datasets.md), the [trainer](../training/segmentation_trainer.py) fits a binary segmentation network on the training split. Only validation flood IoU determines which checkpoint advances to native test evaluation. A strict increase replaces the best checkpoint, so ties retain the earlier epoch.

## Final training settings

| Setting | Main runs |
| --- | --- |
| Seed and training budget | 42, up to 50 epochs |
| Batch size | Sen1Floods11 1, STURM-Flood 4 |
| Optimizer | AdamW, learning rate 0.0001, weight decay 0.00001 |
| Loss | 0.5 × masked binary cross-entropy with logits + 0.5 × masked Dice loss |
| Gradient clipping | Maximum norm 1.0 |
| Learning rate schedule | ReduceLROnPlateau on validation loss, minimum mode, factor 0.5, patience 3 |
| Augmentation | Disabled |

The [shared configuration](../configs/training.yaml) defaults to batch size 4. The [training examples](../README.md#1-train) override it for Sen1Floods11.

## From logits to results

1. The [evaluator](../evaluate.py) turns each pixel logit into a probability with sigmoid. A probability ≥ 0.5 predicts flood (E0).
2. The [scoring code](../evaluation/metrics.py) counts true and false positives and negatives over valid pixels. [Metrics](results.md) use pooled split counts. Sen1Floods11 ignores labels of −1. STURM-Flood treats all pixels as valid.
3. Saved validation predictions from U-Net and Swin-U-Net determine shared filter settings per dataset. The [test procedure](postprocessing.md) applies frozen settings to all three models. DEM-derived slope refines masks in E4 and E6. See the [masking caveat](reproducibility.md#invalid-pixels-in-combined-filtering).
4. [SHAP](explainability.md) follows a separate path from the network output. Its target is the mean raw pre-sigmoid flood logit over the valid ground-truth flood ROI.

## Optional DEM-input ablation

The [Sen1Floods11 ablation](../DEM_INPUT.md) appends elevation normalized with training statistics as channel 16 via `--dem_input`. This option defaults to off and is unavailable for STURM-Flood and cross-dataset training. The ablation notes document implementation checks. No ablation score is included in the native comparison.

## Cross-dataset study

Here the source and target datasets differ. The separate [evaluator](../cross_dataset.py) requires a source checkpoint with two channels. Native 15-channel Sen1Floods11 weights are incompatible. The training flag `--cross_dataset_s1` enforces the run ID `cross_dataset_s1_v1` and fixed hyperparameters. Sen1Floods11 radar values use (x + 30) / 40 after replacing non-finite values with zero, without clipping. STURM uses its released values. H1 preserves target channel order. H2 reverses it to examine uncertainty about radar channel correspondence. Inspect `python cross_dataset.py --help` for source, target, checkpoint and hypothesis arguments. The audited UltraLight reuse workflow also depends on local validation artifacts. Keep transfer scores separate from native test results. The public [CSV](../results/metrics/native_test.csv) contains native results only. Transfer scores are unknown from this release.
