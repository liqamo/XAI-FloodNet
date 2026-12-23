# What SHAP explains

The [final runner](../xai/run_final_shap.py) selects test tiles containing valid labelled flood pixels. For each tile the [wrapper](../xai/roi_wrapper.py) fixes a region of interest (ROI) where the ground truth is flood and the label is valid. SHAP GradientExplainer attributes the **mean raw pre-sigmoid flood logit over this valid ground-truth flood ROI** to input channels and locations.

For a fixed set of pixels R and model logits z, the scalar target is `sum(z[p] for p in R) / |R|`. The ROI stays fixed as the input varies. Thresholded predictions, IoU and DEM decisions play no role in this calculation.

The protocol uses seed 42, 16 selected training backgrounds and 64 samples per explanation. The runner checks the expected input shape, checkpoint location, saved E0 evaluation and output location. Smoke mode selects one eligible test example. Full mode covers eligible test examples and supports `--resume`. Outputs go under `outputs/xai/`.

Attributions depend on the background, target region and model. Ground truth defines the region, so this analysis requires labels and excludes empty flood regions. It cannot establish causality or explain decisions made by the subsequent DEM filter. The runner operates on the native imagery channels only.

See the [run instructions](../README.md#4-explain-a-model-score) and [GradientExplainer reference](https://shap.readthedocs.io/en/latest/generated/shap.GradientExplainer.html).
