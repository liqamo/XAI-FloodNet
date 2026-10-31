# Explainability methodology

## Specified approach

The project uses SHAP `GradientExplainer` to explain segmentation model predictions with respect to satellite imagery inputs. This is an attribution method; it should be described as indicating input features associated with model output under the chosen explainer setup, not as causal evidence.

DEM is not a model input and therefore is not part of the model-input attribution target. DEM is used only in the separate post-processing stage.

## Pending verification

The original implementation and explanation artifacts are not yet available. Verify and document:

- The SHAP package/API version and model wrapper.
- The background/reference sample set and its selection.
- The output being explained (class, pixel/region aggregation, and logit or probability).
- Whether explanations are computed before or after any preprocessing or thresholding.
- Attribution aggregation, color scale, and visualization choices.
- The number of examples, selection criteria, and limitations shown in each figure.

No SHAP values, figures, or conclusions about feature importance are asserted in this repository state.
