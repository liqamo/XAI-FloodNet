# Model descriptions

Three segmentation architectures are in the supplied project scope:

| Model | Role | Documented facts |
|---|---|---|
| U-Net | Baseline | Evaluated on both datasets. |
| Swin-U-Net | Proposed model | Evaluated on both datasets. |
| UltraLight VM-UNet | Parallel Vision Mamba model | Evaluated on both datasets. |

No model implementation is included yet. Exact variants, layer configuration, input/output conventions, parameter counts, pretrained weights, implementation sources, and model-specific hyperparameters are **pending verification**. Do not infer these from architecture names.

The final supplied E0 Flood IoU values are:

| Dataset | U-Net | Swin-U-Net | UltraLight VM-UNet | Highest Flood IoU |
|---|---:|---:|---:|---|
| Sen1Floods11 | 0.8247 | **0.8419** | 0.7927 | Swin-U-Net |
| STURM-Flood | **0.6411** | 0.6144 | 0.5979 | U-Net |

These values are pre-post-processing. Full metrics are in [results](results.md).
