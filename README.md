# XAI-FloodNet

**Explainable flood segmentation from satellite imagery, with DEM-based topographic filtering applied after model inference.**

> **Research status:** This repository currently contains project documentation and verified result/configuration information supplied by the project author. Model source code, data, trained weights, experiment logs, figures, and the original execution environment have not yet been added. Implementation-specific details are marked **Pending verification**.

## Project overview

XAI-FloodNet studies deep-learning segmentation of flooded areas in satellite imagery and methods for explaining model predictions. It compares a U-Net baseline, a Swin-U-Net proposed model, and UltraLight VM-UNet (Parallel Vision Mamba) on Sen1Floods11 and STURM-Flood. A separate post-processing stage applies spatial filters and DEM-derived slope filtering to predicted masks. **DEM is not a model input.**

## Problem statement and motivation

Flood extent maps can support situational awareness, but extracting water extent from remote-sensing imagery is challenging and model predictions can be difficult to interpret. This project evaluates segmentation models across two datasets, examines GradientExplainer SHAP explanations, and documents whether spatial and terrain-aware post-processing changes predictions. Post-processing may reduce false positives, but it can also remove valid flooded regions; its effect must therefore be evaluated rather than assumed beneficial.

## Objectives

1. Compare U-Net, Swin-U-Net, and UltraLight VM-UNet for flood segmentation on both datasets.
2. Report flood-focused and class-aware segmentation metrics.
3. Explore SHAP GradientExplainer explanations for model predictions.
4. Evaluate median filtering, morphological opening, small-object removal, and DEM slope filtering as post-processing.
5. Keep model inputs and post-processing inputs distinct and document the experiments reproducibly.

## Research methodology

The documented experiment has four conceptual stages:

1. Prepare dataset imagery and masks. Exact normalization, alignment, split, and nodata handling are **pending verification** against the original code and data protocol.
2. Train each segmentation architecture with the dataset-specific input-channel count and the final configuration below.
3. Select the best checkpoint by validation Flood IoU and evaluate native E0 predictions.
4. Apply the defined post-processing variants to predictions, evaluate their outputs, and use SHAP GradientExplainer for model explainability. Post-processing comparison results and SHAP artifacts have not been supplied.

See [methodology](docs/methodology.md), [datasets](docs/datasets.md), [models](docs/models.md), [post-processing](docs/postprocessing.md), [explainability](docs/explainability.md), and [results](docs/results.md).

## System architecture

```text
Satellite imagery ──> preprocessing ──> segmentation model ──> raw mask (E0)
                                             │                     │
                                             └─> SHAP explanation  └─> E1–E6 post-processing
                                                                      ▲
DEM ─────────────────────────────────────────────────────────────────┘
       (slope filtering only; never a model input)
```

The diagram describes the documented research design, not a claim that pipeline code is present. Data flow and implementation details are pending verification.

## Datasets

| Dataset | Documented model inputs | Notes |
|---|---:|---|
| Sen1Floods11 | 15 channels: 13 Sentinel-2 optical + 2 Sentinel-1 SAR | Copernicus DEM GLO-30 is used only in post-processing. |
| STURM-Flood | 2 released channels: `channel_0`, `channel_1` | Their polarization identities are not assumed. SRTM is used only in post-processing. |

Dataset provenance, exact versions, access instructions, licensing, split definitions, and preprocessing specifics require verification. Do not place datasets in this repository.

## Preprocessing

Input-channel counts and identities are documented above. The exact resizing/cropping, scaling, nodata masking, geospatial alignment, mask encoding, and data split procedures are **pending verification** from the original source and dataset manifests. No augmentation was used in the final experiments.

## Models

- **U-Net:** baseline segmentation model.
- **Swin-U-Net:** proposed model.
- **UltraLight VM-UNet:** Parallel Vision Mamba model.

Architecture variants, implementation sources, parameter counts, pretrained weights, and model-specific settings are pending verification. No model implementations are included in this documentation-only repository state.

## Final training configuration

| Setting | Value |
|---|---|
| Random seed | 42 |
| Maximum epochs | 50 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.00001 |
| Loss | 0.5 Masked BCEWithLogits + 0.5 Masked Dice |
| Scheduler | ReduceLROnPlateau |
| Gradient clipping | 1.0 |
| Batch size | 1 (Sen1Floods11); 4 (STURM-Flood) |
| Data augmentation | None in final experiments |
| Best checkpoint selection | Validation Flood IoU |

Scheduler parameters, loss reduction details, thresholding, validation cadence, and checkpoint tie-breaking are pending verification.

## DEM-based post-processing

| Experiment | Operation |
|---|---|
| E0 | Raw prediction |
| E1 | Median filtering |
| E2 | Morphological opening |
| E3 | Small-object removal |
| E4 | DEM slope filtering |
| E5 | Median + opening + small-object removal |
| E6 | E5 + DEM filter |

Median and opening kernels are 3×3 for Sen1Floods11 and 5×5 for STURM-Flood. Connected components use 8-connectivity. Minimum object size is 4 pixels for Sen1Floods11 and 64 pixels for STURM-Flood. The DEM source is Copernicus DEM GLO-30 for Sen1Floods11 and SRTM for STURM-Flood; the slope threshold is 20°. DEM is exclusively a post-processing source, never a model input. See [post-processing methodology](docs/postprocessing.md). Exact slope computation, edge/nodata handling, and operation order within combined variants are pending verification.

Post-processing may reduce false positives, but can also remove valid flooded regions.

## Explainability

The specified method is SHAP `GradientExplainer`. It is intended to explain model outputs with respect to model input imagery. Background/reference sample selection, explained output target, spatial aggregation, color scaling, and generated figures are pending verification. See [explainability methodology](docs/explainability.md).

## Experimental results

The following are verified **native E0 (pre-post-processing)** results supplied for this project. Values are reported as provided; no confusion-matrix counts are inferred.

### Sen1Floods11

| Metric | U-Net | Swin-U-Net | UltraLight VM-UNet |
|---|---:|---:|---:|
| Flood IoU | 0.8247 | **0.8419** | 0.7927 |
| Background IoU | 0.9729 | **0.9765** | 0.9689 |
| mIoU | 0.8988 | **0.9092** | 0.8808 |
| Precision | 0.9049 | **0.9406** | 0.9211 |
| Recall | **0.9030** | 0.8893 | 0.8504 |
| F1 | 0.9040 | **0.9142** | 0.8844 |

Swin-U-Net achieved the highest Flood IoU on Sen1Floods11 (0.8419).

### STURM-Flood

| Metric | U-Net | Swin-U-Net | UltraLight VM-UNet |
|---|---:|---:|---:|
| Flood IoU | **0.6411** | 0.6144 | 0.5979 |
| Background IoU | **0.9028** | 0.8998 | 0.8952 |
| mIoU | **0.7719** | 0.7571 | 0.7466 |
| Precision | 0.7516 | **0.7653** | 0.7555 |
| Recall | **0.8134** | 0.7570 | 0.7414 |
| F1 | **0.7813** | 0.7611 | 0.7484 |

U-Net achieved the highest Flood IoU on STURM-Flood (0.6411). Swin-U-Net had the highest precision (0.7653) there, despite not having the highest Flood IoU.

Definitions and interpretation notes are in [results and metrics](docs/results.md). Test/validation evaluation protocol and aggregation method remain pending verification.

## Evaluation metrics

Reported metrics are Flood IoU, Background IoU, mean IoU (mIoU), precision, recall, and F1. Metric equations, masking and averaging conventions, and decision threshold should be verified against the implementation before reproducing results. No TP, TN, FP, or FN counts are available in the supplied information.

## Technologies

The project information identifies deep learning, satellite remote sensing, SHAP, and DEM-derived terrain analysis. Specific programming language versions, frameworks, geospatial libraries, and dependency versions are **pending verification**; no package list is asserted here.

## Repository structure

```text
.
├── configs/                   # Experiment configuration (to be added/verified)
├── docs/                      # Research documentation
├── figures/                   # Reviewed figures (to be added)
├── notebooks/                 # Analysis notebooks (to be added)
├── results/
│   ├── comparisons/           # Model and experiment comparisons
│   ├── metrics/               # Compact metric tables
│   └── visualizations/        # Prediction and explanation outputs
├── scripts/                   # Reproducible utility scripts (to be added)
└── src/
    ├── evaluation/
    ├── explainability/
    ├── models/
    ├── postprocessing/
    ├── preprocessing/
    └── training/
```

Empty folders are retained with `.gitkeep` placeholders. No source code or generated results are claimed to exist yet.

## Installation

**Unverified: installation is not currently reproducible from this repository.** No dependency manifest, verified environment specification, or source code has been supplied. Do not treat generic framework installation commands as the project setup. Add a tested environment/requirements file after checking the original university-computer code and package versions.

## Reproducibility notes

- Final experiment settings and the supplied E0 metrics are recorded here.
- The final runs used random seed 42 and no data augmentation.
- DEM participates only in post-processing.
- Best checkpoints were selected using validation Flood IoU.
- Documented dataset sample counts are available; the original split manifests and split-generation protocol still require verification. Source revisions, software versions, hardware, deterministic settings, and run logs must also be recorded from the original experiments before claiming full reproducibility.
- Documented software environment versions, when added, are not necessarily the exact environment used in the original final training runs.
- Dataset files and large model checkpoints are intentionally not included.

## Relevant UN Sustainable Development Goals

The work is relevant to **SDG 11: Sustainable Cities and Communities** through flood-risk awareness and **SDG 13: Climate Action** through tools that may support climate-related disaster assessment. This is a potential research contribution, not a claim of demonstrated operational impact.

## Limitations

- Only author-supplied native E0 metric values are available; no uncertainty estimates, per-event breakdowns, or post-processing results were supplied.
- Cross-dataset metrics differ, but the supplied information does not establish a controlled cross-dataset generalization protocol.
- Terrain filtering can suppress true flood pixels, especially where steep flooded terrain or DEM errors occur.
- SHAP explanations describe model behavior under a chosen explainer setup and do not by themselves establish causal reasoning.
- Implementation, data provenance, and evaluation details remain pending verification.

## Future work

Add the original implementation and verified environment; document dataset versions, splits, and preprocessing; publish post-processing ablations and SHAP visualizations; assess event-level and cross-dataset generalization; and report uncertainty and failure cases. Any future result should include its evaluation protocol and provenance.

## Author and acknowledgments

**Author:** Liqa Mohammad Radwan Dumairi

**Acknowledgments:** Pending confirmation of advisors, institutions, dataset citations, and other contributions. Dataset citations and license notices should be added after checking their authoritative sources and terms. No repository license is included pending review of third-party code and dataset licensing.
