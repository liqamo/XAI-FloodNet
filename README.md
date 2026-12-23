# XAI-FloodNet

**Explainable flood segmentation from satellite imagery**

Liqa Mohammad Radwan Dumairi · Final-year Computer Science (Artificial Intelligence) project · Universiti Teknikal Malaysia Melaka (UTeM)

Radar shadows can resemble floodwater in satellite imagery. XAI-FloodNet compares three networks for pixel-level flood mapping, tests how spatial and terrain filters affect false alarms and missed flooding, and uses SHAP to examine which image features influence model scores within labelled flood regions.

## Native test results

Each model was trained and tested on separate splits of the same dataset. Flood-class intersection over union (IoU) is shown at the published display precision. E0 uses a sigmoid threshold of 0.5. E6 applies spatial cleanup followed by a digital elevation model (DEM) slope filter.

| Model | Sen1Floods11 E0 | E6 | STURM-Flood E0 | E6 |
| --- | ---: | ---: | ---: | ---: |
| U-Net | 0.8247 | 0.8226 | **0.6411** | 0.6387 |
| Swin-U-Net | **0.8419** | 0.8314 | 0.6144 | 0.6101 |
| UltraLight VM-UNet | 0.7927 | 0.7886 | 0.5979 | 0.5948 |

Swin-U-Net led on Sen1Floods11 and U-Net led on STURM-Flood before filtering. E6 reduced false-positive counts by 5.8% to 13.6% relative to E0.

The combined post-processing pipeline reduced false-positive counts across all six native evaluations, accompanied by lower recall and flood IoU. Adding DEM slope filtering after classical spatial processing produced further false-positive reductions, with a small IoU improvement observed only for UltraLight VM-UNet on STURM-Flood.

The [E5 versus E6 comparison](docs/results.md#filtering-trade-off) isolates the added slope filter. It removed true positives as well as false positives, lowering flood IoU in five of six comparisons. The full E0-to-E6 change includes all spatial operations.

[All native metrics](docs/results.md) · [42 test records with confusion counts](results/metrics/native_test.csv) · [Experiment protocol](docs/methodology.md)

## Workflow

```mermaid
flowchart LR
    S[Sentinel-1 SAR] --> L[Dataset loader]
    O[Sentinel-2 optical on Sen1Floods11] --> L
    L --> M[Segmentation network]
    M --> P[Pixel logits]
    P --> T[Sigmoid and threshold at 0.5]
    T --> E[Raw mask E0]
    E --> A[Independent spatial variants E1, E2, E3]
    E --> B[DEM alone E4]
    E --> C[Median then opening then size filter E5]
    C --> F[E5 plus slope filter E6]
    D[Aligned DEM] --> G[Slope in degrees]
    G --> B
    G --> F
    P --> X[SHAP attribution of mean pre-sigmoid logit]
    R[Valid labelled flood region] --> X
```

**DEM enters after inference in the main experiment.** Both loaders read elevation tiles alongside imagery. The network receives imagery alone. A separate [Sen1Floods11 ablation](DEM_INPUT.md) can append normalized elevation with `--dem_input`. That option is off by default and excluded from the table above.

- **U-Net** provides a convolutional encoder-decoder baseline with skip connections.
- **Swin-U-Net** uses a hierarchical transformer with shifted-window attention.
- **UltraLight VM-UNet** compares a parallel vision Mamba design. It needs a separate CUDA environment. See [model sources](docs/models.md).

## Data and preprocessing

| Official source | Native model input | Train / validation / test |
| --- | --- | --- |
| [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) | 13 Sentinel-2 bands followed by 2 Sentinel-1 bands, standardized per band | 251 / 86 / 89 |
| [STURM-Flood](https://zenodo.org/records/12748983) | 2 Sentinel-1 channels in released order, converted to float32 without rescaling | 15,117 / 3,243 / 3,242 |

The counts describe the local cleaned splits. Follow the [tile layout and normalization guide](docs/datasets.md) before training. The raw downloads require additional preparation. This repository does not contain the original cleaner, split manifests, DEM alignment process, imagery or trained weights.

## Scope and reproducibility

The native comparison uses the best validation flood IoU checkpoint for each model and dataset. The separate [cross-dataset protocol](docs/methodology.md#cross-dataset-study) uses two radar channels in both domains. The native table excludes transfer and DEM-input ablation scores.

Sen1Floods11 splits share flood events, so these scores cannot establish performance on entirely unseen events. Validation and test also differ in how they mask invalid pixels during combined filtering. See [limitations and missing artifacts](docs/reproducibility.md) before interpreting the results or attempting replication. This checkout alone cannot reproduce the full study.

## Set up and test

Use Python 3.11 from the repository root. The local CPU checks used Python 3.11.16. Install a [PyTorch build](https://pytorch.org/get-started/locally/) appropriate for your hardware. The commands below use the default pip build.

```sh
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Tests use synthetic rasters and model forward passes. Integration checks skip when local datasets, a specific checkpoint or CUDA/Mamba are unavailable. The [historical CUDA 12.8 snapshot](requirements-xai-floodnet.txt) is separate from the direct dependencies. For UltraLight, follow the [optional setup](docs/models.md).

## Run the pipeline

Use a fresh output directory and trusted checkpoints only. Examples use the historical run IDs required by the reporting and frozen-parameter scripts. Reusing an existing ID can overwrite artifacts. Run these commands in a clean checkout with prepared data.

### 1. Train

```sh
python train.py --dataset sen1floods11 --root datasets/clean/Sen1Floods11_Clean --batch_size 1 --run_name paper_final_gpu_v1
python train_swin_unet.py --dataset sen1floods11 --root datasets/clean/Sen1Floods11_Clean --batch_size 1 --run_name paper_final_gpu_v1
python train_ultralight_vm_unet.py --dataset sen1floods11 --root datasets/clean/Sen1Floods11_Clean --batch_size 1 --run_name ultralight_final_gpu_v1
```

For STURM-Flood substitute `--dataset sturmflood --root datasets/clean/STURM-FLOOD-Clean --batch_size 4`. The shared [configuration](configs/training.yaml) defaults to 4. The Sen1Floods11 override matters. Optional `--augmentation` applies paired flips and right-angle rotations to native Sen1Floods11 training samples only. It was disabled for the main comparison.

### 2. Evaluate each trained model

```sh
python evaluate.py --dataset sen1floods11 --model unet --run_name paper_final_gpu_v1 --split validation --batch_size 1
python evaluate.py --dataset sen1floods11 --model unet --run_name paper_final_gpu_v1 --split test --batch_size 1
```

Repeat both commands with `--model swin_unet`. Use `--model ultralight_vm_unet --run_name ultralight_final_gpu_v1` for the third network. Checkpoints, prediction manifests and metrics live under `outputs/<model>/<dataset>/<run>/`. For a separate two-channel transfer study see `python cross_dataset.py --help` and the [protocol](docs/methodology.md).

### 3. Calibrate on validation and apply to test

```sh
python -m postprocessing.calibrate_postprocessing --dataset sen1floods11 --run-name paper_final_gpu_v1
python -m postprocessing.apply_postprocessing_test --dataset sen1floods11 --run-name paper_final_gpu_v1
```

Calibration requires both U-Net and Swin-U-Net validation predictions. The second command checks the selected parameters against a frozen contract and can reject a new run that selects different values. See [terrain filtering and UltraLight transfer](docs/postprocessing.md).

### 4. Explain a model score

```sh
python -m xai.run_final_shap --dataset sen1floods11 --model unet --run_name paper_final_gpu_v1 --mode smoke --device cpu
```

This requires the best checkpoint and saved test evaluation. SHAP explains the **mean raw pre-sigmoid flood logit over the valid ground-truth flood region of interest (ROI)**. Binary predictions, IoU and DEM filtering decisions are outside this target. Smoke mode explains one eligible tile. Full mode can be expensive. See [attribution protocol](docs/explainability.md).

## Repository map and status

| Location | Contents |
| --- | --- |
| `configs/`, `dataloaders/` | Paths, training settings, raster loading and optional augmentation |
| `models/`, `losses/`, `training/` | Three networks, masked losses and shared trainer |
| `evaluation/`, `postprocessing/`, `xai/` | Pixel metrics, E1–E6 filters and attribution scripts |
| `tests/` | Unit and integration checks |
| `docs/`, `results/metrics/`, [reporting](results/reporting/README.md) | Methods, reviewed aggregates and report generators |
| `src/`, `scripts/`, `figures/`, `notebooks/` | Original repository placeholders. No notebooks are supplied. Use the commands above. |

**Next work** includes publishing a reproducible raw-to-clean workflow and split identifiers subject to data permissions, validating a portable Mamba environment, and quantifying uncertainty by flood event. These experiments do not establish operational flood warning performance.

## References and acknowledgements

Thanks to the [Sen1Floods11 maintainers](https://github.com/cloudtostreet/Sen1Floods11), the [STURM-Flood authors](https://doi.org/10.1080/20964471.2025.2458714) and the developers of [SHAP](https://github.com/shap/shap). See [model references and third-party terms](docs/models.md). No project-wide license has been selected.
