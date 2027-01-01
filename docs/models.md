# Segmentation models

All three implementations produce one raw logit per pixel. The shared trainer chooses 15 channels for native Sen1Floods11 and 2 for STURM-Flood. See the [separate 16-channel experiment](../DEM_INPUT.md).

| Implementation | Design | Reference |
| --- | --- | --- |
| [U-Net](../models/baselines/unet.py) | The convolutional decoder concatenates upsampled features with encoder features at matching resolutions. | [Ronneberger et al.](https://arxiv.org/abs/1505.04597) |
| [Swin-U-Net](../models/proposed/swin_unet.py) | Transformer blocks alternate regular and shifted attention windows. Patch merging and expansion change spatial resolution. | [Cao et al.](https://arxiv.org/abs/2105.05537) |
| [UltraLight VM-UNet](../models/proposed/ultralight_vm_unet.py) | Each parallel vision Mamba layer splits channels into four groups, applies the same Mamba module to each and concatenates the outputs. | [Wu et al.](https://arxiv.org/abs/2403.20035) · [Upstream revision](https://github.com/wurenkai/UltraLight-VM-UNet/tree/27e44181b3cd5b0b2ab3ad1e3ddb8cad67368fbd) |

## Optional UltraLight environment

Use a separate Linux or WSL CUDA environment. Install a CUDA-enabled PyTorch build, then the main requirements. Follow the [Mamba installation guidance](https://github.com/state-spaces/mamba) for a compatible build and compiler. With the build prerequisites installed, run

```sh
python -m pip install --no-build-isolation -r requirements-ultralight.txt
python -m pip check
python -c "import torch, timm, mamba_ssm; assert torch.cuda.is_available()"
python -m unittest discover -s tests -p "test_ultralight_vm_unet_contract.py" -v
```

The Mamba version is unpinned because the historical snapshot does not establish a compatible build. CPU checks do not validate this environment.

The [upstream MIT notice](../models/proposed/UltraLight-LICENSE.txt) applies to the adapted UltraLight code. It does not automatically license the entire XAI-FloodNet repository.
