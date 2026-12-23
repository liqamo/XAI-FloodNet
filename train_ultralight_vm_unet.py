"""UltraLight VM-UNet entry point using the shared training protocol."""

from training.segmentation_trainer import train


if __name__ == "__main__":
    train("ultralight_vm_unet")
