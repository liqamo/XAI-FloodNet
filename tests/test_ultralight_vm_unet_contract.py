"""Integration contract checks for the official UltraLight VM-UNet adaptation."""

from pathlib import Path
import unittest
from importlib.util import find_spec

import torch
from torch.utils.data import DataLoader

from dataloaders.sen1floods11_loader import create_sen1floods11_loaders
from dataloaders.sturm_flood_dataset import STURMFloodDataset
from losses.segmentation_loss import CombinedLoss
if not torch.cuda.is_available() or not find_spec("mamba_ssm"):
    raise unittest.SkipTest("UltraLight requires CUDA and Mamba")

from models.proposed.ultralight_vm_unet import UltraLight_VM_UNet


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class UltraLightVMUNetContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("Real-Mamba integration checks require CUDA.")
        cls.device = torch.device("cuda")

    def check_synthetic_contract(self, channels):
        model = UltraLight_VM_UNet(input_channels=channels, num_classes=1).to(self.device)
        inputs = torch.randn(1, channels, 64, 64, device=self.device, requires_grad=True)
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (1, 1, 64, 64))
        self.assertTrue(torch.isfinite(logits).all().item())
        logits.mean().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all().item())
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in gradients))

    def test_sen1_synthetic_contract(self):
        self.check_synthetic_contract(15)

    def test_sturm_synthetic_contract(self):
        self.check_synthetic_contract(2)

    def test_forward_returns_raw_logits(self):
        model = UltraLight_VM_UNet(input_channels=2, num_classes=1).to(self.device)
        with torch.no_grad():
            model.final.weight.zero_()
            model.final.bias.fill_(2.0)
            logits = model(torch.zeros(1, 2, 64, 64, device=self.device))
        self.assertTrue(torch.equal(logits, torch.full_like(logits, 2.0)))

    def check_dataset_contract(self, dataset_name):
        if dataset_name == "sen1floods11":
            root = PROJECT_ROOT / "datasets" / "clean" / "Sen1Floods11_Clean"
            train_loader, _, _ = create_sen1floods11_loaders(root, 1, 0)
            batch = next(iter(train_loader))
            inputs = torch.cat([batch["s2"], batch["s1"]], dim=1)
        else:
            root = PROJECT_ROOT / "datasets" / "clean" / "STURM-FLOOD-Clean"
            sample_dir = next(path for path in (root / "train").iterdir() if path.is_dir())
            train_dataset = STURMFloodDataset.__new__(STURMFloodDataset)
            train_dataset.root = root
            train_dataset.split = "train"
            train_dataset.channel_order = "native"
            train_dataset.samples = [sample_dir]
            train_loader = DataLoader(
                train_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=0,
            )
            batch = next(iter(train_loader))
            inputs = batch["image"]

        masks = batch["mask"].to(self.device)
        valid_mask = batch["valid_mask"].to(self.device)
        inputs = inputs.to(self.device)
        model = UltraLight_VM_UNet(input_channels=inputs.shape[1], num_classes=1).to(self.device)
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape[-2:]), tuple(masks.shape[-2:]))
        self.assertTrue(torch.isfinite(logits).all().item())
        loss = CombinedLoss()(logits, masks, valid_mask)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in gradients))

    @unittest.skipUnless((PROJECT_ROOT / "datasets/clean/Sen1Floods11_Clean").is_dir(), "Clean data absent")
    def test_sen1_loader_loss_contract(self):
        self.check_dataset_contract("sen1floods11")

    @unittest.skipUnless((PROJECT_ROOT / "datasets/clean/STURM-FLOOD-Clean").is_dir(), "Clean data absent")
    def test_sturm_loader_loss_contract(self):
        self.check_dataset_contract("sturmflood")


if __name__ == "__main__":
    unittest.main()
