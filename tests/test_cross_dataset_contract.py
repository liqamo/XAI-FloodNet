from __future__ import annotations

import unittest
from importlib.util import find_spec
from pathlib import Path
import sys

import numpy as np
import rasterio
import torch

from dataloaders.sen1floods11_dataset import Sen1Floods11Dataset
from dataloaders.sturm_flood_dataset import STURMFloodDataset
from training.segmentation_trainer import build_model
from cross_dataset import (
    MODELS,
    STURM_ULTRALIGHT_REUSE_CHECKPOINT,
    model_input,
    validate_source_checkpoint,
)


ROOT = Path(__file__).resolve().parents[1]


class CrossDatasetContractTests(unittest.TestCase):
    def test_ultralight_is_registered(self):
        self.assertEqual(MODELS, ("unet", "swin_unet", "ultralight_vm_unet"))

    @unittest.skipUnless((ROOT / "datasets/clean/Sen1Floods11_Clean").is_dir(), "Local integration fixture absent")
    def test_sen1_fixed_contract_and_legacy_default(self):
        data_root = ROOT / "datasets/clean/Sen1Floods11_Clean"
        fixed = Sen1Floods11Dataset(data_root, "test", input_mode="s1_fixed")
        legacy = Sen1Floods11Dataset(data_root, "test")
        explicit_legacy = Sen1Floods11Dataset(data_root, "test", input_mode="multimodal")
        fixed_sample = fixed[0]
        legacy_sample = legacy[0]
        with rasterio.open(fixed.tiles[0] / "sentinel1.tif") as src:
            raw = src.read().astype(np.float32)
        expected = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        expected = (expected + np.float32(30.0)) / np.float32(40.0)
        self.assertEqual(tuple(fixed_sample["image"].shape), (2, 512, 512))
        self.assertNotIn("s2", fixed_sample)
        self.assertTrue(np.array_equal(fixed_sample["image"].numpy(), expected))
        self.assertTrue(bool((fixed_sample["image"] < 0).any() or (fixed_sample["image"] > 1).any()))
        self.assertEqual(tuple(legacy_sample["s2"].shape), (13, 512, 512))
        self.assertEqual(tuple(legacy_sample["s1"].shape), (2, 512, 512))
        self.assertNotIn("image", legacy_sample)
        self.assertTrue(torch.equal(legacy_sample["s1"], explicit_legacy[0]["s1"]))
        self.assertTrue(torch.equal(legacy_sample["s2"], explicit_legacy[0]["s2"]))

    @unittest.skipUnless((ROOT / "datasets/clean/STURM-FLOOD-Clean").is_dir(), "Local integration fixture absent")
    def test_sturm_native_swap_and_default(self):
        data_root = ROOT / "datasets/clean/STURM-FLOOD-Clean"
        default = STURMFloodDataset(data_root, "test")[0]["image"]
        native = STURMFloodDataset(data_root, "test", channel_order="native")[0]["image"]
        swapped = STURMFloodDataset(data_root, "test", channel_order="swapped")[0]["image"]
        self.assertEqual(tuple(native.shape), (2, 128, 128))
        self.assertTrue(torch.equal(default, native))
        self.assertTrue(torch.equal(swapped[0], native[1]))
        self.assertTrue(torch.equal(swapped[1], native[0]))

    def test_models_accept_two_channels_and_preserve_binary_shape(self):
        for model_name in ("unet", "swin_unet"):
            model = build_model(model_name, 2).eval()
            for side in (512, 128):
                with torch.no_grad():
                    output = model(torch.zeros(1, 2, side, side))
                self.assertEqual(tuple(output.shape), (1, 1, side, side))

    @unittest.skipUnless(
        sys.platform.startswith("linux") and torch.cuda.is_available() and find_spec("mamba_ssm"),
        "real Mamba/PVM construction requires CUDA in WSL",
    )
    def test_real_ultralight_accepts_two_channels(self):
        model = build_model("ultralight_vm_unet", 2).cuda().eval()
        with torch.no_grad():
            output = model(torch.zeros(1, 2, 128, 128, device="cuda"))
        self.assertEqual(tuple(output.shape), (1, 1, 128, 128))

    @unittest.skipUnless(STURM_ULTRALIGHT_REUSE_CHECKPOINT.is_file(), "Local integration fixture absent")
    def test_audited_sturm_ultralight_reuse_is_accepted(self):
        checkpoint = torch.load(
            STURM_ULTRALIGHT_REUSE_CHECKPOINT, map_location="cpu", weights_only=False
        )
        record = validate_source_checkpoint(
            STURM_ULTRALIGHT_REUSE_CHECKPOINT,
            checkpoint,
            "ultralight_vm_unet",
            "sturmflood",
        )
        self.assertTrue(record["reused_existing_checkpoint"])
        self.assertFalse(record["target_domain_tuning"])
        self.assertEqual(record["selected_epoch"], 2)

    def test_native_sen1_ultralight_checkpoint_is_rejected(self):
        checkpoint = {
            "model_name": "ultralight_vm_unet",
            "dataset_name": "sen1floods11",
            "input_channels": 15,
            "effective_run_config": {},
        }
        with self.assertRaisesRegex(ValueError, "input_channels mismatch"):
            validate_source_checkpoint(
                ROOT / "native_sen1.pt", checkpoint, "ultralight_vm_unet", "sen1floods11"
            )

    def test_unregistered_native_checkpoint_is_rejected(self):
        checkpoint = {
            "model_name": "unet",
            "dataset_name": "sturmflood",
            "input_channels": 2,
            "effective_run_config": {},
        }
        with self.assertRaisesRegex(ValueError, "approved cross-dataset contract"):
            validate_source_checkpoint(ROOT / "native_unet.pt", checkpoint, "unet", "sturmflood")

    def test_existing_strict_contract_remains_accepted(self):
        for model_name in ("unet", "swin_unet", "ultralight_vm_unet"):
            checkpoint = {
                "model_name": model_name,
                "dataset_name": "sen1floods11",
                "input_channels": 2,
                "effective_run_config": {
                    "target_domain_tuning": False,
                    "representation": "fixed_sturm_style_db_rescaling",
                },
            }
            self.assertIsNone(validate_source_checkpoint(
                ROOT / f"{model_name}.pt", checkpoint, model_name, "sen1floods11"
            ))

    def test_permutation_equivalence(self):
        canonical = torch.randn(1, 2, 16, 16)
        batch = {"image": canonical}
        h1 = model_input(batch, "sturmflood", "sen1floods11", "H1")
        native_under_h2 = model_input(batch, "sturmflood", "sen1floods11", "H2")
        self.assertTrue(torch.equal(h1, canonical))
        restored_canonical = native_under_h2[:, [1, 0]]
        self.assertTrue(torch.equal(canonical, restored_canonical))


if __name__ == "__main__":
    unittest.main()
