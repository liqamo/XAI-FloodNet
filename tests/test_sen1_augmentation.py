from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dataloaders.sen1floods11_dataset import Sen1Floods11Dataset
from dataloaders.sen1floods11_loader import create_sen1floods11_loaders
from training.segmentation_trainer import (
    capture_rng_state, get_loaders, parse_args, restore_rng_state, set_seed,
    validate_resume_checkpoint,
    train,
)


class Sen1AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        normalization = {
            "means": {"S2L1C": list(range(13)), "S1GRD": [10, 20]},
            "stds": {"S2L1C": [2] * 13, "S1GRD": [4, 8]},
        }
        (self.root / "normalization.json").write_text(json.dumps(normalization))
        for split in ("train", "validation", "test"):
            tile = self.root / split / "tile"
            tile.mkdir(parents=True)
            for name in ("sentinel1", "sentinel2", "label", "dem"):
                (tile / f"{name}.tif").touch()
        grid = np.arange(25, dtype=np.float32).reshape(1, 5, 5) - 12
        self.image = np.concatenate([grid + 100 * c for c in range(15)])
        self.label = (np.arange(25).reshape(1, 5, 5) % 3 - 1).astype(np.int16)
        self.dem = grid.copy()
        self.rasters = {
            "sentinel2.tif": self.image[:13] * 2 + np.arange(13)[:, None, None],
            "sentinel1.tif": self.image[13:] * np.array([4, 8])[:, None, None]
            + np.array([10, 20])[:, None, None],
            "label.tif": self.label,
            "dem.tif": self.dem,
        }
        reader = patch.object(
            Sen1Floods11Dataset, "_read_raster",
            side_effect=lambda path: self.rasters[path.name].copy(),
        )
        reader.start()
        self.addCleanup(reader.stop)

    def assert_sample_equal(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for key in left:
            if isinstance(left[key], torch.Tensor):
                self.assertTrue(torch.equal(left[key], right[key]), key)
            else:
                self.assertEqual(left[key], right[key])

    def test_all_16_policy_choices_preserve_channels_labels_and_alignment(self):
        dataset = Sen1Floods11Dataset(self.root, augmentation_enabled=True)
        for horizontal, vertical, k in itertools.product((False, True), (False, True), range(4)):
            with self.subTest(horizontal=horizontal, vertical=vertical, k=k):
                # Independent reference using indexing and torch, not NumPy rot90.
                expected_image = torch.from_numpy(self.image.copy())
                expected_label = torch.from_numpy(self.label.copy())
                for axis, enabled in ((-1, horizontal), (-2, vertical)):
                    if enabled:
                        expected_image = expected_image.flip((axis,))
                        expected_label = expected_label.flip((axis,))
                expected_image = expected_image.rot90(k, (-2, -1))
                expected_label = expected_label.rot90(k, (-2, -1))
                with patch("torch.rand", side_effect=[torch.tensor(0.1 if horizontal else 0.9),
                                                       torch.tensor(0.1 if vertical else 0.9)]), \
                     patch("torch.randint", return_value=torch.tensor(k)):
                    sample = dataset[0]
                image = torch.cat([sample["s2"], sample["s1"]])
                self.assertEqual(tuple(image.shape), (15, 5, 5))
                self.assertTrue(torch.equal(image, expected_image))
                self.assertTrue(torch.equal(sample["valid_mask"], expected_label != -1))
                self.assertTrue(torch.equal(sample["mask"], expected_label == 1))
                restored_label = torch.where(sample["valid_mask"].bool(), sample["mask"], -1)
                self.assertTrue(torch.equal(restored_label, expected_label))
                self.assertEqual(set(restored_label.unique().tolist()), {-1, 0, 1})
                self.assertTrue(torch.equal(sample["dem"], torch.from_numpy(self.dem)))

    def test_raw_label_dtype_and_values_are_preserved(self):
        for seed in range(16):
            set_seed(seed)
            _, label = Sen1Floods11Dataset._augment(self.image, self.label)
            self.assertEqual(label.dtype, self.label.dtype)
            self.assertEqual(set(np.unique(label)), {-1, 0, 1})

    def test_disabled_matches_original_normalization_and_mask_path_without_rng(self):
        default = Sen1Floods11Dataset(self.root)
        disabled = Sen1Floods11Dataset(self.root, augmentation_enabled=False)
        with patch.object(Sen1Floods11Dataset, "_augment", side_effect=AssertionError("called")):
            before = torch.get_rng_state().clone()
            sample = disabled[0]
            self.assert_sample_equal(sample, default[0])
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(torch.cat([sample["s2"], sample["s1"]]), torch.from_numpy(self.image)))
        self.assertTrue(torch.equal(sample["mask"], torch.from_numpy(self.label == 1)))
        self.assertTrue(torch.equal(sample["valid_mask"], torch.from_numpy(self.label != -1)))

    def test_validation_test_never_augment_even_when_requested_directly(self):
        for split in ("validation", "test"):
            baseline = Sen1Floods11Dataset(self.root, split)
            requested = Sen1Floods11Dataset(self.root, split, augmentation_enabled=True)
            self.assertFalse(requested.augmentation_enabled)
            with patch.object(Sen1Floods11Dataset, "_augment", side_effect=AssertionError("called")):
                before = torch.get_rng_state().clone()
                self.assert_sample_equal(baseline[0], requested[0])
                self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_loader_wiring_and_excluded_modes(self):
        loaders = get_loaders("sen1floods11", self.root, 1, 0, augmentation_enabled=True)
        self.assertEqual([loader.dataset.augmentation_enabled for loader in loaders], [True, False, False])
        baseline = create_sen1floods11_loaders(self.root, 1, 0)
        self.assertFalse(any(loader.dataset.augmentation_enabled for loader in baseline))
        for dataset, cross in (("sturmflood", False), ("sen1floods11", True)):
            with self.assertRaises(ValueError):
                get_loaders(dataset, self.root, 1, 0, cross, augmentation_enabled=True)
        with self.assertRaises(ValueError):
            Sen1Floods11Dataset(self.root, input_mode="s1_fixed", augmentation_enabled=True)

    def test_seed_and_checkpoint_rng_reproduce_sequence(self):
        dataset = Sen1Floods11Dataset(self.root, augmentation_enabled=True)
        set_seed(42)
        state = capture_rng_state()
        first = [dataset[0] for _ in range(8)]
        restore_rng_state(state)
        resumed = [dataset[0] for _ in range(8)]
        set_seed(42)
        repeated = [dataset[0] for _ in range(8)]
        for a, b, c in zip(first, resumed, repeated):
            self.assert_sample_equal(a, b)
            self.assert_sample_equal(a, c)
        self.assertTrue(any(not torch.equal(first[0]["s2"], item["s2"]) for item in first[1:]))

    def test_config_cli_default_and_overrides(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/training.yaml"
        argv = ["train.py", "--dataset", "sen1floods11", "--root", str(self.root),
                "--config", str(config_path), "--batch_size", "1"]
        for flags, expected in (([], False), (["--augmentation"], True), (["--no-augmentation"], False)):
            with patch.object(sys, "argv", argv + flags):
                args, _ = parse_args("unet")
                self.assertIs(args.augmentation, expected)
        import yaml
        config = yaml.safe_load(config_path.read_text())
        config["augmentation"]["enabled"] = True
        custom = self.root / "training.yaml"
        custom.write_text(yaml.safe_dump(config))
        with patch.object(sys, "argv", argv + ["--config", str(custom)]):
            self.assertTrue(parse_args("unet")[0].augmentation)
        with patch.object(sys, "argv", argv + ["--config", str(custom), "--no-augmentation"]):
            self.assertFalse(parse_args("unet")[0].augmentation)

    def test_legacy_resume_and_policy_mismatch(self):
        checkpoint = dict.fromkeys((
            "model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
            "current_learning_rate", "best_validation_iou", "best_epoch", "rng_state",
        ))
        checkpoint.update(checkpoint_type="last_training_state", model_name="unet",
                          dataset_name="sen1floods11", completed_epoch=0,
                          training_history=[], effective_run_config={"epochs": 50})
        disabled = {"epochs": 50, "augmentation": {"enabled": False}}
        enabled = {"epochs": 50, "augmentation": {"enabled": True}}
        validate_resume_checkpoint(checkpoint, "unet", "sen1floods11", disabled)
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            validate_resume_checkpoint(checkpoint, "unet", "sen1floods11", enabled)
        checkpoint["effective_run_config"] = enabled
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            validate_resume_checkpoint(checkpoint, "unet", "sen1floods11", disabled)

    def test_augmented_run_refuses_existing_output(self):
        argv = ["train.py", "--dataset", "sen1floods11", "--root", str(self.root),
                "--augmentation", "--batch_size", "1"]
        with patch.object(sys, "argv", argv), \
             patch("training.segmentation_trainer.get_loaders", return_value=(None, None, None)), \
             patch("training.segmentation_trainer.build_model", return_value=torch.nn.Conv2d(15, 1, 1)), \
             patch.object(Path, "exists", return_value=True), \
             patch.object(Path, "iterdir", return_value=iter([Path("frozen_checkpoint.pt")])), \
             patch.object(Path, "mkdir") as mkdir:
            with self.assertRaisesRegex(FileExistsError, "Choose a new --run_name"):
                train("unet")
            mkdir.assert_not_called()


if __name__ == "__main__":
    unittest.main()
