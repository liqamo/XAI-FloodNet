"""DEM ablation contracts using real GeoTIFF fixtures, without training."""
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
import torch

from dataloaders.dem_normalization import prepare_statistics, read_aligned_dem
from dataloaders.sen1floods11_dataset import Sen1Floods11Dataset
from evaluate import construct_model_input, create_evaluation_dataset, load_checkpoint
from training.segmentation_trainer import build_model, get_loaders, parse_args, validate_resume_checkpoint, run_epoch
from losses.segmentation_loss import CombinedLoss


class DEMInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stats_path = self.root / "dem_normalization.json"
        (self.root / "normalization.json").write_text(json.dumps({
            "means": {"S2L1C": [2]*13, "S1GRD": [3]*2},
            "stds": {"S2L1C": [2]*13, "S1GRD": [4]*2}}))
        self.grid = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
        self.label = (self.grid % 3 - 1).astype(np.int16)
        for split, offset in (("train", 0), ("validation", 1000), ("test", 2000)):
            tile = self.root / split / "tile"
            tile.mkdir(parents=True)
            for name, values in (("sentinel1", np.repeat(self.grid, 2, 0)),
                                 ("sentinel2", np.repeat(self.grid, 13, 0)),
                                 ("label", self.label), ("dem", self.grid + offset)):
                self.write(tile / f"{name}.tif", values)

    def write(self, path, values, nodata=None, transform=None):
        with rasterio.open(path, "w", driver="GTiff", height=values.shape[1], width=values.shape[2],
                           count=values.shape[0], dtype=values.dtype, crs="EPSG:4326",
                           transform=transform or from_origin(10, 20, 0.01, 0.01), nodata=nodata) as dst:
            dst.write(values)

    def prepare(self):
        return prepare_statistics(self.root, self.stats_path)

    def test_default_is_identical_and_15_channels(self):
        a = Sen1Floods11Dataset(self.root)[0]
        with patch("dataloaders.dem_normalization.load_statistics", side_effect=AssertionError):
            b = Sen1Floods11Dataset(self.root, dem_input_enabled=False)[0]
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            if isinstance(a[key], torch.Tensor):
                self.assertTrue(torch.equal(a[key], b[key]))
        self.assertNotIn("image", a)
        image = construct_model_input("sen1floods11", {k: v[None] if isinstance(v, torch.Tensor) else v for k,v in a.items()})
        self.assertEqual(image.shape[1], 15)
        self.assertTrue(torch.equal(a["s2"], torch.from_numpy(np.repeat((self.grid-2)/2,13,0))))
        self.assertTrue(torch.equal(a["s1"], torch.from_numpy(np.repeat((self.grid-3)/4,2,0))))
        self.assertFalse(self.stats_path.exists())

    def test_training_statistics_reused_for_all_splits(self):
        loaders = get_loaders("sen1floods11", self.root, 1, 0, dem_input_enabled=True)
        stats = loaders[0].dataset.dem_normalization
        self.assertEqual(stats["mean"], 7.5)
        self.assertAlmostEqual(stats["std"], float(self.grid.astype(np.float64).std()))
        self.assertEqual(stats["valid_pixel_count"], 16)
        self.assertEqual(stats["source_split"], "train")
        before = self.stats_path.read_bytes()
        with patch("dataloaders.dem_normalization.prepare_statistics", side_effect=AssertionError):
            for split, offset in (("validation", 1000), ("test", 2000)):
                ds = create_evaluation_dataset("sen1floods11", self.root, split, True)
                sample = ds[0]
                self.assertEqual(sample["image"].shape, (16,4,4))
                expected = (self.grid.astype(np.float64)+offset-stats["mean"])/stats["std"]
                np.testing.assert_allclose(sample["image"][-1:].numpy(), expected, rtol=1e-6)
                self.assertEqual(ds.dem_normalization, stats)
        with patch("dataloaders.dem_normalization.read_aligned_dem", side_effect=AssertionError):
            self.assertEqual(self.prepare(), stats)
        self.assertEqual(before, self.stats_path.read_bytes())

    def test_evaluation_missing_stats_never_computes(self):
        for split in ("validation", "test"):
            with self.assertRaises(FileNotFoundError):
                Sen1Floods11Dataset(self.root, split, dem_input_enabled=True)
        self.assertFalse(self.stats_path.exists())

    def test_all_four_loader_combinations(self):
        for augmentation, dem in itertools.product((False, True), repeat=2):
            loaders = get_loaders("sen1floods11", self.root, 1, 0,
                                  augmentation_enabled=augmentation, dem_input_enabled=dem)
            for index, loader in enumerate(loaders):
                self.assertEqual(loader.dataset.augmentation_enabled, augmentation and index == 0)
                image = construct_model_input("sen1floods11", next(iter(loader)))
                self.assertEqual(image.shape[1], 16 if dem else 15)

    def test_bad_statistics_fail_closed(self):
        self.write(self.root/"train/tile/dem.tif", np.ones_like(self.grid))
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.stats_path.exists())
        self.write(self.root/"train/tile/dem.tif", self.grid)
        stats = self.prepare()
        stats["source_split"] = "test"
        self.stats_path.write_text(json.dumps(stats))
        with self.assertRaises(ValueError):
            Sen1Floods11Dataset(self.root, "test", dem_input_enabled=True)

    def test_evaluation_checkpoint_dem_mode_checks(self):
        path = self.root / "checkpoint.pt"
        model = torch.nn.Conv2d(16, 1, 1)
        payload = dict(model_name="unet", dataset_name="sen1floods11", input_channels=16,
                       model_state_dict=model.state_dict(), effective_run_config={
                           "dem_input": {"enabled": True, "normalization": self.prepare()}})
        torch.save(payload, path)
        with patch("evaluate.build_model", return_value=model):
            load_checkpoint(path, "unet", "sen1floods11", torch.device("cpu"), True)
            with self.assertRaisesRegex(ValueError, "DEM input mismatch"):
                load_checkpoint(path, "unet", "sen1floods11", torch.device("cpu"))
        payload.pop("effective_run_config")
        payload["input_channels"] = 15
        torch.save(payload, path)
        with self.assertRaisesRegex(ValueError, "DEM input mismatch"):
            load_checkpoint(path, "unet", "sen1floods11", torch.device("cpu"), True)

    def test_invalid_values_excluded_and_filled_with_normalized_zero(self):
        values = self.grid.copy()
        values.ravel()[:4] = [np.nan, np.inf, -np.inf, -9999]
        self.write(self.root/"train/tile/dem.tif", values, nodata=-9999)
        stats = self.prepare()
        self.assertEqual(stats["valid_pixel_count"],12)
        self.assertEqual(stats["mean"],9.5)
        ds = Sen1Floods11Dataset(self.root, dem_input_enabled=True)
        sample = ds[0]
        self.assertTrue(torch.isfinite(sample["image"]).all())
        self.assertTrue(torch.equal(sample["image"][-1].flatten()[:4], torch.zeros(4)))
        class CheckInput(torch.nn.Module):
            def forward(self, x):
                assert x.shape[1] == 16 and torch.isfinite(x).all()
                return x[:, :1] * 0
        batch = {k: v[None] if isinstance(v,torch.Tensor) else v for k,v in sample.items()}
        run_epoch(CheckInput(), [batch], CombinedLoss(), "cpu")

    def test_alignment_rejects_shift_crs_and_shape(self):
        tile = self.root/"train/tile"
        read_aligned_dem(tile)
        for values, transform in ((self.grid, from_origin(10.01,20,.01,.01)),
                                  (self.grid[:,:,:3], None)):
            self.write(tile/"dem.tif", values, transform=transform)
            with self.assertRaisesRegex(ValueError,"aligned"):
                read_aligned_dem(tile)
        self.write(tile/"dem.tif",self.grid)
        with rasterio.open(tile/"dem.tif","r+") as dst:
            dst.crs = "EPSG:3857"
        with self.assertRaisesRegex(ValueError,"aligned"):
            read_aligned_dem(tile)

    def test_all_spatial_transforms_share_dem_and_preserve_labels(self):
        self.prepare()
        base = Sen1Floods11Dataset(self.root,dem_input_enabled=True)[0]
        ds = Sen1Floods11Dataset(self.root,augmentation_enabled=True,dem_input_enabled=True)
        for horizontal,vertical,k in itertools.product((False,True),(False,True),range(4)):
            expected = base["image"]
            label = torch.from_numpy(self.label.copy())
            for axis,enabled in ((-1,horizontal),(-2,vertical)):
                if enabled:
                    expected=expected.flip((axis,)); label=label.flip((axis,))
            expected=expected.rot90(k,(-2,-1)); label=label.rot90(k,(-2,-1))
            with patch("torch.rand",side_effect=[torch.tensor(.1 if horizontal else .9),torch.tensor(.1 if vertical else .9)]), patch("torch.randint",return_value=torch.tensor(k)):
                sample=ds[0]
            self.assertTrue(torch.equal(sample["image"],expected))
            restored=torch.where(sample["valid_mask"].bool(),sample["mask"],-1)
            self.assertTrue(torch.equal(restored,label))
            self.assertEqual(set(restored.unique().tolist()),{-1,0,1})
        for split in ("validation","test"):
            with patch.object(ds,"_augment",side_effect=AssertionError):
                self.assertFalse(Sen1Floods11Dataset(self.root,split,augmentation_enabled=True,dem_input_enabled=True).augmentation_enabled)

    def test_excluded_contracts_and_cli(self):
        for name,cross in (("sturmflood",False),("sen1floods11",True)):
            with self.assertRaises(ValueError):
                get_loaders(name,self.root,1,0,cross,dem_input_enabled=True)
        with self.assertRaises(ValueError):
            Sen1Floods11Dataset(self.root,input_mode="s1_fixed",dem_input_enabled=True)
        fixed=Sen1Floods11Dataset(self.root,input_mode="s1_fixed")[0]
        self.assertEqual(fixed["image"].shape[0],2)
        torch.testing.assert_close(fixed["image"],torch.from_numpy(np.repeat((self.grid+30)/40,2,0)))
        argv=["train.py","--dataset","sen1floods11","--root",str(self.root)]
        for flags,expected in (([],False),(["--dem_input"],True),(["--no-dem_input"],False)):
            with patch.object(sys,"argv",argv+flags):
                args,_=parse_args("unet")
                self.assertEqual(args.dem_input,expected)
                self.assertFalse(args.augmentation)

    def test_resume_legacy_and_normalization_mismatch(self):
        checkpoint=dict.fromkeys(("model_state_dict","optimizer_state_dict","scheduler_state_dict",
                                 "current_learning_rate","best_validation_iou","best_epoch","rng_state"))
        checkpoint.update(checkpoint_type="last_training_state",model_name="unet",dataset_name="sen1floods11",
                          completed_epoch=0,training_history=[],effective_run_config={"input_channels":15})
        off={"input_channels":15,"dem_input":{"enabled":False}}
        on={"input_channels":16,"dem_input":{"enabled":True,"normalization":self.prepare()}}
        validate_resume_checkpoint(checkpoint,"unet","sen1floods11",off)
        with self.assertRaises(ValueError):
            validate_resume_checkpoint(checkpoint,"unet","sen1floods11",on)
        checkpoint["effective_run_config"]=on
        validate_resume_checkpoint(checkpoint,"unet","sen1floods11",on)
        for incompatible in (off,{**on,"dem_input":{"enabled":True,"normalization":{}}}):
            with self.assertRaises(ValueError):
                validate_resume_checkpoint(checkpoint,"unet","sen1floods11",incompatible)

    def test_models_accept_16_channels(self):
        torch.set_num_threads(2)
        for name in ("unet","swin_unet","ultralight_vm_unet"):
            with self.subTest(model=name):
                device="cuda" if name=="ultralight_vm_unet" else "cpu"
                if device == "cuda" and (not torch.cuda.is_available() or not find_spec("mamba_ssm")):
                    self.skipTest("UltraLight requires CUDA and Mamba")
                model = build_model(name, 16).eval().to(device)
                with torch.no_grad():
                    output=model(torch.zeros(1,16,64,64,device=device))
                self.assertEqual(output.shape,(1,1,64,64))
                self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
