"""Verify the public aggregate table without imagery or ML packages."""

import csv
from itertools import product
from pathlib import Path
import unittest

from evaluation.metric_core import metrics_from_confusion


class PublishedMetricsTests(unittest.TestCase):
    def test_native_test_table(self):
        path = Path(__file__).resolve().parents[1] / "results/metrics/native_test.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = set(product(
            ("sen1floods11", "sturmflood"),
            ("unet", "swin_unet", "ultralight_vm_unet"),
            (f"E{i}" for i in range(7)),
        ))
        self.assertEqual(len(rows), len(expected))
        for row in rows:
            key = row["dataset"], row["model"], row["experiment_code"]
            with self.subTest(key=key):
                self.assertIn(key, expected)
                expected.remove(key)
                counts = {k: int(row[k]) for k in ("tp", "tn", "fp", "fn")}
                self.assertGreaterEqual(min(counts.values()), 0)
                for name, value in metrics_from_confusion(**counts).items():
                    self.assertAlmostEqual(float(row[name]), value, places=12)
        self.assertFalse(expected)
