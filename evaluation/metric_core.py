"""Dependency-free metric calculation shared by evaluation and calibration."""

from __future__ import annotations


def metrics_from_confusion(tp: int, tn: int, fp: int, fn: int) -> dict[str, float | int]:
    """Calculate segmentation metrics from globally accumulated counts."""
    def safe_divide(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator else 0.0

    flood_iou = safe_divide(tp, tp + fp + fn)
    background_iou = safe_divide(tn, tn + fp + fn)
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2.0 * precision * recall, precision + recall)
    return {
        "iou": flood_iou,
        "background_iou": background_iou,
        "miou": (flood_iou + background_iou) / 2.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }
