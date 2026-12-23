from __future__ import annotations

import torch

from evaluation.metric_core import metrics_from_confusion


def confusion_counts(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    threshold: float = 0.5,
) -> dict[str, int]:
    """Return binary confusion counts over valid pixels."""
    predictions = torch.sigmoid(logits) >= threshold
    targets = targets >= 0.5
    valid = torch.ones_like(targets, dtype=torch.bool) if valid_mask is None else valid_mask > 0

    return {
        "tp": int((predictions & targets & valid).sum().item()),
        "tn": int((~predictions & ~targets & valid).sum().item()),
        "fp": int((predictions & ~targets & valid).sum().item()),
        "fn": int((~predictions & targets & valid).sum().item()),
    }


def segmentation_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """
    Calculate binary segmentation metrics for one tensor collection.

    For dataset-level metrics, accumulate ``confusion_counts`` across
    batches and call ``metrics_from_confusion`` once.

    logits:
        Model output with shape [B, 1, H, W].

    targets:
        Binary flood mask with shape [B, 1, H, W].

    valid_mask:
        1 = valid pixel
        0 = ignore pixel
    """

    counts = confusion_counts(logits, targets, valid_mask, threshold)
    return metrics_from_confusion(**counts)
