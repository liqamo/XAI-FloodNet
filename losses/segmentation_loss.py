from __future__ import annotations

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Masked Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        probabilities = torch.sigmoid(logits)

        probabilities = probabilities.reshape(probabilities.shape[0], -1)
        targets = targets.float().reshape(targets.shape[0], -1)

        if valid_mask is None:
            valid_mask = torch.ones_like(targets)
        else:
            valid_mask = valid_mask.float().reshape(
                valid_mask.shape[0], -1
            )

        probabilities = probabilities * valid_mask
        targets = targets * valid_mask

        intersection = (probabilities * targets).sum(dim=1)

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            probabilities.sum(dim=1)
            + targets.sum(dim=1)
            + self.smooth
        )

        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Binary Cross-Entropy + Dice Loss.

    Invalid/ignored pixels are excluded using valid_mask.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
    ) -> None:
        super().__init__()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

        self.dice = DiceLoss()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        targets = targets.float()

        if valid_mask is None:
            valid_mask = torch.ones_like(targets)
        else:
            valid_mask = valid_mask.float()

        # BCE is calculated per pixel so ignored pixels can be removed.
        bce_per_pixel = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
        )

        bce_loss = (
            (bce_per_pixel * valid_mask).sum()
            / valid_mask.sum().clamp_min(1.0)
        )

        dice_loss = self.dice(
            logits,
            targets,
            valid_mask,
        )

        return (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )
