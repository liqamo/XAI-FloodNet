from __future__ import annotations

import torch
from torch import nn


class FixedROIMeanLogitWrapper(nn.Module):
    """Reduce raw binary-segmentation logits to a fixed-ROI mean per sample."""

    def __init__(self, model: nn.Module, roi: torch.Tensor) -> None:
        super().__init__()
        if roi.dtype is not torch.bool:
            raise TypeError(f"ROI must be boolean, found {roi.dtype}")
        if roi.ndim == 2:
            roi = roi.unsqueeze(0)
        if roi.ndim != 3 or roi.shape[0] != 1:
            raise ValueError(f"ROI must have shape [H,W] or [1,H,W], found {tuple(roi.shape)}")
        if not bool(roi.any().item()):
            raise ValueError("ROI must contain at least one pixel")

        self.model = model
        self.register_buffer("roi", roi.detach().clone(), persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        logits = self.model(inputs)
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError(
                "Model output must have shape [B,1,H,W], "
                f"found {tuple(logits.shape)}"
            )
        if logits.shape[-2:] != self.roi.shape[-2:]:
            raise ValueError(
                f"ROI shape {tuple(self.roi.shape[-2:])} does not match "
                f"model output {tuple(logits.shape[-2:])}"
            )
        if not bool(torch.isfinite(logits).all().item()):
            raise ValueError("Model output contains non-finite values")

        roi = self.roi.unsqueeze(0).expand(logits.shape[0], -1, -1, -1)
        output = (logits * roi).sum(dim=(1, 2, 3), keepdim=False)
        output = (output / self.roi.sum()).unsqueeze(1)
        if output.shape != (inputs.shape[0], 1):
            raise RuntimeError(f"Scalar wrapper returned unexpected shape {tuple(output.shape)}")
        if not bool(torch.isfinite(output).all().item()):
            raise ValueError("Scalar wrapper output contains non-finite values")
        return output
