"""Swin-Unet for binary semantic segmentation.

This implementation follows the hierarchical encoder/decoder design of
Cao et al., "Swin-Unet: Unet-like Pure Transformer for Medical Image
Segmentation" (2021).  Feature maps are represented as channels-last patch
tokens inside the transformer and converted to NCHW only for the final head.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, c)


def _window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep_prob) * random_tensor.floor()


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class WindowAttention(nn.Module):
    """Window multi-head self-attention with relative position bias."""

    def __init__(self, dim: int, window_size: int, num_heads: int,
                 qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        table_size = (2 * window_size - 1) ** 2
        self.relative_position_bias_table = nn.Parameter(torch.zeros(table_size, num_heads))
        coords = torch.stack(torch.meshgrid(
            torch.arange(window_size), torch.arange(window_size), indexing="ij"
        ))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1), persistent=False)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def _relative_position_index(self, window_size: int, device: torch.device) -> torch.Tensor:
        if window_size == self.window_size:
            return self.relative_position_index
        coords = torch.stack(torch.meshgrid(
            torch.arange(window_size, device=device),
            torch.arange(window_size, device=device), indexing="ij"
        ))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        return relative_coords.sum(-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None,
                window_size: int | None = None) -> torch.Tensor:
        window_size = self.window_size if window_size is None else window_size
        b_windows, n, c = x.shape
        qkv = self.qkv(x).reshape(b_windows, n, 3, self.num_heads, c // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_index = self._relative_position_index(window_size, x.device)
        bias = self.relative_position_bias_table[
            relative_position_index.reshape(-1)
        ].view(n, n, self.num_heads).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            num_windows = mask.shape[0]
            attn = attn.view(b_windows // num_windows, num_windows, self.num_heads, n, n)
            attn = attn + mask.unsqueeze(0).unsqueeze(2)
            attn = attn.view(-1, self.num_heads, n, n)
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(b_windows, n, c)
        return self.proj_drop(self.proj(x))


class SwinTransformerBlock(nn.Module):
    """A W-MSA block (shift=0) or SW-MSA block (shift=window_size//2)."""

    def __init__(self, dim: int, num_heads: int, window_size: int = 7,
                 shift_size: int = 0, mlp_ratio: float = 4.0,
                 drop: float = 0.0, attn_drop: float = 0.0,
                 drop_path: float = 0.0) -> None:
        super().__init__()
        if not 0 <= shift_size < window_size:
            raise ValueError("shift_size must be in [0, window_size)")
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads, True, attn_drop, drop)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop)

    def _attention_mask(self, hp: int, wp: int, device: torch.device,
                        window_size: int, shift_size: int) -> torch.Tensor | None:
        if shift_size == 0:
            return None
        mask = torch.zeros((1, hp, wp, 1), device=device)
        h_slices = (slice(0, -window_size),
                    slice(-window_size, -shift_size), slice(-shift_size, None))
        w_slices = (slice(0, -window_size),
                    slice(-window_size, -shift_size), slice(-shift_size, None))
        count = 0
        for h_slice in h_slices:
            for w_slice in w_slices:
                mask[:, h_slice, w_slice, :] = count
                count += 1
        mask_windows = _window_partition(mask, window_size).squeeze(-1)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        if h <= self.window_size or w <= self.window_size:
            window_size = min(h, w)
            shift_size = 0
        else:
            window_size = self.window_size
            shift_size = self.shift_size
        shortcut = x
        x = self.norm1(x)
        pad_h = (window_size - h % window_size) % window_size
        pad_w = (window_size - w % window_size) % window_size
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        hp, wp = h + pad_h, w + pad_w
        if shift_size:
            x = torch.roll(x, shifts=(-shift_size, -shift_size), dims=(1, 2))
        windows = _window_partition(x, window_size)
        windows = self.attn(
            windows,
            self._attention_mask(hp, wp, x.device, window_size, shift_size),
            window_size,
        )
        x = _window_reverse(windows, window_size, hp, wp)
        if shift_size:
            x = torch.roll(x, shifts=(shift_size, shift_size), dims=(1, 2))
        x = x[:, :h, :w, :].contiguous()
        x = shortcut + self.drop_path(x)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class SwinStage(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int,
                 mlp_ratio: float, drop: float, attn_drop: float,
                 drop_paths: Sequence[float]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim, num_heads, window_size,
                shift_size=0 if index % 2 == 0 else window_size // 2,
                mlp_ratio=mlp_ratio, drop=drop, attn_drop=attn_drop,
                drop_path=drop_paths[index],
            ) for index in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 4) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        h, w = x.shape[-2:]
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        return self.norm(self.proj(x).permute(0, 2, 3, 1)), (h, w)


class PatchMerging(nn.Module):
    """2x downsampling by concatenating neighbouring patch tokens."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h, w, _ = x.shape
        if h % 2 or w % 2:
            x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
        x = torch.cat((x[:, 0::2, 0::2], x[:, 1::2, 0::2],
                       x[:, 0::2, 1::2], x[:, 1::2, 1::2]), dim=-1)
        return self.reduction(self.norm(x))


class PatchExpanding(nn.Module):
    """Learned 2x token upsampling used in the Swin-Unet decoder."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(dim // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        x = self.expand(x).view(b, h, w, 2, 2, c // 2)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, 2 * h, 2 * w, c // 2)
        return self.norm(x)


class FinalPatchExpanding(nn.Module):
    def __init__(self, dim: int, scale: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.scale = scale
        self.expand = nn.Linear(dim, scale * scale * dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        s = self.scale
        x = self.expand(x).view(b, h, w, s, s, c)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h * s, w * s, c)
        return self.norm(x)


class SwinUNet(nn.Module):
    """Hierarchical Swin-Unet producing unnormalised segmentation logits."""

    def __init__(self, in_channels: int, out_channels: int = 1,
                 base_dim: int = 96, window_size: int = 7,
                 patch_size: int = 4, depths: Sequence[int] = (2, 2, 6, 2),
                 num_heads: Sequence[int] = (3, 6, 12, 24),
                 mlp_ratio: float = 4.0, drop_rate: float = 0.0,
                 attn_drop_rate: float = 0.0, drop_path_rate: float = 0.1) -> None:
        super().__init__()
        if len(depths) != 4 or len(num_heads) != 4:
            raise ValueError("depths and num_heads must each define four stages")
        if patch_size != 4:
            raise ValueError("Swin-Unet final expansion requires patch_size=4")
        self.patch_embed = PatchEmbed(in_channels, base_dim, patch_size)
        self.pos_drop = nn.Dropout(drop_rate)

        total_depth = sum(depths) + sum(depths[:-1])
        rates = torch.linspace(0, drop_path_rate, total_depth).tolist()
        cursor = 0
        self.encoder = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for stage_index, depth in enumerate(depths):
            dim = base_dim * (2 ** stage_index)
            self.encoder.append(SwinStage(dim, depth, num_heads[stage_index], window_size,
                                          mlp_ratio, drop_rate, attn_drop_rate,
                                          rates[cursor:cursor + depth]))
            cursor += depth
            if stage_index < 3:
                self.downsamples.append(PatchMerging(dim))

        self.upsamples = nn.ModuleList()
        self.skip_fusions = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for stage_index in range(2, -1, -1):
            in_dim = base_dim * (2 ** (stage_index + 1))
            dim = base_dim * (2 ** stage_index)
            depth = depths[stage_index]
            self.upsamples.append(PatchExpanding(in_dim))
            self.skip_fusions.append(nn.Linear(2 * dim, dim, bias=False))
            self.decoder.append(SwinStage(dim, depth, num_heads[stage_index], window_size,
                                          mlp_ratio, drop_rate, attn_drop_rate,
                                          rates[cursor:cursor + depth]))
            cursor += depth

        self.norm = nn.LayerNorm(base_dim)
        self.final_expand = FinalPatchExpanding(base_dim, patch_size)
        self.segmentation_head = nn.Conv2d(base_dim, out_channels, kernel_size=1, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, input_size = self.patch_embed(x)
        x = self.pos_drop(x)
        skips = []
        for stage_index, stage in enumerate(self.encoder):
            x = stage(x)
            if stage_index < 3:
                skips.append(x)
                x = self.downsamples[stage_index](x)

        for decoder_index, (upsample, fusion, stage) in enumerate(zip(
                self.upsamples, self.skip_fusions, self.decoder)):
            x = upsample(x)
            skip = skips[-1 - decoder_index]
            if x.shape[1:3] != skip.shape[1:3]:
                x = x[:, :skip.shape[1], :skip.shape[2], :]
            x = fusion(torch.cat((x, skip), dim=-1))
            x = stage(x)

        x = self.final_expand(self.norm(x)).permute(0, 3, 1, 2).contiguous()
        x = self.segmentation_head(x)
        return x[:, :, :input_size[0], :input_size[1]]


Swin_U_Net = SwinUNet


__all__ = ["SwinUNet", "Swin_U_Net"]
