# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""DySample dynamic point-sampling upsampler (Liu et al., ICCV 2023)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DySample(nn.Module):
    """Content-aware dynamic upsampling via point sampling (`lp` style with optional dynamic scope factor)."""

    def __init__(self, in_channels: int, scale: int = 2, groups: int = 4, dyscope: bool = True):
        """Initialize DySample with linear offset (and optional scope) projections."""
        super().__init__()
        assert in_channels % groups == 0, f"in_channels ({in_channels}) must be divisible by groups ({groups})"
        self.scale = scale
        self.groups = groups
        self.dyscope = dyscope

        out_channels = 2 * groups * scale**2
        self.offset = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

        if dyscope:
            self.scope = nn.Conv2d(in_channels, out_channels, kernel_size=1)
            nn.init.zeros_(self.scope.weight)
            nn.init.zeros_(self.scope.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample feature map `x` of shape (B, C, H, W) to (B, C, scale*H, scale*W)."""
        b, c, h, w = x.shape
        sh, sw = h * self.scale, w * self.scale

        factor = self.scope(x).sigmoid() * 0.5 if self.dyscope else 0.25
        offset = F.pixel_shuffle(self.offset(x) * factor, self.scale)
        offset = offset.reshape(b * self.groups, 2, sh, sw).permute(0, 2, 3, 1)

        # Base coordinates matching F.grid_sample(..., align_corners=False) so zero-offset equals bilinear
        u_w = 2.0 * (torch.arange(sw, device=x.device, dtype=x.dtype) + 0.5) / sw - 1.0
        u_h = 2.0 * (torch.arange(sh, device=x.device, dtype=x.dtype) + 0.5) / sh - 1.0
        grid_y, grid_x = torch.meshgrid(u_h, u_w, indexing="ij")
        base_grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)

        scale_xy = offset.new_tensor([2.0 / w, 2.0 / h]).view(1, 1, 1, 2)
        coords = (base_grid + offset * scale_xy).to(x.dtype)

        # Use contiguous().reshape(...) instead of view() so CUDA channels_last (NHWC) tensors stay safe
        x_grouped = x.contiguous().reshape(b * self.groups, c // self.groups, h, w)
        out = F.grid_sample(x_grouped, coords, mode="bilinear", padding_mode="border", align_corners=False)
        return out.reshape(b, c, sh, sw)
