"""Shared heat-flux cGAN architecture and losses; no analysis-run dependency.

Parameter names and operations match the historical IR->HF implementation.
The direct low-case trainer subclasses Generator only to replace sigmoid with identity.
"""
from __future__ import annotations

from pathlib import Path
import re

from defense_paths import data_path
import torch
from torch import nn
import torch.nn.functional as F

KAERI_ROOT = data_path("kaeri")


def index_from_name(path: Path) -> int | None:
    match = re.search(r"_(\d+)\.csv$", path.name)
    return int(match.group(1)) if match else None


def indexed_csvs(directory: Path, token: str) -> dict[int, Path]:
    out = {}
    for path in directory.glob(f"*_{token}_*.csv"):
        index = index_from_name(path)
        if index is not None:
            out[index] = path
    return out


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(4, out_ch), nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GroupNorm(4, out_ch), nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Generator(nn.Module):
    def __init__(self, in_ch: int = 1, base: int = 16):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.mid = ConvBlock(base * 4, base * 4)
        self.dec3 = ConvBlock(base * 8, base * 2)
        self.dec2 = ConvBlock(base * 4, base)
        self.dec1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        mid = self.mid(F.avg_pool2d(e3, 2))
        u3 = F.interpolate(mid, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return torch.sigmoid(self.out(d1))


class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch: int = 2, base: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base, base * 2, 4, stride=2, padding=1), nn.GroupNorm(4, base * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1), nn.GroupNorm(4, base * 4),
            nn.LeakyReLU(0.2, inplace=True), nn.Conv2d(base * 4, 1, 3, padding=1),
        )

    def forward(self, condition: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([condition, target], dim=1))


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pdx = pred[..., :, 1:] - pred[..., :, :-1]
    tdx = target[..., :, 1:] - target[..., :, :-1]
    pdy = pred[..., 1:, :] - pred[..., :-1, :]
    tdy = target[..., 1:, :] - target[..., :-1, :]
    return F.l1_loss(pdx, tdx) + F.l1_loss(pdy, tdy)
