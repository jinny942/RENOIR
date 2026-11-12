from __future__ import annotations

import torch
import torch.nn as nn


class K12UNetConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = max(1, min(8, int(out_channels) // 8))
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class K12UNetBackboneNet(nn.Module):
    """K12/Case7-style encoder-decoder U-Net used as a direct phi predictor."""

    def __init__(self, *, in_channels: int = 2, width: int = 16, out_channels: int = 1, num_blocks: int = 4):
        super().__init__()
        del num_blocks
        b = int(width)
        self.enc1 = K12UNetConvBlock(in_channels, b)
        self.enc2 = K12UNetConvBlock(b, b * 2)
        self.enc3 = K12UNetConvBlock(b * 2, b * 4)
        self.bottleneck = K12UNetConvBlock(b * 4, b * 8)
        self.up3 = K12UNetConvBlock(b * 8 + b * 4, b * 4)
        self.up2 = K12UNetConvBlock(b * 4 + b * 2, b * 2)
        self.up1 = K12UNetConvBlock(b * 2 + b, b)
        self.head = nn.Conv2d(b, int(out_channels), kernel_size=1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        bottleneck = self.bottleneck(self.pool(e3))
        u3 = torch.nn.functional.interpolate(bottleneck, size=e3.shape[-2:], mode="nearest")
        u3 = self.up3(torch.cat([u3, e3], dim=1))
        u2 = torch.nn.functional.interpolate(u3, size=e2.shape[-2:], mode="nearest")
        u2 = self.up2(torch.cat([u2, e2], dim=1))
        u1 = torch.nn.functional.interpolate(u2, size=e1.shape[-2:], mode="nearest")
        u1 = self.up1(torch.cat([u1, e1], dim=1))
        return self.head(u1)


class RHSBackboneBlock(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.act2 = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.act1(self.conv1(x))
        x = self.act2(self.conv2(x))
        return residual + x


class RHSBackboneNet(nn.Module):
    def __init__(self, *, in_channels: int = 2, width: int = 64, out_channels: int = 2, num_blocks: int = 4):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, width, kernel_size=3, stride=1, padding=1)
        self.stem_act = nn.GELU()
        self.blocks = nn.Sequential(*[RHSBackboneBlock(width) for _ in range(num_blocks)])
        self.head = nn.Conv2d(width, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_act(self.stem(x))
        x = self.blocks(x)
        return self.head(x)


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        scale = 1.0 / float(self.in_channels * self.out_channels)
        self.weights_pos = nn.Parameter(
            scale * torch.randn(self.in_channels, self.out_channels, self.modes1, self.modes2, dtype=torch.cfloat)
        )
        self.weights_neg = nn.Parameter(
            scale * torch.randn(self.in_channels, self.out_channels, self.modes1, self.modes2, dtype=torch.cfloat)
        )

    def compl_mul2d(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", x, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        modes1 = min(self.modes1, height)
        modes2 = min(self.modes2, width // 2 + 1)
        out_ft[:, :, :modes1, :modes2] = self.compl_mul2d(
            x_ft[:, :, :modes1, :modes2], self.weights_pos[:, :, :modes1, :modes2]
        )
        out_ft[:, :, -modes1:, :modes2] = self.compl_mul2d(
            x_ft[:, :, -modes1:, :modes2], self.weights_neg[:, :, :modes1, :modes2]
        )
        return torch.fft.irfft2(out_ft, s=(height, width), norm="ortho")


class FNOResidualBlock(nn.Module):
    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes1, modes2)
        self.pointwise = nn.Conv2d(width, width, kernel_size=1)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.spectral(x) + self.pointwise(x)
        y = self.activation(y)
        return x + y


class FNOBackboneNet(nn.Module):
    def __init__(
        self,
        modes1: int,
        modes2: int,
        *,
        in_channels: int = 2,
        width: int = 64,
        out_channels: int = 2,
        num_blocks: int = 4,
    ):
        super().__init__()
        self.lift = nn.Conv2d(in_channels, width, kernel_size=1, stride=1, padding=0)
        self.blocks = nn.Sequential(*[FNOResidualBlock(width, modes1, modes2) for _ in range(num_blocks)])
        self.project = nn.Conv2d(width, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        x = self.blocks(x)
        return self.project(x)


class MLP(nn.Module):
    def __init__(self, dims: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        for idx in range(len(dims) - 1):
            layers.append(nn.Linear(dims[idx], dims[idx + 1]))
            if idx < len(dims) - 2:
                layers.append(nn.GELU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepONetBackboneNet(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int = 2,
        width: int = 64,
        out_channels: int = 2,
        num_blocks: int = 4,
        basis_dim: int = 64,
        branch_hidden_dim: int = 128,
        trunk_hidden_dim: int = 128,
        trunk_depth: int = 3,
    ):
        super().__init__()
        self.basis_dim = int(basis_dim)
        self.out_channels = int(out_channels)
        self.stem = nn.Conv2d(in_channels, width, kernel_size=3, stride=1, padding=1)
        self.stem_act = nn.GELU()
        self.blocks = nn.Sequential(*[RHSBackboneBlock(width) for _ in range(num_blocks)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.branch_head = MLP([width, branch_hidden_dim, branch_hidden_dim, self.out_channels * self.basis_dim])

        trunk_dims = [2] + [trunk_hidden_dim] * max(trunk_depth - 1, 1) + [self.basis_dim]
        self.trunk = MLP(trunk_dims)
        self.register_buffer("_coord_cache", torch.empty(0), persistent=False)
        self._coord_cache_shape: tuple[int, int] | None = None

    def _coords(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if (
            self._coord_cache_shape != (height, width)
            or self._coord_cache.device != device
            or self._coord_cache.dtype != dtype
        ):
            ys = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype)
            xs = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            self._coord_cache = torch.stack([xx, yy], dim=-1).reshape(height * width, 2)
            self._coord_cache_shape = (height, width)
        return self._coord_cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = x.shape
        features = self.stem_act(self.stem(x))
        features = self.blocks(features)
        pooled = self.pool(features).reshape(batch_size, features.shape[1])
        branch = self.branch_head(pooled).reshape(batch_size, self.out_channels, self.basis_dim)
        coords = self._coords(height, width, x.device, x.dtype)
        trunk = self.trunk(coords)
        output = torch.einsum("bck,nk->bcn", branch, trunk)
        return output.reshape(batch_size, self.out_channels, height, width)


def build_ldc_backbone(
    model_kind: str,
    *,
    modes1: int = 16,
    modes2: int = 16,
    basis_dim: int = 64,
    branch_hidden_dim: int = 128,
    trunk_hidden_dim: int = 128,
    trunk_depth: int = 3,
    in_channels: int = 2,
    out_channels: int = 2,
    width: int = 64,
    num_blocks: int = 4,
) -> nn.Module:
    if model_kind in {"k12_unet", "case7_unet", "k12"}:
        return K12UNetBackboneNet(
            in_channels=in_channels,
            width=width,
            out_channels=out_channels,
            num_blocks=num_blocks,
        )
    if model_kind in {"unet", "pinn"}:
        return RHSBackboneNet(
            in_channels=in_channels,
            width=width,
            out_channels=out_channels,
            num_blocks=num_blocks,
        )
    if model_kind == "fno":
        return FNOBackboneNet(
            modes1,
            modes2,
            in_channels=in_channels,
            width=width,
            out_channels=out_channels,
            num_blocks=num_blocks,
        )
    if model_kind == "deeponet":
        return DeepONetBackboneNet(
            in_channels=in_channels,
            width=width,
            out_channels=out_channels,
            num_blocks=num_blocks,
            basis_dim=basis_dim,
            branch_hidden_dim=branch_hidden_dim,
            trunk_hidden_dim=trunk_hidden_dim,
            trunk_depth=trunk_depth,
        )
    raise ValueError(f"unsupported model_kind: {model_kind}")
