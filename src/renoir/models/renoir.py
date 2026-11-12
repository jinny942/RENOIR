from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from .renoir_core import (
        LatentConvBlock,
        LatentStateEncoder,
        RenoirConfig,
        latent_lap,
        latent_resolvent_step,
        ssim_per_image,
    )
except ImportError:
    from renoir_core import (
        LatentConvBlock,
        LatentStateEncoder,
        RenoirConfig,
        latent_lap,
        latent_resolvent_step,
        ssim_per_image,
    )


Tensor = torch.Tensor


def _discrete_laplacian(field: Tensor) -> Tensor:
    padded = F.pad(field, (1, 1, 1, 1), mode="replicate")
    center = padded[..., 1:-1, 1:-1]
    left = padded[..., 1:-1, :-2]
    right = padded[..., 1:-1, 2:]
    up = padded[..., :-2, 1:-1]
    down = padded[..., 2:, 1:-1]
    return left + right + up + down - 4.0 * center


def _discrete_gradients(field: Tensor, dx: float = 1.0) -> tuple[Tensor, Tensor]:
    padded = F.pad(field, (1, 1, 1, 1), mode="replicate")
    left = padded[..., 1:-1, :-2]
    right = padded[..., 1:-1, 2:]
    up = padded[..., :-2, 1:-1]
    down = padded[..., 2:, 1:-1]
    grad_x = (right - left) / (2.0 * dx)
    grad_y = (down - up) / (2.0 * dx)
    return grad_x, grad_y


def _scalar_condition_plane(
    condition: Optional[Tensor],
    channel_idx: int,
    ref: Tensor,
) -> Tensor:
    if condition is None or condition.shape[1] == 0:
        return ref.new_zeros(ref.shape[0], 1, 1, 1)
    if channel_idx < 0:
        channel_idx += condition.shape[1]
    if channel_idx < 0 or channel_idx >= condition.shape[1]:
        raise IndexError(
            f"condition channel index {channel_idx} is out of range for {condition.shape[1]} channels"
        )
    return condition[:, channel_idx : channel_idx + 1, :1, :1].to(dtype=ref.dtype, device=ref.device)


class ConditionedFieldDecoder(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        out_channels: int,
        condition_channels: int = 0,
        base_channels: int = 24,
        skip_latent_channels: int = 0,
        extra_refine_blocks: int = 0,
    ) -> None:
        super().__init__()
        hidden = max(16, base_channels)
        self.condition_channels = condition_channels
        self.skip_latent_channels = int(skip_latent_channels)
        self.stem = nn.Sequential(
            nn.Conv2d(latent_channels, hidden, 3, padding=1),
            nn.GELU(),
        )
        self.up1 = LatentConvBlock(hidden, hidden)
        self.up2 = LatentConvBlock(hidden, hidden)
        self.skip_proj = None
        if self.skip_latent_channels > 0:
            self.skip_proj = nn.Sequential(
                nn.Conv2d(self.skip_latent_channels, hidden, 3, padding=1),
                nn.GELU(),
            )
        self.condition_proj = None
        if condition_channels > 0:
            self.condition_proj = nn.Sequential(
                nn.Conv2d(condition_channels, hidden, 3, padding=1),
                nn.GELU(),
            )
        refine_layers: List[nn.Module] = [
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
        ]
        for _ in range(max(0, int(extra_refine_blocks))):
            refine_layers.extend(
                [
                    nn.Conv2d(hidden, hidden, 3, padding=1),
                    nn.GELU(),
                ]
            )
        self.refine = nn.Sequential(*refine_layers)
        self.out = nn.Conv2d(hidden, out_channels, 3, padding=1)

    def forward(
        self,
        latent: Tensor,
        out_hw: Tuple[int, int],
        output_condition: Optional[Tensor] = None,
        skip_latent: Optional[Tensor] = None,
    ) -> Tensor:
        x = self.stem(latent)
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.up1(x)
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.up2(x)
        if x.shape[-2:] != out_hw:
            x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        if self.skip_proj is not None:
            if skip_latent is None:
                raise ValueError("skip_latent is required when skip_latent_channels > 0")
            if skip_latent.shape[-2:] != out_hw:
                skip_latent = F.interpolate(
                    skip_latent,
                    size=out_hw,
                    mode="bilinear",
                    align_corners=False,
                )
            x = x + self.skip_proj(skip_latent)
        if self.condition_proj is not None:
            if output_condition is None:
                raise ValueError("output_condition is required when condition_channels > 0")
            if output_condition.shape[-2:] != out_hw:
                output_condition = F.interpolate(
                    output_condition,
                    size=out_hw,
                    mode="bilinear",
                    align_corners=False,
                )
            x = x + self.condition_proj(output_condition)
        x = self.refine(x)
        return self.out(x)


class SpectralMix2d(nn.Module):
    def __init__(self, channels: int, modes_h: int, modes_w: int) -> None:
        super().__init__()
        self.channels = int(channels)
        self.modes_h = int(modes_h)
        self.modes_w = int(modes_w)
        self.weight_real = nn.Parameter(torch.randn(self.channels, self.modes_h, self.modes_w) * 0.02)
        self.weight_imag = nn.Parameter(torch.randn(self.channels, self.modes_h, self.modes_w) * 0.02)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        if channels != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {channels}")
        x_in = x.contiguous()
        try:
            x_ft = torch.fft.rfft2(x_in, norm="ortho")
        except RuntimeError as exc:
            if not x_in.is_cuda or "CUFFT" not in str(exc).upper():
                raise
            x_ft = torch.fft.rfft2(x_in.float().cpu(), norm="ortho").to(x_in.device)
        out_ft = torch.zeros_like(x_ft)
        modes_h = min(self.modes_h, x_ft.shape[-2])
        modes_w = min(self.modes_w, x_ft.shape[-1])
        weight = torch.complex(
            self.weight_real[:, :modes_h, :modes_w],
            self.weight_imag[:, :modes_h, :modes_w],
        )
        out_ft[:, :, :modes_h, :modes_w] = x_ft[:, :, :modes_h, :modes_w] * weight.unsqueeze(0)
        try:
            return torch.fft.irfft2(out_ft, s=(height, width), norm="ortho")
        except RuntimeError as exc:
            if not out_ft.is_cuda or "CUFFT" not in str(exc).upper():
                raise
            return torch.fft.irfft2(out_ft.cpu(), s=(height, width), norm="ortho").to(x_in.device, dtype=x_in.dtype)


class BilinearLatentBranch(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.left = nn.Conv2d(channels, channels, 1)
        self.right = nn.Conv2d(channels, channels, 1)
        self.out = nn.Conv2d(channels, channels, 1)

    def forward(self, z: Tensor) -> Tensor:
        return self.out(self.left(z) * self.right(z))


class DerivativeLatentBranch(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels * 4, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, z: Tensor) -> Tensor:
        grad_x, grad_y = _discrete_gradients(z)
        lap = _discrete_laplacian(z)
        return self.net(torch.cat([z, grad_x, grad_y, lap], dim=1))


class TransportLatentBranch(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, z: Tensor) -> Tensor:
        grad_x, grad_y = _discrete_gradients(z)
        transport_x = z * grad_x
        transport_y = z * grad_y
        return self.net(torch.cat([z, transport_x, transport_y], dim=1))


class ReFiLM(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(16, channels // 2)
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels * 2),
        )

    def forward(self, x: Tensor, re_inv: Tensor) -> Tensor:
        params = self.net(re_inv.view(re_inv.shape[0], 1))
        gamma, beta = params.chunk(2, dim=1)
        gamma = gamma.view(-1, x.shape[1], 1, 1)
        beta = beta.view(-1, x.shape[1], 1, 1)
        return x * (1.0 + gamma) + beta


class MultiScaleLatentBranch(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.down = nn.Sequential(
            nn.AvgPool2d(2, stride=2),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, z: Tensor) -> Tensor:
        coarse = self.down(z)
        return F.interpolate(coarse, size=z.shape[-2:], mode="bilinear", align_corners=False)


class ChannelGate(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(16, channels // 2)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        gate = self.net(x)
        return x * gate


class LearnedNuCorrection(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(16, channels // 2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.net = nn.Sequential(
            nn.Linear(channels + 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z: Tensor, re_inv: Tensor) -> Tensor:
        pooled = self.pool(z).flatten(1)
        x = torch.cat([pooled, re_inv.view(re_inv.shape[0], 1)], dim=1)
        return 1.0 + F.softplus(self.net(x)).view(-1, 1, 1, 1)


class RenoirPredictor(nn.Module):
    def __init__(
        self,
        source_channels: int,
        target_channels: int,
        input_condition_channels: int = 0,
        output_condition_channels: int = 0,
        config: Optional[RenoirConfig] = None,
        residual_mode: bool = False,
        *,
        latent_nu_mode: str = "fixed",
        latent_nu_scale: float = 1.0,
        latent_nu_bias: float = 0.0,
        use_resolvent: bool = True,
        target_re_condition_index: int = -1,
        use_fourier_layer: bool = False,
        predict_delta: bool = False,
        use_laplacian_source: bool = False,
        strong_decoder: bool = False,
        separate_reconstruction_path: bool = False,
        use_bilinear_rhs: bool = False,
        use_derivative_rhs: bool = False,
        use_transport_rhs: bool = False,
        use_refilm: bool = False,
        use_multiscale_rhs: bool = False,
        use_channel_gate: bool = False,
        use_predictor_corrector: bool = False,
        use_learned_nu_correction: bool = False,
    ) -> None:
        super().__init__()
        self.config = config or RenoirConfig()
        self.source_channels = source_channels
        self.target_channels = target_channels
        self.input_condition_channels = input_condition_channels
        self.output_condition_channels = output_condition_channels
        self.residual_mode = residual_mode
        self.latent_hw = self.config.latent_hw
        self.latent_nu_mode = latent_nu_mode
        self.latent_nu_scale = float(latent_nu_scale)
        self.latent_nu_bias = float(latent_nu_bias)
        self.use_resolvent = bool(use_resolvent)
        self.target_re_condition_index = int(target_re_condition_index)
        self.use_fourier_layer = bool(use_fourier_layer)
        self.predict_delta = bool(predict_delta)
        self.use_laplacian_source = bool(use_laplacian_source)
        self.strong_decoder = bool(strong_decoder)
        self.separate_reconstruction_path = bool(separate_reconstruction_path)
        self.use_bilinear_rhs = bool(use_bilinear_rhs)
        self.use_derivative_rhs = bool(use_derivative_rhs)
        self.use_transport_rhs = bool(use_transport_rhs)
        self.use_refilm = bool(use_refilm)
        self.use_multiscale_rhs = bool(use_multiscale_rhs)
        self.use_channel_gate = bool(use_channel_gate)
        self.use_predictor_corrector = bool(use_predictor_corrector)
        self.use_learned_nu_correction = bool(use_learned_nu_correction)

        self.source_encoder = LatentStateEncoder(
            source_channels,
            self.config.latent_channels,
            self.config.latent_hw,
        )
        if source_channels == target_channels:
            self.target_encoder = self.source_encoder
        else:
            self.target_encoder = LatentStateEncoder(
                target_channels,
                self.config.latent_channels,
                self.config.latent_hw,
            )
        self.laplacian_encoder = None
        if self.use_laplacian_source:
            self.laplacian_encoder = LatentStateEncoder(
                source_channels,
                self.config.latent_channels,
                self.config.latent_hw,
            )

        self.input_condition_proj = None
        if input_condition_channels > 0:
            self.input_condition_proj = nn.Sequential(
                nn.Conv2d(input_condition_channels, self.config.latent_channels, 3, padding=1),
                nn.GELU(),
            )

        self.shared = LatentConvBlock(
            self.config.latent_channels,
            self.config.latent_channels,
        )
        self.fourier_layer = None
        if self.use_fourier_layer:
            fourier_modes = max(1, min(12, self.config.latent_hw // 2))
            self.fourier_layer = SpectralMix2d(
                self.config.latent_channels,
                modes_h=fourier_modes,
                modes_w=fourier_modes,
            )
        self.rhs_head = nn.Conv2d(
            self.config.latent_channels,
            self.config.latent_channels,
            3,
            padding=1,
        )
        self.bilinear_rhs_branch = BilinearLatentBranch(self.config.latent_channels) if self.use_bilinear_rhs else None
        self.derivative_rhs_branch = DerivativeLatentBranch(self.config.latent_channels) if self.use_derivative_rhs else None
        self.transport_rhs_branch = TransportLatentBranch(self.config.latent_channels) if self.use_transport_rhs else None
        self.refilm = ReFiLM(self.config.latent_channels) if self.use_refilm else None
        self.multiscale_rhs_branch = MultiScaleLatentBranch(self.config.latent_channels) if self.use_multiscale_rhs else None
        self.channel_gate = ChannelGate(self.config.latent_channels) if self.use_channel_gate else None
        self.learned_nu_correction = (
            LearnedNuCorrection(self.config.latent_channels) if self.use_learned_nu_correction else None
        )
        decoder_base_channels = 40 if self.strong_decoder else 24
        decoder_extra_refine_blocks = 2 if self.strong_decoder else 0
        decoder_skip_latent_channels = self.config.latent_channels if self.strong_decoder else 0
        self.source_recon_decoder = ConditionedFieldDecoder(
            self.config.latent_channels,
            source_channels,
            condition_channels=input_condition_channels,
            base_channels=decoder_base_channels,
            extra_refine_blocks=decoder_extra_refine_blocks,
        )
        self.target_recon_decoder = ConditionedFieldDecoder(
            self.config.latent_channels,
            target_channels,
            condition_channels=output_condition_channels,
            base_channels=decoder_base_channels,
            skip_latent_channels=decoder_skip_latent_channels,
            extra_refine_blocks=decoder_extra_refine_blocks,
        )
        self.reconstruction_fuser = None
        if self.separate_reconstruction_path:
            recon_inputs = self.config.latent_channels * 3
            self.reconstruction_fuser = nn.Sequential(
                nn.Conv2d(recon_inputs, self.config.latent_channels, 3, padding=1),
                nn.GELU(),
                LatentConvBlock(self.config.latent_channels, self.config.latent_channels),
            )
        self.target_decoder = ConditionedFieldDecoder(
            self.config.latent_channels,
            target_channels,
            condition_channels=output_condition_channels,
            base_channels=decoder_base_channels,
            skip_latent_channels=decoder_skip_latent_channels,
            extra_refine_blocks=decoder_extra_refine_blocks,
        )

        self.learned_nu_scale = None
        self.learned_nu_bias = None
        if self.latent_nu_mode == "target_affine":
            self.learned_nu_scale = nn.Parameter(torch.tensor(float(self.latent_nu_scale)))
            init_bias = float(self.latent_nu_bias) if self.latent_nu_bias > 0.0 else -8.0
            self.learned_nu_bias = nn.Parameter(torch.tensor(init_bias))

    def _compute_activation(
        self,
        z_state: Tensor,
        output_condition: Optional[Tensor],
    ) -> tuple[Tensor, Tensor]:
        activation = self.shared(z_state)
        if self.fourier_layer is not None:
            activation = activation + self.fourier_layer(activation)
        if self.bilinear_rhs_branch is not None:
            activation = activation + self.bilinear_rhs_branch(z_state)
        if self.derivative_rhs_branch is not None:
            activation = activation + self.derivative_rhs_branch(z_state)
        if self.transport_rhs_branch is not None:
            activation = activation + self.transport_rhs_branch(z_state)
        if self.multiscale_rhs_branch is not None:
            activation = activation + self.multiscale_rhs_branch(z_state)
        re_inv = self._target_re_inv(output_condition, z_state)
        if self.refilm is not None:
            activation = self.refilm(activation, re_inv)
        if self.channel_gate is not None:
            activation = self.channel_gate(activation)
        learned_rhs = self.rhs_head(activation)
        return activation, learned_rhs

    def _normalize_condition(self, condition: Optional[Tensor]) -> Optional[Tensor]:
        if condition is None:
            return None
        if condition.shape[1] == 0:
            return None
        return condition

    def _encode_input_condition(self, input_condition: Optional[Tensor], source: Tensor) -> Tensor:
        if self.input_condition_proj is None:
            return torch.zeros(
                source.shape[0],
                self.config.latent_channels,
                self.latent_hw,
                self.latent_hw,
                device=source.device,
                dtype=source.dtype,
            )
        if input_condition is None:
            raise ValueError("input_condition is required when input_condition_channels > 0")
        cond = self.input_condition_proj(input_condition)
        return F.interpolate(
            cond,
            size=(self.latent_hw, self.latent_hw),
            mode="bilinear",
            align_corners=False,
        )

    def _target_encoder_forward(self, target: Tensor) -> Tensor:
        return self.target_encoder(target)

    def _target_re_inv(self, output_condition: Optional[Tensor], ref: Tensor) -> Tensor:
        return _scalar_condition_plane(output_condition, self.target_re_condition_index, ref)

    def _effective_latent_nu(
        self,
        output_condition: Optional[Tensor],
        ref: Tensor,
    ) -> Optional[Tensor]:
        if not self.use_resolvent:
            return None
        if self.latent_nu_mode == "fixed":
            return ref.new_full((ref.shape[0], 1, 1, 1), float(self.config.latent_nu))
        re_inv = self._target_re_inv(output_condition, ref)
        if self.latent_nu_mode == "target_scaled":
            return torch.clamp(self.latent_nu_scale * re_inv, min=1.0e-6)
        if self.latent_nu_mode == "target_affine":
            if self.learned_nu_scale is None or self.learned_nu_bias is None:
                raise RuntimeError("target_affine mode requires learned latent-nu parameters")
            scale = F.softplus(self.learned_nu_scale)
            bias = F.softplus(self.learned_nu_bias)
            return torch.clamp(scale * re_inv + bias, min=1.0e-6)
        raise ValueError(f"unsupported latent_nu_mode: {self.latent_nu_mode}")

    def forward_raw(
        self,
        source: Tensor,
        input_condition: Optional[Tensor] = None,
        output_condition: Optional[Tensor] = None,
        target_hw: Optional[Tuple[int, int]] = None,
        capture_resolvent: bool = False,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        input_condition = self._normalize_condition(input_condition)
        output_condition = self._normalize_condition(output_condition)
        source_hw = source.shape[-2:]
        if target_hw is None:
            target_hw = source_hw

        source_latent = self.source_encoder(source)
        input_condition_latent = self._encode_input_condition(input_condition, source)
        laplacian_source = None
        laplacian_source_latent = None
        z_t = source_latent + input_condition_latent
        if self.laplacian_encoder is not None:
            laplacian_source = _discrete_laplacian(source)
            laplacian_source_latent = self.laplacian_encoder(laplacian_source)
            z_t = z_t + laplacian_source_latent

        source_recon_skip = source_latent if self.strong_decoder else None
        source_recon = self.source_recon_decoder(z_t, source_hw, input_condition, skip_latent=source_recon_skip)
        activation, learned_rhs = self._compute_activation(z_t, output_condition)

        effective_latent_nu = self._effective_latent_nu(output_condition, z_t)
        if self.learned_nu_correction is not None and effective_latent_nu is not None:
            nu_scale = self.learned_nu_correction(z_t, self._target_re_inv(output_condition, z_t))
            effective_latent_nu = effective_latent_nu * nu_scale
        corrected_activation = None
        corrected_rhs = None
        if self.use_predictor_corrector:
            provisional = z_t + self.config.dt * learned_rhs
            corrected_activation, corrected_rhs = self._compute_activation(provisional, output_condition)
            learned_rhs = 0.5 * (learned_rhs + corrected_rhs)
        delta_z = None
        if self.predict_delta:
            delta_rhs = self.config.dt * learned_rhs
            if self.use_resolvent:
                if effective_latent_nu is None:
                    raise RuntimeError("resolvent delta formulation requires an effective latent nu")
                delta_rhs = delta_rhs + self.config.dt * effective_latent_nu * latent_lap(z_t, self.config)
                delta_init = torch.zeros_like(z_t)
                if capture_resolvent:
                    delta_z, latent_trace = latent_resolvent_step(
                        delta_init,
                        delta_rhs,
                        self.config,
                        latent_nu=effective_latent_nu,
                        return_trace=True,
                    )
                else:
                    delta_z = latent_resolvent_step(
                        delta_init,
                        delta_rhs,
                        self.config,
                        latent_nu=effective_latent_nu,
                    )
                    latent_trace = None
                z_next = z_t + delta_z
            else:
                delta_z = delta_rhs
                z_next = z_t + delta_z
                latent_trace = None
            rhs = delta_rhs
        else:
            rhs = z_t + self.config.dt * learned_rhs
            if self.use_resolvent:
                if capture_resolvent:
                    z_next, latent_trace = latent_resolvent_step(
                        z_t,
                        rhs,
                        self.config,
                        latent_nu=effective_latent_nu,
                        return_trace=True,
                    )
                else:
                    z_next = latent_resolvent_step(
                        z_t,
                        rhs,
                        self.config,
                        latent_nu=effective_latent_nu,
                    )
                    latent_trace = None
            else:
                z_next = rhs
                latent_trace = None

        reconstruction_latent = z_next
        reconstruction_skip = source_latent if self.strong_decoder else None
        if self.reconstruction_fuser is not None:
            reconstruction_latent = self.reconstruction_fuser(
                torch.cat([z_next, z_t, source_latent], dim=1)
            )
        target_recon = self.target_recon_decoder(
            reconstruction_latent,
            target_hw,
            output_condition,
            skip_latent=reconstruction_skip,
        )
        target_delta_or_raw = self.target_decoder(
            reconstruction_latent,
            target_hw,
            output_condition,
            skip_latent=reconstruction_skip,
        )
        if (
            self.residual_mode
            and self.source_channels == self.target_channels
            and source.shape[-2:] == target_hw
        ):
            raw_output = source + target_delta_or_raw
        else:
            raw_output = target_delta_or_raw

        reencoded_source_recon = self.source_encoder(source_recon)
        reencoded_target_recon = self._target_encoder_forward(target_recon)
        if effective_latent_nu is None:
            effective_latent_nu = z_t.new_zeros(z_t.shape[0], 1, 1, 1)
        latent_lhs = z_next
        if self.use_resolvent:
            latent_lhs = z_next - self.config.dt * effective_latent_nu * latent_lap(z_next, self.config)

        aux: Dict[str, Any] = {
            "source_latent": source_latent,
            "input_condition_latent": input_condition_latent,
            "laplacian_source": laplacian_source,
            "laplacian_source_latent": laplacian_source_latent,
            "raw_z_t": z_t,
            "activation": activation,
            "corrected_activation": corrected_activation,
            "raw_learned_rhs": learned_rhs,
            "corrected_rhs": corrected_rhs,
            "raw_rhs": rhs,
            "delta_z": delta_z,
            "raw_z_next": z_next,
            "latent_rhs": rhs,
            "latent_lhs": latent_lhs,
            "source_recon": source_recon,
            "target_recon": target_recon,
            "target_decoder_output": target_delta_or_raw,
            "reconstruction_latent": reconstruction_latent,
            "reencoded_source_recon": reencoded_source_recon,
            "reencoded_target_recon": reencoded_target_recon,
            "raw_output": raw_output,
            "effective_latent_nu": effective_latent_nu,
            "latent_nu_mode": self.latent_nu_mode,
            "use_resolvent": self.use_resolvent,
            "use_fourier_layer": self.use_fourier_layer,
            "predict_delta": self.predict_delta,
            "use_laplacian_source": self.use_laplacian_source,
            "strong_decoder": self.strong_decoder,
            "separate_reconstruction_path": self.separate_reconstruction_path,
            "use_bilinear_rhs": self.use_bilinear_rhs,
            "use_derivative_rhs": self.use_derivative_rhs,
            "use_transport_rhs": self.use_transport_rhs,
            "use_refilm": self.use_refilm,
            "use_multiscale_rhs": self.use_multiscale_rhs,
            "use_channel_gate": self.use_channel_gate,
            "use_predictor_corrector": self.use_predictor_corrector,
            "use_learned_nu_correction": self.use_learned_nu_correction,
        }
        if capture_resolvent and latent_trace is not None:
            aux["z_iterates"] = latent_trace["iterates"]
            aux["raw_z_iterates"] = latent_trace["iterates"]
        return raw_output, aux

    def explain(
        self,
        source: Tensor,
        input_condition: Optional[Tensor] = None,
        output_condition: Optional[Tensor] = None,
        target: Optional[Tensor] = None,
        capture_resolvent: bool = False,
    ) -> Dict[str, Any]:
        target_hw = None if target is None else target.shape[-2:]
        raw_output, aux = self.forward_raw(
            source,
            input_condition=input_condition,
            output_condition=output_condition,
            target_hw=target_hw,
            capture_resolvent=capture_resolvent,
        )
        aux["source"] = source
        aux["input_condition"] = input_condition
        aux["output_condition"] = output_condition
        aux["output"] = raw_output
        if target is not None:
            aux["target"] = target
        return aux

    def forward(
        self,
        source: Tensor,
        input_condition: Optional[Tensor] = None,
        output_condition: Optional[Tensor] = None,
        target_hw: Optional[Tuple[int, int]] = None,
    ) -> Tensor:
        raw_output, _ = self.forward_raw(
            source,
            input_condition=input_condition,
            output_condition=output_condition,
            target_hw=target_hw,
        )
        return raw_output


def build_renoir(
    source_channels: int,
    target_channels: int,
    input_condition_channels: int = 0,
    output_condition_channels: int = 0,
    config: Optional[RenoirConfig] = None,
    residual_mode: bool = False,
    *,
    latent_nu_mode: str = "fixed",
    latent_nu_scale: float = 1.0,
    latent_nu_bias: float = 0.0,
    use_resolvent: bool = True,
    target_re_condition_index: int = -1,
    use_fourier_layer: bool = False,
    predict_delta: bool = False,
    use_laplacian_source: bool = False,
    strong_decoder: bool = False,
    separate_reconstruction_path: bool = False,
    use_bilinear_rhs: bool = False,
    use_derivative_rhs: bool = False,
    use_transport_rhs: bool = False,
    use_refilm: bool = False,
    use_multiscale_rhs: bool = False,
    use_channel_gate: bool = False,
    use_predictor_corrector: bool = False,
    use_learned_nu_correction: bool = False,
) -> RenoirPredictor:
    return RenoirPredictor(
        source_channels=source_channels,
        target_channels=target_channels,
        input_condition_channels=input_condition_channels,
        output_condition_channels=output_condition_channels,
        config=config,
        residual_mode=residual_mode,
        latent_nu_mode=latent_nu_mode,
        latent_nu_scale=latent_nu_scale,
        latent_nu_bias=latent_nu_bias,
        use_resolvent=use_resolvent,
        target_re_condition_index=target_re_condition_index,
        use_fourier_layer=use_fourier_layer,
        predict_delta=predict_delta,
        use_laplacian_source=use_laplacian_source,
        strong_decoder=strong_decoder,
        separate_reconstruction_path=separate_reconstruction_path,
        use_bilinear_rhs=use_bilinear_rhs,
        use_derivative_rhs=use_derivative_rhs,
        use_transport_rhs=use_transport_rhs,
        use_refilm=use_refilm,
        use_multiscale_rhs=use_multiscale_rhs,
        use_channel_gate=use_channel_gate,
        use_predictor_corrector=use_predictor_corrector,
        use_learned_nu_correction=use_learned_nu_correction,
    )


GenericArchive6Predictor = RenoirPredictor


def build_generic_archive6(
    source_channels: int,
    target_channels: int,
    input_condition_channels: int = 0,
    output_condition_channels: int = 0,
    config: Optional[RenoirConfig] = None,
    residual_mode: bool = False,
    *,
    latent_nu_mode: str = "fixed",
    latent_nu_scale: float = 1.0,
    latent_nu_bias: float = 0.0,
    use_resolvent: bool = True,
    target_re_condition_index: int = -1,
    use_fourier_layer: bool = False,
    predict_delta: bool = False,
    use_laplacian_source: bool = False,
    strong_decoder: bool = False,
    separate_reconstruction_path: bool = False,
    use_bilinear_rhs: bool = False,
    use_derivative_rhs: bool = False,
    use_transport_rhs: bool = False,
    use_refilm: bool = False,
    use_multiscale_rhs: bool = False,
    use_channel_gate: bool = False,
    use_predictor_corrector: bool = False,
    use_learned_nu_correction: bool = False,
) -> RenoirPredictor:
    return build_renoir(
        source_channels=source_channels,
        target_channels=target_channels,
        input_condition_channels=input_condition_channels,
        output_condition_channels=output_condition_channels,
        config=config,
        residual_mode=residual_mode,
        latent_nu_mode=latent_nu_mode,
        latent_nu_scale=latent_nu_scale,
        latent_nu_bias=latent_nu_bias,
        use_resolvent=use_resolvent,
        target_re_condition_index=target_re_condition_index,
        use_fourier_layer=use_fourier_layer,
        predict_delta=predict_delta,
        use_laplacian_source=use_laplacian_source,
        strong_decoder=strong_decoder,
        separate_reconstruction_path=separate_reconstruction_path,
        use_bilinear_rhs=use_bilinear_rhs,
        use_derivative_rhs=use_derivative_rhs,
        use_transport_rhs=use_transport_rhs,
        use_refilm=use_refilm,
        use_multiscale_rhs=use_multiscale_rhs,
        use_channel_gate=use_channel_gate,
        use_predictor_corrector=use_predictor_corrector,
        use_learned_nu_correction=use_learned_nu_correction,
    )


def renoir_loss(
    model: RenoirPredictor,
    source: Tensor,
    target: Tensor,
    input_condition: Optional[Tensor] = None,
    output_condition: Optional[Tensor] = None,
    target_mse_weight: float = 1.0,
    target_l1_weight: float = 0.0,
    target_ssim_weight: float = 0.0,
    delta_mse_weight: float = 0.0,
    delta_l1_weight: float = 0.0,
    source_recon_weight: float = 0.0,
    source_recon_ssim_weight: float = 0.0,
    target_recon_weight: float = 0.0,
    target_recon_ssim_weight: float = 0.0,
    latent_consistency_weight: float = 0.0,
    current_latent_consistency_weight: float = 0.0,
) -> Tuple[Tensor, Dict[str, Any]]:
    raw_output, aux = model.forward_raw(
        source,
        input_condition=input_condition,
        output_condition=output_condition,
        target_hw=target.shape[-2:],
    )
    loss = raw_output.new_zeros(())
    if target_mse_weight > 0.0:
        loss = loss + target_mse_weight * F.mse_loss(raw_output, target)
    if target_l1_weight > 0.0:
        loss = loss + target_l1_weight * F.l1_loss(raw_output, target)
    if target_ssim_weight > 0.0:
        loss = loss + target_ssim_weight * (1.0 - ssim_per_image(raw_output, target).mean())
    if delta_mse_weight > 0.0 or delta_l1_weight > 0.0:
        pred_delta = raw_output - source
        target_delta = target - source
        if delta_mse_weight > 0.0:
            loss = loss + delta_mse_weight * F.mse_loss(pred_delta, target_delta)
        if delta_l1_weight > 0.0:
            loss = loss + delta_l1_weight * F.l1_loss(pred_delta, target_delta)
    if source_recon_weight > 0.0:
        loss = loss + source_recon_weight * F.mse_loss(aux["source_recon"], source)
    if source_recon_ssim_weight > 0.0:
        loss = loss + source_recon_ssim_weight * (
            1.0 - ssim_per_image(aux["source_recon"], source).mean()
        )
    if target_recon_weight > 0.0:
        loss = loss + target_recon_weight * F.mse_loss(aux["target_recon"], target)
    if target_recon_ssim_weight > 0.0:
        loss = loss + target_recon_ssim_weight * (
            1.0 - ssim_per_image(aux["target_recon"], target).mean()
        )
    if latent_consistency_weight > 0.0:
        loss = loss + latent_consistency_weight * F.mse_loss(
            aux["reencoded_target_recon"],
            aux["raw_z_next"],
        )
    if current_latent_consistency_weight > 0.0:
        loss = loss + current_latent_consistency_weight * F.mse_loss(
            aux["reencoded_source_recon"],
            aux["raw_z_t"],
        )
    return loss, {
        "raw_output": raw_output,
        "aux": aux,
    }


generic_archive6_loss = renoir_loss


def rollout_renoir_temporal(
    model: RenoirPredictor,
    initial_source: Tensor,
    num_steps: int,
    input_condition_fn: Callable[[Tensor, int], Optional[Tensor]],
    output_condition_fn: Callable[[Tensor, int], Optional[Tensor]],
) -> Tensor:
    source = initial_source.clone()
    trajectory = [source.clone()]
    for step_idx in range(num_steps):
        input_condition = input_condition_fn(source, step_idx)
        output_condition = output_condition_fn(source, step_idx)
        raw_output, _ = model.forward_raw(
            source,
            input_condition=input_condition,
            output_condition=output_condition,
            target_hw=source.shape[-2:],
        )
        source = raw_output
        trajectory.append(source.clone())
    return torch.stack(trajectory, dim=1)


rollout_generic_temporal = rollout_renoir_temporal


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def compute_archive6_loss(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    args: Any,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    return renoir_loss(
        model,
        batch["source"],
        batch["target"],
        input_condition=batch["input_condition"],
        output_condition=batch["output_condition"],
        target_mse_weight=1.0,
        target_l1_weight=args.target_l1_weight,
        target_ssim_weight=args.target_ssim_weight,
        delta_mse_weight=args.delta_mse_weight,
        delta_l1_weight=args.delta_l1_weight,
        source_recon_weight=args.source_recon_weight,
        target_recon_weight=args.target_recon_weight,
        latent_consistency_weight=args.latent_consistency_weight,
        current_latent_consistency_weight=args.current_latent_consistency_weight,
    )


def evaluate_archive6_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    args: Any,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            loss, _ = compute_archive6_loss(model, batch, args)
            total += float(loss.item()) * batch["source"].shape[0]
            count += batch["source"].shape[0]
    return total / max(count, 1)


def train_archive6_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    args: Any,
) -> tuple[float | None, Dict[str, torch.Tensor] | None, List[Dict[str, float]]]:
    weight_decay = float(getattr(args, "weight_decay", 0.0))
    optimizer_name = str(getattr(args, "optimizer", "adam")).lower()
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    scheduler_name = str(getattr(args, "lr_scheduler", "none")).lower()
    warmup_epochs = max(0, int(getattr(args, "warmup_epochs", 0)))
    min_lr = float(getattr(args, "min_lr", 0.0))
    cosine_scheduler = None
    if scheduler_name == "cosine":
        cosine_t_max = max(1, args.epochs - warmup_epochs)
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_t_max,
            eta_min=min_lr,
        )
    best_val = None
    best_state = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad()
            loss, _ = compute_archive6_loss(model, batch, args)
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            running += float(loss.item()) * batch["source"].shape[0]
            seen += batch["source"].shape[0]

        if scheduler_name == "cosine":
            if epoch <= warmup_epochs and warmup_epochs > 0:
                warmup_scale = epoch / float(warmup_epochs)
                current_lr = min_lr + (args.lr - min_lr) * warmup_scale
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
            elif cosine_scheduler is not None:
                cosine_scheduler.step()

        train_loss = running / max(seen, 1)
        val_loss = evaluate_archive6_model(model, val_loader, device, args)
        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": current_lr})
        print(f"epoch {epoch:04d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | lr={current_lr:.6e}")

        if best_val is None or val_loss < best_val:
            best_val = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    return best_val, best_state, history


def build_renoir_model_from_sample(
    sample: Dict[str, torch.Tensor],
    args: Any,
    *,
    grid_size: int,
    residual_mode: bool,
    temporal_reynolds_aware: bool = False,
) -> torch.nn.Module:
    config = RenoirConfig(
        grid_size=grid_size,
        dt=args.dt,
        latent_hw=args.latent_hw,
        latent_channels=args.latent_channels,
        latent_nu=args.latent_nu,
    )
    return build_renoir(
        source_channels=int(sample["source"].shape[0]),
        target_channels=int(sample["target"].shape[0]),
        input_condition_channels=int(sample["input_condition"].shape[0]),
        output_condition_channels=int(sample["output_condition"].shape[0]),
        config=config,
        residual_mode=residual_mode,
        latent_nu_mode="target_scaled" if temporal_reynolds_aware else "fixed",
        latent_nu_scale=1.0,
        use_fourier_layer=bool(getattr(args, "use_fourier_layer", False)),
        predict_delta=bool(getattr(args, "predict_delta", False)),
        use_laplacian_source=bool(getattr(args, "use_laplacian_source", False)),
        strong_decoder=bool(getattr(args, "strong_decoder", False)),
        separate_reconstruction_path=bool(getattr(args, "separate_reconstruction_path", False)),
        use_bilinear_rhs=bool(getattr(args, "use_bilinear_rhs", False)),
        use_derivative_rhs=bool(getattr(args, "use_derivative_rhs", False)),
        use_transport_rhs=bool(getattr(args, "use_transport_rhs", False)),
        use_refilm=bool(getattr(args, "use_refilm", False)),
        use_multiscale_rhs=bool(getattr(args, "use_multiscale_rhs", False)),
        use_channel_gate=bool(getattr(args, "use_channel_gate", False)),
        use_predictor_corrector=bool(getattr(args, "use_predictor_corrector", False)),
        use_learned_nu_correction=bool(getattr(args, "use_learned_nu_correction", False)),
    )


build_archive6_model_from_sample = build_renoir_model_from_sample


__all__ = [
    "ConditionedFieldDecoder",
    "RenoirPredictor",
    "build_renoir",
    "renoir_loss",
    "rollout_renoir_temporal",
    "GenericArchive6Predictor",
    "build_generic_archive6",
    "generic_archive6_loss",
    "rollout_generic_temporal",
    "move_batch",
    "compute_archive6_loss",
    "evaluate_archive6_model",
    "train_archive6_model",
    "build_renoir_model_from_sample",
    "build_archive6_model_from_sample",
]
