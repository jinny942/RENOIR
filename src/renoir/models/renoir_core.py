from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


Tensor = torch.Tensor


@dataclass
class RenoirConfig:
    grid_size: int = 32
    domain_length: float = 1.0
    dt: float = 0.02
    pressure_projection_iters: int = 40

    single_nu: float = 1.0e-2
    single_phase_speed_clip: float = 1.0
    single_time_omega: float = 3.0

    rho_l: float = 1.0
    rho_g: float = 0.2
    mu_l: float = 2.0e-3
    mu_g: float = 4.0e-4
    sigma: float = 3.0e-3
    buoy: float = 8.0e-2
    two_phase_speed_clip: float = 0.35

    resolvent_iters: int = 12
    latent_hw: int = 8
    latent_channels: int = 16
    latent_nu: float = 0.04

    archive6_phi_mse_weight: float = 0.25
    archive6_latent_recon_weight: float = 0.0
    archive6_latent_ssim_weight: float = 0.05
    archive6_velocity_weight: float = 1.0
    archive6_single_speed_ssim_weight: float = 0.05
    archive6_phi_area_weight: float = 0.30
    archive6_transport_loss_weight: float = 0.10
    archive6_interface_band_weight: float = 0.15
    archive6_centroid_weight: float = 0.05
    archive6_transport_band_width: float = 0.12
    archive6_use_transport_prior: bool = True
    archive6_use_state_recon: bool = True
    archive6_use_split_latent: bool = False

    archive6_state_recon_u_weight: float = 0.20
    archive6_state_recon_phi_weight: float = 0.30
    archive6_state_recon_ssim_weight: float = 0.03
    archive6_next_state_recon_u_weight: float = 0.10
    archive6_next_state_recon_phi_weight: float = 0.15
    archive6_next_state_recon_ssim_weight: float = 0.03
    archive6_single_state_recon_weight: float = 0.20
    archive6_single_next_recon_weight: float = 0.10
    archive6_latent_consistency_weight: float = 0.0
    archive6_current_latent_consistency_weight: float = 0.0

    archive6_u_latent_channels: int = 5
    archive6_phi_latent_channels: int = 5

    archive6_single_delta_u_weight: float = 0.30
    archive6_single_vorticity_weight: float = 0.12
    archive6_single_divergence_weight: float = 0.05
    archive6_single_multiscale_weight: float = 0.0
    archive6_single_gradient_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.grid_size <= 0:
            raise ValueError("grid_size must be positive")
        if self.latent_hw <= 0:
            raise ValueError("latent_hw must be positive")
        if self.archive6_shared_latent_channels <= 0 and self.archive6_use_split_latent:
            raise ValueError(
                "latent split is invalid: latent_channels must exceed u + phi split channels"
            )

    @property
    def dx(self) -> float:
        return self.domain_length / self.grid_size

    @property
    def latent_dx(self) -> float:
        return self.domain_length / self.latent_hw

    @property
    def archive6_shared_latent_channels(self) -> int:
        return (
            self.latent_channels
            - self.archive6_u_latent_channels
            - self.archive6_phi_latent_channels
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _replicate_neighbors(field: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    padded = F.pad(field, (1, 1, 1, 1), mode="replicate")
    center = padded[..., 1:-1, 1:-1]
    left = padded[..., 1:-1, :-2]
    right = padded[..., 1:-1, 2:]
    up = padded[..., :-2, 1:-1]
    down = padded[..., 2:, 1:-1]
    return center, left, right, up, down


def _ddx(field: Tensor, dx: float) -> Tensor:
    _, left, right, _, _ = _replicate_neighbors(field)
    return (right - left) / (2.0 * dx)


def _ddy(field: Tensor, dx: float) -> Tensor:
    _, _, _, up, down = _replicate_neighbors(field)
    return (down - up) / (2.0 * dx)


def _lap(field: Tensor, dx: float) -> Tensor:
    center, left, right, up, down = _replicate_neighbors(field)
    return (left + right + up + down - 4.0 * center) / (dx * dx)


def ddx(field: Tensor, config: RenoirConfig) -> Tensor:
    return _ddx(field, config.dx)


def ddy(field: Tensor, config: RenoirConfig) -> Tensor:
    return _ddy(field, config.dx)


def lap(field: Tensor, config: RenoirConfig) -> Tensor:
    return _lap(field, config.dx)


def latent_lap(field: Tensor, config: RenoirConfig) -> Tensor:
    return _lap(field, config.latent_dx)


def div(u: Tensor, config: RenoirConfig) -> Tensor:
    return ddx(u[:, 0:1], config) + ddy(u[:, 1:2], config)


def curl(u: Tensor, config: RenoirConfig) -> Tensor:
    return ddx(u[:, 1:2], config) - ddy(u[:, 0:1], config)


def convective_term(u: Tensor, config: RenoirConfig) -> Tensor:
    ux = u[:, 0:1]
    uy = u[:, 1:2]
    c1 = ux * ddx(ux, config) + uy * ddy(ux, config)
    c2 = ux * ddx(uy, config) + uy * ddy(uy, config)
    return torch.cat([c1, c2], dim=1)


def project_div_free(u: Tensor, config: RenoirConfig) -> Tensor:
    pressure = torch.zeros_like(u[:, :1])
    rhs = div(u, config)
    for _ in range(config.pressure_projection_iters):
        _, left, right, up, down = _replicate_neighbors(pressure)
        pressure = (left + right + up + down - (config.dx * config.dx) * rhs) / 4.0
        pressure = pressure - pressure.mean(dim=(-2, -1), keepdim=True)
    grad_p = torch.cat([ddx(pressure, config), ddy(pressure, config)], dim=1)
    return u - grad_p


def stabilize_velocity(u: Tensor, config: RenoirConfig, clip: Optional[float] = None) -> Tensor:
    clip_value = config.two_phase_speed_clip if clip is None else clip
    u = torch.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)
    speed = torch.sqrt(torch.sum(u * u, dim=1, keepdim=True) + 1.0e-8)
    scale = torch.clamp(clip_value / speed, max=1.0)
    return u * scale


def stabilize_phi(phi: Tensor) -> Tensor:
    phi = torch.nan_to_num(phi, nan=0.5, posinf=1.0, neginf=0.0)
    return torch.clamp(phi, 0.0, 1.0)


def kinetic_energy(traj_u: Tensor) -> Tensor:
    return 0.5 * (traj_u * traj_u).mean(dim=(1, 2, 3))


def speed_image(u: Tensor) -> Tensor:
    return torch.sqrt(torch.sum(u * u, dim=1, keepdim=True) + 1.0e-6)


def speed_max(u: Tensor) -> Tensor:
    return torch.sqrt(torch.sum(u * u, dim=1) + 1.0e-6).amax(dim=(-2, -1))


def safe_prob(x: Tensor, eps: float = 1.0e-4) -> Tensor:
    return torch.clamp(x, eps, 1.0 - eps)


def prob_to_logit(prob: Tensor, eps: float = 1.0e-4) -> Tensor:
    return torch.logit(safe_prob(prob.float(), eps=eps))


def phase_fraction(phi: Tensor) -> Tensor:
    return phi.float().mean(dim=(-2, -1))


def phase_fraction_abs_error(pred_phi: Tensor, target_phi: Tensor) -> Tensor:
    return torch.mean(torch.abs(phase_fraction(pred_phi) - phase_fraction(target_phi)))


def interface_grad_energy(phi: Tensor, config: RenoirConfig) -> Tensor:
    gx = ddx(phi, config)
    gy = ddy(phi, config)
    return torch.mean(torch.sqrt(gx * gx + gy * gy + 1.0e-8), dim=(-2, -1))


def rollout_phase_fraction_mae(pred_traj_phi: Tensor, gt_traj_phi: Tensor) -> float:
    pred_frac = pred_traj_phi.float().mean(dim=(1, 2, 3))
    gt_frac = gt_traj_phi.float().mean(dim=(1, 2, 3))
    return float(torch.mean(torch.abs(pred_frac - gt_frac)).item())


def rollout_phase_fraction_drift_final(pred_traj_phi: Tensor, gt_traj_phi: Tensor) -> float:
    pred_frac = pred_traj_phi.float().mean(dim=(1, 2, 3))
    gt_frac = gt_traj_phi.float().mean(dim=(1, 2, 3))
    return float((pred_frac[-1] - gt_frac[-1]).item())


def _coordinate_grid(config: RenoirConfig, ref: Tensor) -> Tuple[Tensor, Tensor]:
    axis = torch.linspace(
        0.0,
        config.domain_length - config.dx,
        config.grid_size,
        device=ref.device,
        dtype=ref.dtype,
    )
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    return x, y


def _sample_grid(config: RenoirConfig, device: torch.device, dtype: torch.dtype, batch: int) -> Tensor:
    grid_axis = torch.linspace(
        -1.0 + 1.0 / config.grid_size,
        1.0 - 1.0 / config.grid_size,
        config.grid_size,
        device=device,
        dtype=dtype,
    )
    grid_y, grid_x = torch.meshgrid(grid_axis, grid_axis, indexing="ij")
    base = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    return base.expand(batch, -1, -1, -1)


def build_warp_grid(u_pred: Tensor, config: RenoirConfig) -> Tensor:
    disp_x = 2.0 * config.dt * u_pred[:, 0] / config.domain_length
    disp_y = 2.0 * config.dt * u_pred[:, 1] / config.domain_length
    disp = torch.stack([disp_x, disp_y], dim=-1)
    return _sample_grid(config, u_pred.device, u_pred.dtype, u_pred.shape[0]) - disp


def warp_scalar(field: Tensor, u_pred: Tensor, config: RenoirConfig) -> Tensor:
    grid = build_warp_grid(u_pred, config)
    return F.grid_sample(
        field,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )


def transport_prior(phi_t: Tensor, u_pred: Tensor, config: RenoirConfig) -> Tuple[Tensor, Tensor]:
    prior_prob = stabilize_phi(warp_scalar(phi_t, u_pred, config))
    return prior_prob, prob_to_logit(prior_prob)


def interface_band_map(phi: Tensor, config: RenoirConfig, width: Optional[float] = None) -> Tensor:
    band_width = config.archive6_transport_band_width if width is None else width
    return torch.exp(-((phi.float() - 0.5) / band_width) ** 2)


def weighted_mse(pred: Tensor, target: Tensor, weight: Tensor) -> Tensor:
    denom = weight.mean().clamp_min(1.0e-6)
    return torch.mean(weight * (pred - target) ** 2) / denom


def band_iou(pred_phi: Tensor, target_phi: Tensor, config: RenoirConfig) -> float:
    width = config.archive6_transport_band_width
    pred_band = (torch.abs(pred_phi.float() - 0.5) < width).float()
    target_band = (torch.abs(target_phi.float() - 0.5) < width).float()
    intersection = (pred_band * target_band).sum(dim=(-2, -1))
    union = ((pred_band + target_band) > 0).float().sum(dim=(-2, -1)).clamp_min(1.0)
    return float((intersection / union).mean().item())


def phase_centroid(phi: Tensor, config: RenoirConfig) -> Tuple[Tensor, Tensor]:
    weight = phi.float()
    denom = weight.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0e-6)
    x, y = _coordinate_grid(config, phi)
    cx = (weight * x.unsqueeze(0).unsqueeze(0)).sum(dim=(-2, -1), keepdim=True) / denom
    cy = (weight * y.unsqueeze(0).unsqueeze(0)).sum(dim=(-2, -1), keepdim=True) / denom
    return cx.squeeze(-1).squeeze(-1), cy.squeeze(-1).squeeze(-1)


def centroid_displacement_error(
    phi_t: Tensor,
    phi_pred: Tensor,
    phi_gt: Tensor,
    config: RenoirConfig,
) -> float:
    cx0, cy0 = phase_centroid(phi_t, config)
    cxp, cyp = phase_centroid(phi_pred, config)
    cxg, cyg = phase_centroid(phi_gt, config)
    disp_pred = torch.cat([cxp - cx0, cyp - cy0], dim=1)
    disp_gt = torch.cat([cxg - cx0, cyg - cy0], dim=1)
    return float(torch.sqrt(torch.mean((disp_pred - disp_gt) ** 2)).item())


def rmse(a: Tensor, b: Tensor) -> float:
    return float(torch.sqrt(torch.mean((a - b) ** 2)).item())


def ssim_per_image(
    pred: Tensor,
    target: Tensor,
    window: int = 7,
    c1: float = 0.01 ** 2,
    c2: float = 0.03 ** 2,
) -> Tensor:
    pad = window // 2
    mu_x = F.avg_pool2d(pred, window, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, window, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(pred * pred, window, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(target * target, window, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(pred * target, window, stride=1, padding=pad) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return (num / (den + 1.0e-8)).mean(dim=(1, 2, 3))


def ssim_metric(pred: Tensor, target: Tensor) -> float:
    return float(ssim_per_image(pred, target).mean().item())


def archive6_phi_loss_from_logits(
    pred_phi_logit: Tensor,
    target_phi: Tensor,
    config: RenoirConfig,
) -> Tensor:
    pred_prob = torch.sigmoid(pred_phi_logit.float())
    target = target_phi.float()
    bce = F.binary_cross_entropy_with_logits(pred_phi_logit.float(), target)
    mse = F.mse_loss(pred_prob, target)
    area = phase_fraction_abs_error(pred_prob, target)
    return bce + config.archive6_phi_mse_weight * mse + config.archive6_phi_area_weight * area


def archive6_latent_recon_loss(pred_phi: Tensor, target_phi: Tensor, config: RenoirConfig) -> Tensor:
    if config.archive6_latent_recon_weight <= 0.0:
        return pred_phi.new_zeros(())
    pred_prob = safe_prob(pred_phi.float())
    target = target_phi.float()
    return config.archive6_latent_recon_weight * F.mse_loss(pred_prob, target)


def archive6_phi_ssim_loss(pred_phi: Tensor, target_phi: Tensor, config: RenoirConfig) -> Tensor:
    if config.archive6_latent_ssim_weight <= 0.0:
        return pred_phi.new_zeros(())
    return config.archive6_latent_ssim_weight * (
        1.0 - ssim_per_image(pred_phi, target_phi).mean()
    )


def archive6_transport_aux_loss(
    phi_pred: Tensor,
    phi_target: Tensor,
    transport_prior_prob: Tensor,
    phi_t: Tensor,
    config: RenoirConfig,
) -> Tensor:
    loss = phi_pred.new_zeros(())
    if config.archive6_transport_loss_weight > 0.0:
        loss = loss + config.archive6_transport_loss_weight * F.mse_loss(
            phi_pred,
            transport_prior_prob,
        )
    if config.archive6_interface_band_weight > 0.0:
        band = interface_band_map(phi_target, config)
        loss = loss + config.archive6_interface_band_weight * weighted_mse(
            phi_pred,
            phi_target,
            band,
        )
    if config.archive6_centroid_weight > 0.0:
        cx0, cy0 = phase_centroid(phi_t, config)
        cxp, cyp = phase_centroid(phi_pred, config)
        cxg, cyg = phase_centroid(phi_target, config)
        pred_disp = torch.cat([cxp - cx0, cyp - cy0], dim=1)
        gt_disp = torch.cat([cxg - cx0, cyg - cy0], dim=1)
        loss = loss + config.archive6_centroid_weight * F.mse_loss(pred_disp, gt_disp)
    return loss


def archive6_transport_diagnostics(
    phi_t: Tensor,
    phi_pred: Tensor,
    phi_target: Tensor,
    transport_prior_prob: Tensor,
    config: RenoirConfig,
) -> Dict[str, float]:
    band = interface_band_map(phi_target, config)
    return {
        "transport_consistency_mse": float(F.mse_loss(phi_pred, transport_prior_prob).item()),
        "interface_band_mse": float(weighted_mse(phi_pred, phi_target, band).item()),
        "interface_band_iou": band_iou(phi_pred, phi_target, config),
        "centroid_displacement_error": centroid_displacement_error(
            phi_t,
            phi_pred,
            phi_target,
            config,
        ),
    }


def archive6_two_phase_state_recon_loss(
    recon_u: Tensor,
    recon_phi_logit: Tensor,
    target_u: Tensor,
    target_phi: Tensor,
    u_weight: float,
    phi_weight: float,
    ssim_weight: float,
    config: RenoirConfig,
) -> Tensor:
    recon_phi = torch.sigmoid(recon_phi_logit.float())
    loss = recon_u.new_zeros(())
    if u_weight > 0.0:
        loss = loss + u_weight * F.mse_loss(recon_u, target_u)
    if phi_weight > 0.0:
        loss = loss + phi_weight * archive6_phi_loss_from_logits(
            recon_phi_logit,
            target_phi,
            config,
        )
    if ssim_weight > 0.0:
        loss = loss + ssim_weight * (1.0 - ssim_per_image(recon_phi, target_phi).mean())
    return loss


def archive6_single_state_recon_loss(
    recon_u: Tensor,
    target_u: Tensor,
    weight: float,
    ssim_weight: float,
) -> Tensor:
    loss = recon_u.new_zeros(())
    if weight > 0.0:
        loss = loss + weight * F.mse_loss(recon_u, target_u)
    if ssim_weight > 0.0:
        loss = loss + ssim_weight * (
            1.0 - ssim_per_image(speed_image(recon_u), speed_image(target_u)).mean()
        )
    return loss


def single_velocity_delta_loss(
    u_pred: Tensor,
    u_target: Tensor,
    u_current: Tensor,
    weight: float,
) -> Tensor:
    if weight <= 0.0:
        return u_pred.new_zeros(())
    delta_pred = u_pred - u_current
    delta_target = u_target - u_current
    return weight * F.mse_loss(delta_pred, delta_target)


def single_velocity_vorticity_loss(
    u_pred: Tensor,
    u_target: Tensor,
    weight: float,
    config: RenoirConfig,
) -> Tensor:
    if weight <= 0.0:
        return u_pred.new_zeros(())
    return weight * F.mse_loss(curl(u_pred, config), curl(u_target, config))


def single_velocity_divergence_penalty(
    u_pred: Tensor,
    weight: float,
    config: RenoirConfig,
) -> Tensor:
    if weight <= 0.0:
        return u_pred.new_zeros(())
    return weight * torch.mean(div(u_pred, config) ** 2)


def single_velocity_multiscale_loss(
    u_pred: Tensor,
    u_target: Tensor,
    weight: float,
) -> Tensor:
    if weight <= 0.0:
        return u_pred.new_zeros(())
    loss = u_pred.new_zeros(())
    for scale in (1, 2, 4):
        if scale == 1:
            pred_s = u_pred
            target_s = u_target
        else:
            pred_s = F.avg_pool2d(u_pred, kernel_size=scale, stride=scale)
            target_s = F.avg_pool2d(u_target, kernel_size=scale, stride=scale)
        loss = loss + F.mse_loss(pred_s, target_s)
    return weight * (loss / 3.0)


def single_velocity_gradient_loss(
    u_pred: Tensor,
    u_target: Tensor,
    weight: float,
    config: RenoirConfig,
) -> Tensor:
    if weight <= 0.0:
        return u_pred.new_zeros(())
    grad_loss = (
        F.mse_loss(ddx(u_pred[:, 0:1], config), ddx(u_target[:, 0:1], config))
        + F.mse_loss(ddy(u_pred[:, 0:1], config), ddy(u_target[:, 0:1], config))
        + F.mse_loss(ddx(u_pred[:, 1:2], config), ddx(u_target[:, 1:2], config))
        + F.mse_loss(ddy(u_pred[:, 1:2], config), ddy(u_target[:, 1:2], config))
    )
    return weight * 0.25 * grad_loss


def archive6_state_recon_diagnostics(
    current_u_pred: Tensor,
    current_phi_pred: Optional[Tensor],
    current_u_gt: Tensor,
    current_phi_gt: Optional[Tensor],
    next_u_recon: Tensor,
    next_phi_recon: Optional[Tensor],
    next_u_gt: Tensor,
    next_phi_gt: Optional[Tensor],
) -> Dict[str, float]:
    return {
        "current_u_rmse": rmse(current_u_pred, current_u_gt),
        "current_phi_rmse": (
            rmse(current_phi_pred, current_phi_gt)
            if current_phi_pred is not None and current_phi_gt is not None
            else float("nan")
        ),
        "current_phi_ssim": (
            ssim_metric(current_phi_pred, current_phi_gt)
            if current_phi_pred is not None and current_phi_gt is not None
            else float("nan")
        ),
        "next_recon_u_rmse": rmse(next_u_recon, next_u_gt),
        "next_recon_phi_rmse": (
            rmse(next_phi_recon, next_phi_gt)
            if next_phi_recon is not None and next_phi_gt is not None
            else float("nan")
        ),
        "next_recon_phi_ssim": (
            ssim_metric(next_phi_recon, next_phi_gt)
            if next_phi_recon is not None and next_phi_gt is not None
            else float("nan")
        ),
    }


def expand_scalar_channel(values: Tensor, grid_size: int) -> Tensor:
    return values.reshape(-1, 1, 1, 1).expand(-1, 1, grid_size, grid_size)


def make_single_time_features(
    time_values: Tensor,
    config: RenoirConfig,
    normalize_by: float = 1.0,
) -> Tensor:
    norm_scale = max(float(normalize_by), 1.0e-6)
    t_norm = expand_scalar_channel(time_values.float() / norm_scale, config.grid_size)
    sin_t = expand_scalar_channel(
        torch.sin(config.single_time_omega * time_values.float()),
        config.grid_size,
    )
    cos_t = expand_scalar_channel(
        torch.cos(config.single_time_omega * time_values.float()),
        config.grid_size,
    )
    return torch.cat([t_norm, sin_t, cos_t], dim=1)


def single_phase_direct_features(u: Tensor, time_feat: Tensor, config: RenoirConfig) -> Tensor:
    cu = convective_term(u, config)
    return torch.cat([u, cu, time_feat], dim=1)


def single_phase_lhs(u: Tensor, config: RenoirConfig) -> Tensor:
    return u - config.dt * config.single_nu * lap(u, config)


def discrete_single_rhs(u_n: Tensor, u_next: Tensor, config: RenoirConfig) -> Tensor:
    return (single_phase_lhs(u_next, config) - u_n) / config.dt


def mixture_rho_mu(phi: Tensor, config: RenoirConfig) -> Tuple[Tensor, Tensor]:
    rho = config.rho_l * phi + config.rho_g * (1.0 - phi)
    mu = config.mu_l * phi + config.mu_g * (1.0 - phi)
    return rho, mu


def phase_forcing(phi: Tensor, config: RenoirConfig) -> Tensor:
    gx = ddx(phi, config)
    gy = ddy(phi, config)
    kappa = -lap(phi, config)
    f_sigma = config.sigma * torch.cat([kappa * gx, kappa * gy], dim=1)
    f_buoy = torch.cat([torch.zeros_like(phi), config.buoy * (phi - 0.5)], dim=1)
    return f_sigma + f_buoy


def teacher_grouped_rhs(u: Tensor, phi: Tensor, config: RenoirConfig) -> Tensor:
    rho, _ = mixture_rho_mu(phi, config)
    return -rho * convective_term(u, config) + phase_forcing(phi, config)


def two_phase_lhs(u: Tensor, phi: Tensor, config: RenoirConfig) -> Tensor:
    rho, mu = mixture_rho_mu(phi, config)
    return rho * u - config.dt * mu * lap(u, config)


def two_phase_direct_features(u: Tensor, phi: Tensor, config: RenoirConfig) -> Tensor:
    gx = ddx(phi, config)
    gy = ddy(phi, config)
    cu = convective_term(u, config)
    return torch.cat([u, phi, gx, gy, cu], dim=1)


def split_two_phase_state(state: Tensor, config: RenoirConfig) -> Tuple[Tensor, Tensor]:
    u = stabilize_velocity(project_div_free(state[:, :2], config), config)
    phi = stabilize_phi(torch.sigmoid(state[:, 2:3]))
    return u, phi


def single_phase_resolvent_step(
    u_n: Tensor,
    g_n: Tensor,
    config: RenoirConfig,
    return_trace: bool = False,
) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
    beta = config.dt * config.single_nu / (config.dx * config.dx)
    rhs = u_n + config.dt * g_n
    u = u_n.clone()
    iterates = [u.clone()] if return_trace else None
    for _ in range(config.resolvent_iters):
        _, left, right, up, down = _replicate_neighbors(u)
        nb = left + right + up + down
        u = (rhs + beta * nb) / (1.0 + 4.0 * beta)
        if return_trace:
            iterates.append(u.clone())
    u_final = project_div_free(u, config)
    if return_trace:
        return u_final, {
            "rhs_term": rhs,
            "lhs_term": single_phase_lhs(u_final, config),
            "iterates": torch.stack(iterates, dim=1),
        }
    return u_final


def resolvent_step(
    u_n: Tensor,
    g_n: Tensor,
    phi_n: Tensor,
    config: RenoirConfig,
    return_trace: bool = False,
) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
    rho, mu = mixture_rho_mu(phi_n, config)
    beta = config.dt * mu / (config.dx * config.dx)
    rhs = torch.nan_to_num(rho * u_n + config.dt * g_n, nan=0.0, posinf=0.0, neginf=0.0)
    u = u_n.clone()
    iterates = [u.clone()] if return_trace else None
    for _ in range(config.resolvent_iters):
        _, left, right, up, down = _replicate_neighbors(u)
        nb = left + right + up + down
        u = (rhs + beta * nb) / (rho + 4.0 * beta)
        if return_trace:
            iterates.append(u.clone())
    u_final = stabilize_velocity(project_div_free(u, config), config)
    if return_trace:
        return u_final, {
            "rhs_term": rhs,
            "lhs_term": two_phase_lhs(u_final, phi_n, config),
            "iterates": torch.stack(iterates, dim=1),
            "rho": rho,
            "mu": mu,
        }
    return u_final


def advect_phi(phi: Tensor, u: Tensor, config: RenoirConfig) -> Tensor:
    ux = u[:, 0:1]
    uy = u[:, 1:2]
    phi_new = phi - config.dt * (ux * ddx(phi, config) + uy * ddy(phi, config))
    return stabilize_phi(phi_new)


def latent_resolvent_step(
    z_n: Tensor,
    rhs: Tensor,
    config: RenoirConfig,
    latent_nu: Optional[Tensor | float] = None,
    return_trace: bool = False,
) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
    if latent_nu is None:
        latent_nu_tensor = z_n.new_full((1, 1, 1, 1), float(config.latent_nu))
    elif torch.is_tensor(latent_nu):
        latent_nu_tensor = latent_nu.to(device=z_n.device, dtype=z_n.dtype)
        if latent_nu_tensor.dim() == 0:
            latent_nu_tensor = latent_nu_tensor.view(1, 1, 1, 1)
        elif latent_nu_tensor.dim() == 1:
            latent_nu_tensor = latent_nu_tensor.view(-1, 1, 1, 1)
        elif latent_nu_tensor.dim() != 4:
            raise ValueError(f"latent_nu tensor must be scalar, [B], or [B,1,1,1], got {tuple(latent_nu_tensor.shape)}")
    else:
        latent_nu_tensor = z_n.new_full((1, 1, 1, 1), float(latent_nu))
    if latent_nu_tensor.shape[0] == 1 and z_n.shape[0] > 1:
        latent_nu_tensor = latent_nu_tensor.expand(z_n.shape[0], -1, -1, -1)
    beta = config.dt * latent_nu_tensor / (config.latent_dx * config.latent_dx)
    z = z_n.clone()
    iterates = [z.clone()] if return_trace else None
    for _ in range(config.resolvent_iters):
        _, left, right, up, down = _replicate_neighbors(z)
        nb = left + right + up + down
        z = (rhs + beta * nb) / (1.0 + 4.0 * beta)
        if return_trace:
            iterates.append(z.clone())
    if return_trace:
        return z, {
            "iterates": torch.stack(iterates, dim=1),
            "lhs_term": z - config.dt * latent_nu_tensor * latent_lap(z, config),
        }
    return z


class LatentConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class LatentStateEncoder(nn.Module):
    def __init__(self, in_channels: int, latent_channels: int, latent_hw: int) -> None:
        super().__init__()
        self.latent_hw = latent_hw
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, latent_channels, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, state: Tensor) -> Tensor:
        small = F.interpolate(
            state,
            size=(self.latent_hw, self.latent_hw),
            mode="bilinear",
            align_corners=False,
        )
        return self.net(small)


class Archive6StateDecoder(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        out_channels: int,
        base_channels: int = 24,
    ) -> None:
        super().__init__()
        hidden = max(16, base_channels)
        self.phi_head = None
        self.stem = nn.Sequential(
            nn.Conv2d(latent_channels, hidden, 3, padding=1),
            nn.GELU(),
        )
        self.up1 = LatentConvBlock(hidden, hidden)
        self.up2 = LatentConvBlock(hidden, hidden)
        self.refine = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
        )
        self.velocity_head = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 2, 3, padding=1),
        )
        if out_channels != 2:
            self.phi_head = nn.Sequential(
                nn.Conv2d(hidden, hidden, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(hidden, 1, 3, padding=1),
            )

    def forward(self, latent: Tensor, out_hw: Tuple[int, int]) -> Tensor:
        x = self.stem(latent)
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.up1(x)
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.up2(x)
        if x.shape[-2:] != out_hw:
            x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        x = self.refine(x)
        vel = self.velocity_head(x)
        if self.phi_head is None:
            return vel
        phi = self.phi_head(x)
        return torch.cat([vel, phi], dim=1)


class Archive6FieldDecoder(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        out_channels: int,
        base_channels: int = 24,
    ) -> None:
        super().__init__()
        hidden = max(16, base_channels)
        self.stem = nn.Sequential(
            nn.Conv2d(latent_channels, hidden, 3, padding=1),
            nn.GELU(),
        )
        self.up1 = LatentConvBlock(hidden, hidden)
        self.up2 = LatentConvBlock(hidden, hidden)
        self.refine = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
        )
        self.out = nn.Conv2d(hidden, out_channels, 3, padding=1)

    def forward(self, latent: Tensor, out_hw: Tuple[int, int]) -> Tensor:
        x = self.stem(latent)
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.up1(x)
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.up2(x)
        if x.shape[-2:] != out_hw:
            x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        x = self.refine(x)
        return self.out(x)


class Archive6StatePredictor(nn.Module):
    def __init__(
        self,
        state_channels: int,
        feature_channels: int,
        out_channels: int,
        config: Optional[RenoirConfig] = None,
    ) -> None:
        super().__init__()
        self.config = config or RenoirConfig()
        self.state_channels = state_channels
        self.latent_channels = self.config.latent_channels
        self.latent_hw = self.config.latent_hw
        self.encoder = LatentStateEncoder(
            state_channels,
            self.config.latent_channels,
            self.config.latent_hw,
        )
        self.feature_proj = nn.Sequential(
            nn.Conv2d(feature_channels, self.config.latent_channels, 3, padding=1),
            nn.GELU(),
        )
        self.shared = LatentConvBlock(
            self.config.latent_channels,
            self.config.latent_channels,
        )
        self.rhs_head = nn.Conv2d(
            self.config.latent_channels,
            self.config.latent_channels,
            3,
            padding=1,
        )
        if self.config.archive6_use_split_latent and state_channels == 3:
            u_in = (
                self.config.archive6_u_latent_channels
                + self.config.archive6_shared_latent_channels
            )
            phi_in = (
                self.config.archive6_phi_latent_channels
                + self.config.archive6_shared_latent_channels
            )
            self.velocity_decoder = Archive6FieldDecoder(u_in, 2)
            self.phi_decoder = Archive6FieldDecoder(phi_in, 1)
            self.state_recon_velocity_decoder = Archive6FieldDecoder(u_in, 2)
            self.state_recon_phi_decoder = Archive6FieldDecoder(phi_in, 1)
            self.decoder = None
            self.recon_decoder = None
        else:
            self.decoder = Archive6StateDecoder(self.config.latent_channels, out_channels)
            self.recon_decoder = Archive6StateDecoder(self.config.latent_channels, out_channels)

    def encode_state(self, state_t: Tensor) -> Tensor:
        return self.encoder(state_t)

    def split_latent(self, latent: Tensor) -> Dict[str, Tensor]:
        if not self.config.archive6_use_split_latent or self.state_channels != 3:
            return {"u": latent, "phi": latent, "shared": latent}
        z_u, z_phi, z_shared = torch.split(
            latent,
            [
                self.config.archive6_u_latent_channels,
                self.config.archive6_phi_latent_channels,
                self.config.archive6_shared_latent_channels,
            ],
            dim=1,
        )
        return {
            "u": torch.cat([z_u, z_shared], dim=1),
            "phi": torch.cat([z_phi, z_shared], dim=1),
            "shared": z_shared,
        }

    def decode_state_reconstruction(
        self,
        latent: Tensor,
        out_hw: Tuple[int, int],
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        if self.config.archive6_use_split_latent and self.state_channels == 3:
            parts = self.split_latent(latent)
            vel_raw = self.state_recon_velocity_decoder(parts["u"], out_hw)
            phi_raw = self.state_recon_phi_decoder(parts["phi"], out_hw)
            raw = torch.cat([vel_raw, phi_raw], dim=1)
        else:
            raw = self.recon_decoder(latent, out_hw)
        if self.state_channels == 3:
            recon_u, recon_phi = split_two_phase_state(raw, self.config)
            return raw, recon_u, recon_phi
        recon_u = stabilize_velocity(
            project_div_free(raw, self.config),
            self.config,
            clip=self.config.single_phase_speed_clip,
        )
        return raw, recon_u, None

    def decode_predictive_update(self, latent: Tensor, out_hw: Tuple[int, int]) -> Tensor:
        if self.config.archive6_use_split_latent and self.state_channels == 3:
            parts = self.split_latent(latent)
            delta_u = self.velocity_decoder(parts["u"], out_hw)
            phi_correction = self.phi_decoder(parts["phi"], out_hw)
            return torch.cat([delta_u, phi_correction], dim=1)
        return self.decoder(latent, out_hw)

    def forward_raw(
        self,
        state_t: Tensor,
        features: Tensor,
        capture_resolvent: bool = False,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        latent_state = self.encode_state(state_t)
        feature_state = F.interpolate(
            self.feature_proj(features),
            size=(self.latent_hw, self.latent_hw),
            mode="bilinear",
            align_corners=False,
        )
        z_t = latent_state + feature_state
        current_state_recon_raw, current_state_recon_u, current_state_recon_phi = (
            self.decode_state_reconstruction(z_t, state_t.shape[-2:])
        )
        activation = self.shared(z_t)
        learned_rhs = self.rhs_head(activation)
        rhs = z_t + self.config.dt * learned_rhs
        if capture_resolvent:
            z_next, latent_trace = latent_resolvent_step(
                z_t,
                rhs,
                self.config,
                return_trace=True,
            )
        else:
            z_next = latent_resolvent_step(z_t, rhs, self.config)
            latent_trace = None
        next_state_recon_raw, next_state_recon_u, next_state_recon_phi = (
            self.decode_state_reconstruction(z_next, state_t.shape[-2:])
        )
        delta_state = self.decode_predictive_update(z_next, state_t.shape[-2:])
        if self.state_channels == 3:
            state_u = state_t[:, :2]
            state_phi = state_t[:, 2:3]
            phi_logit_t = prob_to_logit(state_phi)
            delta_u = delta_state[:, :2]
            phi_correction = delta_state[:, 2:3]
            u_pred = stabilize_velocity(
                project_div_free(state_u + delta_u, self.config),
                self.config,
            )
            prior_prob, prior_logit = transport_prior(state_phi, u_pred, self.config)
            if self.config.archive6_use_transport_prior:
                phi_logit_next = prior_logit + phi_correction
            else:
                phi_logit_next = phi_logit_t + phi_correction
            raw_next = torch.cat([state_u + delta_u, phi_logit_next], dim=1)
        else:
            raw_next = stabilize_velocity(
                project_div_free(state_t + delta_state, self.config),
                self.config,
                clip=self.config.single_phase_speed_clip,
            )
            u_pred = raw_next
            prior_prob = None
            prior_logit = None
            phi_correction = None
        reencoded_current_state = self.encode_state(
            torch.cat([current_state_recon_u, current_state_recon_phi], dim=1)
            if self.state_channels == 3
            else current_state_recon_u
        )
        reencoded_next_state = self.encode_state(
            torch.cat([next_state_recon_u, next_state_recon_phi], dim=1)
            if self.state_channels == 3
            else next_state_recon_u
        )
        aux: Dict[str, Any] = {
            "activation": activation,
            "raw_activation": activation,
            "latent_state_only": latent_state,
            "latent_feature_state": feature_state,
            "raw_encoder_input": state_t,
            "raw_z_t": z_t,
            "raw_learned_rhs": learned_rhs,
            "raw_rhs": rhs,
            "raw_z_next": z_next,
            "latent_rhs": rhs,
            "latent_lhs": z_next - self.config.dt * self.config.latent_nu * latent_lap(z_next, self.config),
            "delta_state": delta_state,
            "current_state_recon_raw": current_state_recon_raw,
            "current_state_recon_u": current_state_recon_u,
            "current_state_recon_phi": current_state_recon_phi,
            "next_state_recon_raw": next_state_recon_raw,
            "next_state_recon_u": next_state_recon_u,
            "next_state_recon_phi": next_state_recon_phi,
            "reencoded_current_state": reencoded_current_state,
            "reencoded_next_state": reencoded_next_state,
            "u_transport_pred": u_pred if self.state_channels == 3 else None,
            "phi_transport_prior_prob": prior_prob if self.state_channels == 3 else None,
            "phi_transport_prior_logit": prior_logit if self.state_channels == 3 else None,
            "phi_correction": phi_correction if self.state_channels == 3 else None,
            "latent_partition_sizes": (
                {
                    "u": self.config.archive6_u_latent_channels,
                    "phi": self.config.archive6_phi_latent_channels,
                    "shared": self.config.archive6_shared_latent_channels,
                }
                if self.config.archive6_use_split_latent and self.state_channels == 3
                else None
            ),
            "raw_output": raw_next,
            "raw_decoder_output": raw_next,
        }
        if capture_resolvent and latent_trace is not None:
            aux["z_iterates"] = latent_trace["iterates"]
            aux["raw_z_iterates"] = latent_trace["iterates"]
        return raw_next, aux

    def explain(
        self,
        state_t: Tensor,
        features: Tensor,
        target_state: Optional[Tensor] = None,
        capture_resolvent: bool = False,
    ) -> Dict[str, Any]:
        raw_next, aux = self.forward_raw(
            state_t,
            features,
            capture_resolvent=capture_resolvent,
        )
        aux["input_features"] = features
        aux["output"] = raw_next
        if target_state is not None:
            aux["target_state"] = target_state
            if self.state_channels == 3:
                _, phi_pred = split_two_phase_state(raw_next, self.config)
                aux["phi_transport_diag"] = archive6_transport_diagnostics(
                    state_t[:, 2:3],
                    phi_pred,
                    target_state[:, 2:3],
                    aux["phi_transport_prior_prob"],
                    self.config,
                )
                aux["state_recon_diag"] = archive6_state_recon_diagnostics(
                    aux["current_state_recon_u"],
                    aux["current_state_recon_phi"],
                    state_t[:, :2],
                    state_t[:, 2:3],
                    aux["next_state_recon_u"],
                    aux["next_state_recon_phi"],
                    target_state[:, :2],
                    target_state[:, 2:3],
                )
            else:
                aux["state_recon_diag"] = {
                    "current_u_rmse": rmse(aux["current_state_recon_u"], state_t),
                    "next_recon_u_rmse": rmse(aux["next_state_recon_u"], target_state),
                    "latent_consistency_rmse": float(
                        torch.sqrt(
                            torch.mean(
                                (aux["reencoded_next_state"] - aux["raw_z_next"]) ** 2
                            )
                        ).item()
                    ),
                }
            aux["latent_consistency_rmse"] = float(
                torch.sqrt(torch.mean((aux["reencoded_next_state"] - aux["raw_z_next"]) ** 2)).item()
            )
            aux["current_latent_consistency_rmse"] = float(
                torch.sqrt(torch.mean((aux["reencoded_current_state"] - aux["raw_z_t"]) ** 2)).item()
            )
        return aux

    def forward(self, state_t: Tensor, features: Tensor) -> Tensor:
        raw_next, _ = self.forward_raw(state_t, features)
        return raw_next


def build_single_phase_archive6(config: Optional[RenoirConfig] = None) -> Archive6StatePredictor:
    return Archive6StatePredictor(2, 7, 2, config=config)


def build_two_phase_archive6(config: Optional[RenoirConfig] = None) -> Archive6StatePredictor:
    return Archive6StatePredictor(3, 7, 3, config=config)


def archive6_single_phase_loss(
    model: Archive6StatePredictor,
    state_t: Tensor,
    features: Tensor,
    target_state: Tensor,
    config: Optional[RenoirConfig] = None,
) -> Tuple[Tensor, Dict[str, Any]]:
    cfg = config or model.config
    raw_next, aux = model.forward_raw(state_t, features)
    u_pred = stabilize_velocity(
        project_div_free(raw_next, cfg),
        cfg,
        clip=cfg.single_phase_speed_clip,
    )
    loss = F.mse_loss(u_pred, target_state)
    if cfg.archive6_single_speed_ssim_weight > 0.0:
        loss = loss + cfg.archive6_single_speed_ssim_weight * (
            1.0 - ssim_per_image(speed_image(u_pred), speed_image(target_state)).mean()
        )
    loss = loss + single_velocity_delta_loss(
        u_pred,
        target_state,
        state_t,
        cfg.archive6_single_delta_u_weight,
    )
    loss = loss + single_velocity_vorticity_loss(
        u_pred,
        target_state,
        cfg.archive6_single_vorticity_weight,
        cfg,
    )
    loss = loss + single_velocity_divergence_penalty(
        u_pred,
        cfg.archive6_single_divergence_weight,
        cfg,
    )
    loss = loss + single_velocity_multiscale_loss(
        u_pred,
        target_state,
        cfg.archive6_single_multiscale_weight,
    )
    loss = loss + single_velocity_gradient_loss(
        u_pred,
        target_state,
        cfg.archive6_single_gradient_weight,
        cfg,
    )
    if cfg.archive6_use_state_recon:
        loss = loss + archive6_single_state_recon_loss(
            aux["current_state_recon_u"],
            state_t,
            cfg.archive6_single_state_recon_weight,
            cfg.archive6_single_speed_ssim_weight,
        )
        loss = loss + archive6_single_state_recon_loss(
            aux["next_state_recon_u"],
            target_state,
            cfg.archive6_single_next_recon_weight,
            cfg.archive6_single_speed_ssim_weight,
        )
    if cfg.archive6_latent_consistency_weight > 0.0:
        loss = loss + cfg.archive6_latent_consistency_weight * F.mse_loss(
            aux["reencoded_next_state"],
            aux["raw_z_next"],
        )
    if cfg.archive6_current_latent_consistency_weight > 0.0:
        loss = loss + cfg.archive6_current_latent_consistency_weight * F.mse_loss(
            aux["reencoded_current_state"],
            aux["raw_z_t"],
        )
    return loss, {
        "raw_next": raw_next,
        "u_pred": u_pred,
        "aux": aux,
    }


def archive6_two_phase_loss(
    model: Archive6StatePredictor,
    state_t: Tensor,
    features: Tensor,
    target_state: Tensor,
    config: Optional[RenoirConfig] = None,
) -> Tuple[Tensor, Dict[str, Any]]:
    cfg = config or model.config
    raw_next, aux = model.forward_raw(state_t, features)
    u_t = state_t[:, :2]
    phi_t = state_t[:, 2:3]
    u_target = target_state[:, :2]
    phi_target = target_state[:, 2:3]
    u_pred, phi_pred = split_two_phase_state(raw_next, cfg)
    phi_logit = raw_next[:, 2:3]
    loss = cfg.archive6_velocity_weight * F.mse_loss(u_pred, u_target)
    loss = loss + archive6_phi_loss_from_logits(phi_logit, phi_target, cfg)
    loss = loss + archive6_latent_recon_loss(phi_pred, phi_target, cfg)
    loss = loss + archive6_phi_ssim_loss(phi_pred, phi_target, cfg)
    loss = loss + archive6_transport_aux_loss(
        phi_pred,
        phi_target,
        aux["phi_transport_prior_prob"],
        phi_t,
        cfg,
    )
    if cfg.archive6_use_state_recon:
        loss = loss + archive6_two_phase_state_recon_loss(
            aux["current_state_recon_u"],
            aux["current_state_recon_raw"][:, 2:3],
            u_t,
            phi_t,
            cfg.archive6_state_recon_u_weight,
            cfg.archive6_state_recon_phi_weight,
            cfg.archive6_state_recon_ssim_weight,
            cfg,
        )
        loss = loss + archive6_two_phase_state_recon_loss(
            aux["next_state_recon_u"],
            aux["next_state_recon_raw"][:, 2:3],
            u_target,
            phi_target,
            cfg.archive6_next_state_recon_u_weight,
            cfg.archive6_next_state_recon_phi_weight,
            cfg.archive6_next_state_recon_ssim_weight,
            cfg,
        )
    if cfg.archive6_latent_consistency_weight > 0.0:
        loss = loss + cfg.archive6_latent_consistency_weight * F.mse_loss(
            aux["reencoded_next_state"],
            aux["raw_z_next"],
        )
    if cfg.archive6_current_latent_consistency_weight > 0.0:
        loss = loss + cfg.archive6_current_latent_consistency_weight * F.mse_loss(
            aux["reencoded_current_state"],
            aux["raw_z_t"],
        )
    return loss, {
        "raw_next": raw_next,
        "u_pred": u_pred,
        "phi_pred": phi_pred,
        "phi_logit": phi_logit,
        "aux": aux,
    }


def rollout_archive6(
    model: Archive6StatePredictor,
    initial_state: Tensor,
    num_steps: int,
    feature_fn: Callable[[Tensor, int], Tensor],
) -> Tensor:
    state = initial_state.clone()
    traj = [state.clone()]
    for step_idx in range(num_steps):
        features = feature_fn(state, step_idx)
        raw_next, _ = model.forward_raw(state, features)
        if state.shape[1] == 3:
            u_next, phi_next = split_two_phase_state(raw_next, model.config)
            state = torch.cat([u_next, phi_next], dim=1)
        else:
            state = stabilize_velocity(
                project_div_free(raw_next, model.config),
                model.config,
                clip=model.config.single_phase_speed_clip,
            )
        traj.append(state.clone())
    return torch.stack(traj, dim=1)


def rollout_two_phase_archive6(
    model: Archive6StatePredictor,
    initial_u: Tensor,
    initial_phi: Tensor,
    num_steps: int,
) -> Tensor:
    initial_state = torch.cat([initial_u, initial_phi], dim=1)
    return rollout_archive6(
        model,
        initial_state,
        num_steps,
        lambda state, _step: two_phase_direct_features(
            state[:, :2],
            state[:, 2:3],
            model.config,
        ),
    )


def rollout_single_phase_archive6(
    model: Archive6StatePredictor,
    initial_u: Tensor,
    time_values: Tensor,
    normalize_by: float,
) -> Tensor:
    if time_values.numel() < 1:
        raise ValueError("time_values must contain at least one entry")
    return rollout_archive6(
        model,
        initial_u,
        int(time_values.numel()),
        lambda state, step: torch.cat(
            [
                state,
                convective_term(state, model.config),
                make_single_time_features(
                    time_values[step : step + 1].to(state.device, state.dtype),
                    model.config,
                    normalize_by=normalize_by,
                ),
            ],
            dim=1,
        ),
    )


__all__ = [
    "Archive6StatePredictor",
    "RenoirConfig",
    "advect_phi",
    "archive6_phi_loss_from_logits",
    "archive6_single_phase_loss",
    "archive6_two_phase_loss",
    "build_single_phase_archive6",
    "build_two_phase_archive6",
    "convective_term",
    "div",
    "make_single_time_features",
    "mixture_rho_mu",
    "phase_forcing",
    "project_div_free",
    "resolvent_step",
    "rollout_archive6",
    "rollout_single_phase_archive6",
    "rollout_two_phase_archive6",
    "single_phase_direct_features",
    "single_phase_resolvent_step",
    "split_two_phase_state",
    "stabilize_phi",
    "stabilize_velocity",
    "teacher_grouped_rhs",
    "two_phase_direct_features",
]
