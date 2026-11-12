from __future__ import annotations

from defense_paths import repo_path, data_path

import base64
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import csv
import json
import math
import os
import random
import re
import shutil
from typing import Iterable
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import imageio.v2 as imageio
except Exception:  # pragma: no cover
    imageio = None


try:
    _BILINEAR = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover
    _BILINEAR = Image.BILINEAR


EPS = 1e-4
_INT_PATTERN = re.compile(r"\d+")
SSIM_WINDOW_SIZE = 11
SSIM_K1 = 0.01
SSIM_K2 = 0.03
ROLLOUT_COMPOSITE_RMSE_WEIGHT = 0.35
ROLLOUT_COMPOSITE_SSIM_WEIGHT = 0.65
REPO_ROOT = Path(__file__).resolve().parents[1]


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return default if value is None else int(value)


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return default if value is None else float(value)


def env_bool(name: str, default: bool) -> bool:
    if name not in os.environ:
        return default
    return os.environ[name].strip().lower() in {"1", "true", "yes", "on"}


def _boiling_root_candidates() -> tuple[Path, ...]:
    candidates: list[Path] = []
    env_root = os.environ.get("RENOIR_BOILING_0P1G_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.append(Path.home() / "Desktop" / "2_DEFENSE" / "DATASET_GYUDONG" / "0.1g")
    candidates.append(Path(str(repo_path('DATASET_GYUDONG/0.1g'))))
    return tuple(candidates)


def _first_existing_path(candidates: Iterable[Path], fallback: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return fallback


def _candidate_dataset_paths(env_name: str, suffix: str) -> tuple[Path, ...]:
    candidates: list[Path] = []
    env_value = os.environ.get(env_name)
    if env_value:
        candidates.append(Path(env_value))
    candidates.extend(root / suffix for root in _boiling_root_candidates())
    return tuple(candidates)


DEFAULT_PHASE_PNG_DATASET_DIR = _first_existing_path(
    _candidate_dataset_paths("RENOIR_BOILING_DATASET_DIR", "boiling_analysis_square"),
    REPO_ROOT / "datasets" / "boiling_png" / "boiling_analysis_square",
)
DEFAULT_GT_VTI_DIR = _first_existing_path(
    _candidate_dataset_paths("RENOIR_BOILING_GT_VTI_DIR", "UJ_0.1g_theta=10"),
    REPO_ROOT / "datasets" / "boiling_png" / "UJ_0.1g_theta=10",
)
DEFAULT_GT_VELOCITY_CACHE_DIR = _first_existing_path(
    _candidate_dataset_paths("RENOIR_BOILING_GT_VELOCITY_CACHE_DIR", "UJ_0.1g_theta=10_velocity_square_cache"),
    REPO_ROOT / "datasets" / "boiling_png" / "UJ_0.1g_theta=10_velocity_square_cache",
)


ROI_MODE = os.environ.get("ROI_MODE", "lower_half").strip().lower()
ROI_Y_START_FRAC = env_float("ROI_Y_START_FRAC", 0.5)
ROI_Y_END_FRAC = env_float("ROI_Y_END_FRAC", 1.0)
USE_ROI_LOSS = env_bool("USE_ROI_LOSS", True)
ROI_LOSS_WEIGHT = env_float("ROI_LOSS_WEIGHT", 0.75)
ROI_MSE_LOSS_WEIGHT = env_float("ROI_MSE_LOSS_WEIGHT", 0.25)
ROI_L1_LOSS_WEIGHT = env_float("ROI_L1_LOSS_WEIGHT", 0.0)
ROI_SSIM_LOSS_WEIGHT = env_float("ROI_SSIM_LOSS_WEIGHT", 0.35)
USE_ROI_DYNAMICS_LOSS = env_bool("USE_ROI_DYNAMICS_LOSS", True)
ROI_DELTA_LOSS_WEIGHT = env_float("ROI_DELTA_LOSS_WEIGHT", 0.60)
ROI_PHASE_FRACTION_LOSS_WEIGHT = env_float("ROI_PHASE_FRACTION_LOSS_WEIGHT", 0.20)
ROI_INTERFACE_CENTROID_LOSS_WEIGHT = env_float("ROI_INTERFACE_CENTROID_LOSS_WEIGHT", 0.10)
ROI_EDGE_ENERGY_LOSS_WEIGHT = env_float("ROI_EDGE_ENERGY_LOSS_WEIGHT", 0.05)
ROI_DYNAMICS_LOSS_RESIZE = env_int("ROI_DYNAMICS_LOSS_RESIZE", 192)
USE_GLOBAL_ANCHOR_LOSS = env_bool("USE_GLOBAL_ANCHOR_LOSS", True)
GLOBAL_ANCHOR_LOSS_RESIZE = env_int("GLOBAL_ANCHOR_LOSS_RESIZE", 224)
GLOBAL_PHASE_FRACTION_LOSS_WEIGHT = env_float("GLOBAL_PHASE_FRACTION_LOSS_WEIGHT", 0.35)
GLOBAL_INTERFACE_CENTROID_Y_LOSS_WEIGHT = env_float("GLOBAL_INTERFACE_CENTROID_Y_LOSS_WEIGHT", 0.30)
GLOBAL_TOP_BAND_LOSS_WEIGHT = env_float("GLOBAL_TOP_BAND_LOSS_WEIGHT", 0.35)
TOP_BAND_FRACTION = env_float("TOP_BAND_FRACTION", 0.18)
USE_DETACHED_PERSISTENCE_LOSS = env_bool("USE_DETACHED_PERSISTENCE_LOSS", True)
DETACHED_PERSISTENCE_LOSS_RESIZE = env_int("DETACHED_PERSISTENCE_LOSS_RESIZE", 224)
DETACHED_PERSISTENCE_PHASE_IS_ONE = env_bool("DETACHED_PERSISTENCE_PHASE_IS_ONE", True)
DETACHED_PERSISTENCE_BCE_WEIGHT = env_float("DETACHED_PERSISTENCE_BCE_WEIGHT", 1.00)
DETACHED_PERSISTENCE_MASS_WEIGHT = env_float("DETACHED_PERSISTENCE_MASS_WEIGHT", 0.30)
PRIMARY_COMPOSITE_FULL_RMSE_WEIGHT = env_float("PRIMARY_COMPOSITE_FULL_RMSE_WEIGHT", 0.20)
PRIMARY_COMPOSITE_FULL_SSIM_WEIGHT = env_float("PRIMARY_COMPOSITE_FULL_SSIM_WEIGHT", 0.25)
PRIMARY_COMPOSITE_ROI_RMSE_WEIGHT = env_float("PRIMARY_COMPOSITE_ROI_RMSE_WEIGHT", 0.20)
PRIMARY_COMPOSITE_ROI_SSIM_WEIGHT = env_float("PRIMARY_COMPOSITE_ROI_SSIM_WEIGHT", 0.35)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_temporal_key(path: Path) -> tuple[object, ...]:
    ints = tuple(int(token) for token in _INT_PATTERN.findall(path.stem))
    if ints:
        return (0, ints, path.name.lower())
    return (1, tuple(), path.name.lower())


def ordered_png_files(dataset_dir: Path, image_ext: str) -> list[Path]:
    suffix = image_ext.lower()
    files = [path for path in dataset_dir.iterdir() if path.is_file() and path.suffix.lower() == suffix]
    files.sort(key=stable_temporal_key)
    if not files:
        raise FileNotFoundError(f"no '{image_ext}' files found in {dataset_dir}")
    return files


def safe_prob(phi: torch.Tensor) -> torch.Tensor:
    return torch.clamp(phi, EPS, 1.0 - EPS)


def safe_logit(phi: torch.Tensor) -> torch.Tensor:
    phi = safe_prob(phi)
    return torch.log(phi) - torch.log1p(-phi)


def _ensure_spatial_batch(field: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if field.ndim == 3:
        return field.unsqueeze(0), True
    if field.ndim == 4:
        return field, False
    raise ValueError(f"expected [C,H,W] or [B,C,H,W], got shape={tuple(field.shape)}")


def _restore_spatial_batch(field: torch.Tensor, squeezed: bool) -> torch.Tensor:
    return field.squeeze(0) if squeezed else field


def _replicate_pad_2d(
    field: torch.Tensor,
    pad_left: int,
    pad_right: int,
    pad_top: int,
    pad_bottom: int,
) -> tuple[torch.Tensor, bool]:
    # All spatial stencils use replicate padding so the image domain is no longer a torus.
    field4d, squeezed = _ensure_spatial_batch(field)
    padded = F.pad(field4d, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
    return padded, squeezed


def _replicate_neighbors(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    padded, squeezed = _replicate_pad_2d(field, 1, 1, 1, 1)
    center = padded[..., 1:-1, 1:-1]
    left = padded[..., 1:-1, :-2]
    right = padded[..., 1:-1, 2:]
    up = padded[..., :-2, 1:-1]
    down = padded[..., 2:, 1:-1]
    return (
        _restore_spatial_batch(center, squeezed),
        _restore_spatial_batch(left, squeezed),
        _restore_spatial_batch(right, squeezed),
        _restore_spatial_batch(up, squeezed),
        _restore_spatial_batch(down, squeezed),
    )


def grad_x(field: torch.Tensor, dx: float = 1.0) -> torch.Tensor:
    # Replicate-padding gives a first-pass Neumann-style edge treatment instead of wrap-around.
    _, left, right, _, _ = _replicate_neighbors(field)
    return (right - left) / (2.0 * dx)


def grad_y(field: torch.Tensor, dy: float = 1.0) -> torch.Tensor:
    _, _, _, up, down = _replicate_neighbors(field)
    return (down - up) / (2.0 * dy)


def laplacian(field: torch.Tensor, dx: float = 1.0, dy: float = 1.0) -> torch.Tensor:
    center, left, right, up, down = _replicate_neighbors(field)
    return ((left - 2.0 * center + right) / (dx * dx)) + ((up - 2.0 * center + down) / (dy * dy))


def laplacian_smooth(
    field: torch.Tensor,
    alpha: float,
    dx: float = 1.0,
    dy: float = 1.0,
    clamp_range: tuple[float, float] | None = None,
) -> torch.Tensor:
    if alpha <= 0.0:
        return field
    smoothed = field + alpha * laplacian(field, dx=dx, dy=dy)
    if clamp_range is None:
        return smoothed
    lo, hi = clamp_range
    return torch.clamp(smoothed, min=lo, max=hi)


def _blend_fields(primary: torch.Tensor, auxiliary: torch.Tensor, weight: float) -> torch.Tensor:
    if weight <= 0.0:
        return primary
    if weight >= 1.0:
        return auxiliary
    return (1.0 - weight) * primary + weight * auxiliary


def fourier_resize_2d(field: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    field4d, squeezed = _ensure_spatial_batch(field)
    out_h, out_w = out_hw
    if tuple(field4d.shape[-2:]) == (out_h, out_w):
        return field.clone()

    with torch.cuda.amp.autocast(enabled=False):
        field32 = field4d.float()
        batch, channels, in_h, in_w = field32.shape
        spectrum = torch.fft.rfft2(field32)
        out_spectrum = torch.zeros(
            batch,
            channels,
            out_h,
            out_w // 2 + 1,
            dtype=spectrum.dtype,
            device=field32.device,
        )
        copy_h = min(in_h, out_h)
        copy_w = min(in_w // 2 + 1, out_w // 2 + 1)
        top_rows = min((copy_h + 1) // 2, out_h)
        bottom_rows = min(copy_h // 2, out_h - top_rows)
        out_spectrum[..., :top_rows, :copy_w] = spectrum[..., :top_rows, :copy_w]
        if bottom_rows > 0:
            out_spectrum[..., -bottom_rows:, :copy_w] = spectrum[..., -bottom_rows:, :copy_w]
        scale = float(out_h * out_w) / float(in_h * in_w)
        resized = torch.fft.irfft2(out_spectrum * scale, s=(out_h, out_w))

    resized = resized.to(dtype=field4d.dtype)
    return _restore_spatial_batch(resized, squeezed)


def velocity_components(velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if velocity.ndim == 4:
        return velocity[:, 0:1], velocity[:, 1:2]
    if velocity.ndim == 3:
        return velocity[0:1], velocity[1:2]
    raise ValueError(f"expected velocity with shape [2,H,W] or [B,2,H,W], got {tuple(velocity.shape)}")


def velocity_speed(velocity: torch.Tensor) -> torch.Tensor:
    vel_x, vel_y = velocity_components(velocity)
    return torch.sqrt(vel_x.square() + vel_y.square() + 1e-6)


def velocity_divergence(velocity: torch.Tensor, dx: float = 1.0, dy: float = 1.0) -> torch.Tensor:
    vel_x, vel_y = velocity_components(velocity)
    return grad_x(vel_x, dx) + grad_y(vel_y, dy)


def velocity_curl(velocity: torch.Tensor, dx: float = 1.0, dy: float = 1.0) -> torch.Tensor:
    vel_x, vel_y = velocity_components(velocity)
    return grad_x(vel_y, dx) - grad_y(vel_x, dy)


def area_fraction(phi: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    radius = kernel_size // 2
    padded, squeezed = _replicate_pad_2d(phi, radius, radius, radius, radius)
    pooled = F.avg_pool2d(padded, kernel_size=kernel_size, stride=1, padding=0)
    return _restore_spatial_batch(pooled, squeezed)


def curvature_proxy(phi: torch.Tensor, dx: float = 1.0, dy: float = 1.0) -> torch.Tensor:
    gx = grad_x(phi, dx)
    gy = grad_y(phi, dy)
    denom = torch.sqrt(gx.square() + gy.square() + 1e-6)
    nx = gx / denom
    ny = gy / denom
    return grad_x(nx, dx) + grad_y(ny, dy)


def boundary_sanity_metrics(device: torch.device | None = None) -> dict[str, float]:
    device = torch.device("cpu") if device is None else device
    top = torch.zeros(1, 1, 5, 5, device=device)
    top[:, :, 0, :] = 1.0
    left = torch.zeros(1, 1, 5, 5, device=device)
    left[:, :, :, 0] = 1.0
    return {
        "top_to_bottom_grad_y_absmax": float(grad_y(top).abs()[..., -1, :].max().item()),
        "top_to_bottom_laplacian_absmax": float(laplacian(top).abs()[..., -1, :].max().item()),
        "left_to_right_grad_x_absmax": float(grad_x(left).abs()[..., :, -1].max().item()),
        "left_to_right_laplacian_absmax": float(laplacian(left).abs()[..., :, -1].max().item()),
    }


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((pred - target) ** 2)).item())


def bce_metric(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(F.binary_cross_entropy(safe_prob(pred), target).item())


def roi_row_bounds(height: int) -> tuple[int, int]:
    start = int(math.floor(height * ROI_Y_START_FRAC))
    end = int(math.ceil(height * ROI_Y_END_FRAC))
    if ROI_MODE == "lower_half":
        start = max(start, height // 2)
    start = max(0, min(height - 1, start))
    end = max(start + 1, min(height, end))
    return start, end


def roi_crop(field: torch.Tensor) -> torch.Tensor:
    # Full-image scores can look too good here because the upper region is often stagnant vapor.
    # Crop the lower-half ROI from the displayed orientation so active boiling structure drives the primary metrics.
    start, end = roi_row_bounds(field.shape[-2])
    return field[..., start:end, :]


def roi_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return rmse(roi_crop(pred), roi_crop(target))


def roi_bce_metric(pred: torch.Tensor, target: torch.Tensor) -> float:
    return bce_metric(roi_crop(pred), roi_crop(target))


def _local_mean(field: torch.Tensor, kernel_size: int) -> torch.Tensor:
    pad = kernel_size // 2
    padded, _ = _replicate_pad_2d(field, pad, pad, pad, pad)
    return F.avg_pool2d(padded, kernel_size=kernel_size, stride=1, padding=0)


def ssim_per_image(pred: torch.Tensor, target: torch.Tensor, kernel_size: int = SSIM_WINDOW_SIZE) -> torch.Tensor:
    with torch.cuda.amp.autocast(enabled=False):
        pred32 = safe_prob(pred.float())
        target32 = safe_prob(target.float())
        c1 = SSIM_K1 ** 2
        c2 = SSIM_K2 ** 2

        mu_x = _local_mean(pred32, kernel_size)
        mu_y = _local_mean(target32, kernel_size)
        mu_x_sq = mu_x.square()
        mu_y_sq = mu_y.square()
        mu_xy = mu_x * mu_y

        sigma_x = _local_mean(pred32.square(), kernel_size) - mu_x_sq
        sigma_y = _local_mean(target32.square(), kernel_size) - mu_y_sq
        sigma_xy = _local_mean(pred32 * target32, kernel_size) - mu_xy

        sigma_x = torch.clamp(sigma_x, min=0.0)
        sigma_y = torch.clamp(sigma_y, min=0.0)
        numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x + sigma_y + c2)
        ssim_map = numerator / torch.clamp(denominator, min=1e-8)
        return torch.clamp(ssim_map.mean(dim=(-1, -2, -3)), min=0.0, max=1.0)


def ssim_metric(pred: torch.Tensor, target: torch.Tensor, kernel_size: int = SSIM_WINDOW_SIZE) -> float:
    return float(ssim_per_image(pred, target, kernel_size=kernel_size).mean().item())


def ssim_error(pred: torch.Tensor, target: torch.Tensor, kernel_size: int = SSIM_WINDOW_SIZE) -> float:
    return 1.0 - ssim_metric(pred, target, kernel_size=kernel_size)


def roi_ssim_metric(pred: torch.Tensor, target: torch.Tensor, kernel_size: int = SSIM_WINDOW_SIZE) -> float:
    return ssim_metric(roi_crop(pred), roi_crop(target), kernel_size=kernel_size)


def roi_ssim_error(pred: torch.Tensor, target: torch.Tensor, kernel_size: int = SSIM_WINDOW_SIZE) -> float:
    return 1.0 - roi_ssim_metric(pred, target, kernel_size=kernel_size)


def rollout_composite_score(final_rmse: float, final_ssim_error: float) -> float:
    return (
        ROLLOUT_COMPOSITE_RMSE_WEIGHT * final_rmse
        + ROLLOUT_COMPOSITE_SSIM_WEIGHT * final_ssim_error
    )


def primary_rollout_composite_score(
    full_rmse: float,
    full_ssim_error: float,
    roi_rmse_value: float,
    roi_ssim_error_value: float,
) -> float:
    return (
        PRIMARY_COMPOSITE_FULL_RMSE_WEIGHT * full_rmse
        + PRIMARY_COMPOSITE_FULL_SSIM_WEIGHT * full_ssim_error
        + PRIMARY_COMPOSITE_ROI_RMSE_WEIGHT * roi_rmse_value
        + PRIMARY_COMPOSITE_ROI_SSIM_WEIGHT * roi_ssim_error_value
    )


def feature_energy_map(field: torch.Tensor) -> torch.Tensor:
    if field.ndim == 4:
        if field.shape[1] == 1:
            return field[0, 0]
        return field[0].abs().mean(dim=0)
    if field.ndim == 3:
        if field.shape[0] == 1:
            return field[0]
        return field.abs().mean(dim=0)
    return field


def ensure_clean_dir(path: Path, pattern: str = "*.png") -> None:
    path.mkdir(parents=True, exist_ok=True)
    for old in path.glob(pattern):
        old.unlink()


@dataclass
class OutputTree:
    root: Path
    ordered_input_png: Path
    rollout_panels: Path
    rollout_panels_two_phase: Path
    panel_components: Path
    panel_components_two_phase: Path
    diagnostics: Path
    checkpoints: Path
    metrics: Path
    config: Path
    artifacts: Path
    rollout_gif: Path
    source_manifest: Path
    rollout_step_metrics_csv: Path
    rollout_step_metrics_json: Path


def prepare_output_tree(root: Path) -> OutputTree:
    tree = OutputTree(
        root=root,
        ordered_input_png=root / "ordered_input_png",
        rollout_panels=root / "rollout_panels",
        rollout_panels_two_phase=root / "rollout_panels_two_phase",
        panel_components=root / "panel_components",
        panel_components_two_phase=root / "panel_components_two_phase",
        diagnostics=root / "diagnostics",
        checkpoints=root / "checkpoints",
        metrics=root / "metrics.txt",
        config=root / "config_used.txt",
        artifacts=root / "artifacts.pt",
        rollout_gif=root / "rollout.gif",
        source_manifest=root / "source_order.txt",
        rollout_step_metrics_csv=root / "rollout_step_metrics.csv",
        rollout_step_metrics_json=root / "rollout_step_metrics.json",
    )
    tree.root.mkdir(parents=True, exist_ok=True)
    ensure_clean_dir(tree.ordered_input_png)
    ensure_clean_dir(tree.rollout_panels)
    ensure_clean_dir(tree.rollout_panels_two_phase)
    ensure_clean_dir(tree.panel_components)
    ensure_clean_dir(tree.panel_components_two_phase)
    ensure_clean_dir(tree.diagnostics)
    tree.checkpoints.mkdir(parents=True, exist_ok=True)
    return tree


class PhasePNGSequence:
    def __init__(
        self,
        dataset_dir: Path,
        image_ext: str,
        white_is_one: bool,
        resize_to: int = 0,
        max_frames: int = 0,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.image_ext = image_ext
        self.white_is_one = white_is_one
        self.resize_to = resize_to
        files = ordered_png_files(dataset_dir, image_ext)
        if max_frames > 0:
            files = files[:max_frames]
        self.paths = files
        sample = self.load_uint8(0)
        self.height, self.width = sample.shape

    def __len__(self) -> int:
        return len(self.paths)

    def sort_summary(self) -> list[str]:
        return [path.name for path in self.paths]

    @lru_cache(maxsize=128)
    def _load_uint8_cached(self, index: int) -> np.ndarray:
        path = self.paths[index]
        image = Image.open(path).convert("L")
        if self.resize_to > 0:
            image = image.resize((self.resize_to, self.resize_to), resample=_BILINEAR)
        return np.asarray(image, dtype=np.uint8)

    def load_uint8(self, index: int) -> np.ndarray:
        return self._load_uint8_cached(int(index)).copy()

    def load_phi_tensor(self, index: int) -> torch.Tensor:
        image = self._load_uint8_cached(int(index)).astype(np.float32) / 255.0
        white_mask = (image >= 0.5).astype(np.float32)
        phi = white_mask if self.white_is_one else 1.0 - white_mask
        return torch.from_numpy(phi[None, :, :].astype(np.float32))

    def export_ordered_inputs(self, output_dir: Path, manifest_path: Path) -> None:
        ensure_clean_dir(output_dir)
        manifest_lines = []
        for idx, path in enumerate(self.paths):
            target = output_dir / f"{idx:06d}.png"
            if self.resize_to > 0:
                Image.fromarray(self.load_uint8(idx), mode="L").save(target)
            else:
                shutil.copy2(path, target)
            manifest_lines.append(f"{idx:06d}.png\t{path.name}\t{path}")
        manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")


def _decode_vtk_inline_base64(text: str) -> bytes:
    compact = "".join(text.split())
    if len(compact) < 8:
        raise ValueError("unexpectedly short VTK inline base64 payload")
    payload_nbytes = int.from_bytes(base64.b64decode(compact[:8]), "little")
    payload = base64.b64decode(compact[8:])
    if len(payload) != payload_nbytes:
        raise ValueError(f"decoded payload length mismatch: expected {payload_nbytes}, got {len(payload)}")
    return payload


def _image_data_hw(root: ET.Element) -> tuple[int, int]:
    image_data = root.find(".//ImageData")
    if image_data is None:
        raise ValueError("missing ImageData node in VTI file")
    extent = [int(token) for token in image_data.attrib["WholeExtent"].split()]
    x0, x1, y0, y1 = extent[:4]
    return y1 - y0 + 1, x1 - x0 + 1


class VTIVelocitySequence:
    def __init__(
        self,
        vti_dir: Path,
        phase_sequence: PhasePNGSequence,
        crop_top: int = -1,
        vertical_flip: bool = True,
        cache_dir: Path | None = None,
    ) -> None:
        self.vti_dir = vti_dir
        self.phase_sequence = phase_sequence
        self.vertical_flip = vertical_flip
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.vti_by_stem = {path.stem: path for path in vti_dir.glob("*.vti")}
        self.paths = []
        for phase_path in phase_sequence.paths:
            vti_path = self.vti_by_stem.get(phase_path.stem)
            if vti_path is None:
                raise FileNotFoundError(f"missing VTI for phase frame {phase_path.name} in {vti_dir}")
            self.paths.append(vti_path)
        if not self.paths:
            raise FileNotFoundError(f"no .vti files found in {vti_dir}")

        root = ET.parse(self.paths[0]).getroot()
        self.raw_height, self.raw_width = _image_data_hw(root)
        dataset_image = Image.open(phase_sequence.paths[0]).convert("L")
        dataset_height, dataset_width = np.asarray(dataset_image, dtype=np.uint8).shape
        self.crop_height = dataset_height
        self.crop_width = dataset_width
        self.crop_top = crop_top if crop_top >= 0 else self._infer_crop_top(phase_sequence.paths[0], self.paths[0].stem)
        if not (0 <= self.crop_top <= self.raw_height - self.crop_height):
            raise ValueError(
                f"invalid crop_top={self.crop_top} for raw height={self.raw_height} and crop height={self.crop_height}"
            )

    def _infer_crop_top(self, dataset_png_path: Path, stem: str) -> int:
        source_png_path = self.vti_dir / f"{stem}.png"
        if not source_png_path.exists():
            raise FileNotFoundError(f"cannot infer crop without source PNG {source_png_path}")
        source = np.asarray(Image.open(source_png_path).convert("L"), dtype=np.uint8)
        cropped = np.asarray(Image.open(dataset_png_path).convert("L"), dtype=np.uint8)
        if source.shape[1] != cropped.shape[1]:
            raise ValueError(
                f"source PNG width {source.shape[1]} does not match cropped dataset width {cropped.shape[1]}"
            )
        best_score = None
        best_start = None
        for start in range(source.shape[0] - cropped.shape[0] + 1):
            score = float(np.mean(np.abs(source[start : start + cropped.shape[0]].astype(np.int16) - cropped.astype(np.int16))))
            if best_score is None or score < best_score:
                best_score = score
                best_start = start
                if score == 0.0:
                    break
        if best_start is None:
            raise RuntimeError("failed to infer crop_top from source PNG")
        return int(best_start)

    def cache_path(self, index: int) -> Path:
        height, width = self.phase_sequence.height, self.phase_sequence.width
        return self.cache_dir / f"{self.phase_sequence.paths[index].stem}__{height}x{width}.pt"

    @lru_cache(maxsize=16)
    def _load_velocity_cached(self, index: int) -> torch.Tensor:
        if self.cache_dir is not None:
            cached_path = self.cache_path(index)
            if cached_path.exists():
                return torch.load(cached_path, map_location="cpu")
        root = ET.parse(self.paths[index]).getroot()
        height, width = _image_data_hw(root)
        if (height, width) != (self.raw_height, self.raw_width):
            raise ValueError(
                f"inconsistent VTI shape for {self.paths[index].name}: {(height, width)} vs {(self.raw_height, self.raw_width)}"
            )
        velocity_node = root.find(".//DataArray[@Name='velocity']")
        if velocity_node is None or velocity_node.text is None:
            raise ValueError(f"missing velocity field in {self.paths[index]}")
        payload = _decode_vtk_inline_base64(velocity_node.text)
        velocity = np.frombuffer(payload, dtype="<f4").reshape(self.raw_height, self.raw_width, 2)
        if self.vertical_flip:
            velocity = np.flipud(velocity)
        velocity = velocity[self.crop_top : self.crop_top + self.crop_height, : self.crop_width, :]
        velocity = np.transpose(velocity, (2, 0, 1)).copy()
        velocity_tensor = torch.from_numpy(velocity.astype(np.float32))
        if velocity_tensor.shape[-2:] != (self.phase_sequence.height, self.phase_sequence.width):
            velocity_tensor = F.interpolate(
                velocity_tensor.unsqueeze(0),
                size=(self.phase_sequence.height, self.phase_sequence.width),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        if self.cache_dir is not None:
            torch.save(velocity_tensor, self.cache_path(index))
        return velocity_tensor

    def load_velocity_tensor(self, index: int) -> torch.Tensor:
        return self._load_velocity_cached(int(index)).clone()

    def export_cache(self) -> None:
        if self.cache_dir is None:
            return
        for index in range(len(self.paths)):
            _ = self._load_velocity_cached(index)


def render_phase(ax, phi: torch.Tensor, title: str, binary: bool = False) -> None:
    image = feature_energy_map(phi).detach().cpu().numpy()
    height, width = image.shape
    if binary:
        image = (image >= 0.5).astype(np.float32)
        ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, origin="upper", interpolation="nearest")
    else:
        ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
        ax.contour(image, levels=[0.5], colors="cyan", linewidths=0.7)
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_title(title)
    ax.axis("off")


def render_map(ax, field: torch.Tensor, title: str, cmap: str = "viridis", symmetric: bool = False) -> None:
    image = feature_energy_map(field).detach().cpu().numpy()
    height, width = image.shape
    if symmetric:
        vmax = float(np.abs(image).max() + 1e-8)
        ax.imshow(image, cmap=cmap, origin="upper", vmin=-vmax, vmax=vmax)
    else:
        ax.imshow(image, cmap=cmap, origin="upper")
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_title(title)
    ax.axis("off")


def _component_slug(title: str, row: int, col: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return f"r{row:02d}_c{col:02d}_{slug}"


def save_component_figure(
    root: Path | None,
    row: int,
    col: int,
    title: str,
    *,
    phase: torch.Tensor | None = None,
    field: torch.Tensor | None = None,
    binary: bool = False,
    cmap: str = "viridis",
    symmetric: bool = False,
    frame_name: str,
) -> None:
    if root is None:
        return
    component_dir = root / _component_slug(title, row, col)
    component_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(4.2, 4.2))
    if phase is not None:
        render_phase(ax, phase, title, binary=binary)
    elif field is not None:
        render_map(ax, field, title, cmap=cmap, symmetric=symmetric)
    else:
        plt.close(fig)
        raise ValueError("expected phase or field for component export")
    plt.tight_layout()
    fig.savefig(component_dir / frame_name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_rollout_compilation_panel(
    path: Path,
    initial_phi: torch.Tensor,
    target_phi: torch.Tensor,
    direct_phi: torch.Tensor,
    latent_phi: torch.Tensor,
    fno_phi: torch.Tensor,
    deep_phi: torch.Tensor,
    direct_aux: dict[str, torch.Tensor],
    latent_aux: dict[str, torch.Tensor],
    step_index: int,
    binary: bool = False,
    second_row_last_maps: tuple[torch.Tensor, torch.Tensor] | None = None,
    second_row_last_titles: tuple[str, str] | None = None,
    component_root: Path | None = None,
) -> None:
    fig, axes = plt.subplots(4, 6, figsize=(24, 15.5))
    frame_name = path.name

    render_phase(axes[0, 0], initial_phi, "Initial", binary=binary)
    save_component_figure(component_root, 0, 0, "Initial", phase=initial_phi, binary=binary, frame_name=frame_name)
    render_phase(axes[0, 1], target_phi, f"t = {step_index} target", binary=binary)
    save_component_figure(component_root, 0, 1, f"t = {step_index} target", phase=target_phi, binary=binary, frame_name=frame_name)
    render_phase(axes[0, 2], direct_phi, "RENOIR", binary=binary)
    save_component_figure(component_root, 0, 2, "RENOIR", phase=direct_phi, binary=binary, frame_name=frame_name)
    render_phase(axes[0, 3], latent_phi, "Latent RENOIR", binary=binary)
    save_component_figure(component_root, 0, 3, "Latent RENOIR", phase=latent_phi, binary=binary, frame_name=frame_name)
    render_phase(axes[0, 4], fno_phi, "FNO", binary=binary)
    save_component_figure(component_root, 0, 4, "FNO", phase=fno_phi, binary=binary, frame_name=frame_name)
    render_phase(axes[0, 5], deep_phi, "DeepONet", binary=binary)
    save_component_figure(component_root, 0, 5, "DeepONet", phase=deep_phi, binary=binary, frame_name=frame_name)

    render_phase(axes[1, 0], target_phi, "Target phi", binary=binary)
    save_component_figure(component_root, 1, 0, "Target phi", phase=target_phi, binary=binary, frame_name=frame_name)
    render_map(axes[1, 1], direct_aux["activation"], "RENOIR activation", cmap="viridis")
    save_component_figure(component_root, 1, 1, "RENOIR activation", field=direct_aux["activation"], cmap="viridis", frame_name=frame_name)
    render_map(axes[1, 2], direct_aux["rhs"], "RENOIR RHS", cmap="coolwarm", symmetric=True)
    save_component_figure(component_root, 1, 2, "RENOIR RHS", field=direct_aux["rhs"], cmap="coolwarm", symmetric=True, frame_name=frame_name)
    render_map(axes[1, 3], direct_aux["lhs"], "RENOIR LHS", cmap="coolwarm", symmetric=True)
    save_component_figure(component_root, 1, 3, "RENOIR LHS", field=direct_aux["lhs"], cmap="coolwarm", symmetric=True, frame_name=frame_name)
    if second_row_last_maps is None:
        render_map(axes[1, 4], direct_phi - target_phi, "RENOIR error", cmap="coolwarm", symmetric=True)
        save_component_figure(component_root, 1, 4, "RENOIR error", field=direct_phi - target_phi, cmap="coolwarm", symmetric=True, frame_name=frame_name)
        render_phase(axes[1, 5], direct_phi, "RENOIR two-phase", binary=True)
        save_component_figure(component_root, 1, 5, "RENOIR two-phase", phase=direct_phi, binary=True, frame_name=frame_name)
    else:
        titles = second_row_last_titles or ("Extra map 1", "Extra map 2")
        render_map(axes[1, 4], second_row_last_maps[0], titles[0], cmap="coolwarm", symmetric=True)
        save_component_figure(component_root, 1, 4, titles[0], field=second_row_last_maps[0], cmap="coolwarm", symmetric=True, frame_name=frame_name)
        render_map(axes[1, 5], second_row_last_maps[1], titles[1], cmap="coolwarm", symmetric=True)
        save_component_figure(component_root, 1, 5, titles[1], field=second_row_last_maps[1], cmap="coolwarm", symmetric=True, frame_name=frame_name)

    render_phase(axes[2, 0], target_phi, "Target phi", binary=binary)
    save_component_figure(component_root, 2, 0, "Target phi", phase=target_phi, binary=binary, frame_name=frame_name)
    render_map(axes[2, 1], latent_aux["activation"], "L-RENOIR activation", cmap="viridis")
    save_component_figure(component_root, 2, 1, "L-RENOIR activation", field=latent_aux["activation"], cmap="viridis", frame_name=frame_name)
    render_map(axes[2, 2], latent_aux["rhs"], "L-RENOIR RHS", cmap="coolwarm", symmetric=True)
    save_component_figure(component_root, 2, 2, "L-RENOIR RHS", field=latent_aux["rhs"], cmap="coolwarm", symmetric=True, frame_name=frame_name)
    render_map(axes[2, 3], latent_aux["lhs"], "L-RENOIR LHS", cmap="coolwarm", symmetric=True)
    save_component_figure(component_root, 2, 3, "L-RENOIR LHS", field=latent_aux["lhs"], cmap="coolwarm", symmetric=True, frame_name=frame_name)
    render_map(axes[2, 4], latent_phi - target_phi, "L-RENOIR error", cmap="coolwarm", symmetric=True)
    save_component_figure(component_root, 2, 4, "L-RENOIR error", field=latent_phi - target_phi, cmap="coolwarm", symmetric=True, frame_name=frame_name)
    render_phase(axes[2, 5], latent_phi, "L-RENOIR two-phase", binary=True)
    save_component_figure(component_root, 2, 5, "L-RENOIR two-phase", phase=latent_phi, binary=True, frame_name=frame_name)

    render_phase(axes[3, 0], initial_phi, "Initial", binary=binary)
    save_component_figure(component_root, 3, 0, "Initial", phase=initial_phi, binary=binary, frame_name=frame_name)
    render_phase(axes[3, 1], target_phi, f"t = {step_index} target", binary=binary)
    save_component_figure(component_root, 3, 1, f"t = {step_index} target", phase=target_phi, binary=binary, frame_name=frame_name)
    render_map(axes[3, 2], direct_phi - target_phi, "RENOIR error", cmap="coolwarm", symmetric=True)
    save_component_figure(component_root, 3, 2, "RENOIR error", field=direct_phi - target_phi, cmap="coolwarm", symmetric=True, frame_name=frame_name)
    render_map(axes[3, 3], latent_phi - target_phi, "Latent error", cmap="coolwarm", symmetric=True)
    save_component_figure(component_root, 3, 3, "Latent error", field=latent_phi - target_phi, cmap="coolwarm", symmetric=True, frame_name=frame_name)
    render_map(axes[3, 4], fno_phi - target_phi, "FNO error", cmap="coolwarm", symmetric=True)
    save_component_figure(component_root, 3, 4, "FNO error", field=fno_phi - target_phi, cmap="coolwarm", symmetric=True, frame_name=frame_name)
    render_map(axes[3, 5], deep_phi - target_phi, "DeepONet error", cmap="coolwarm", symmetric=True)
    save_component_figure(component_root, 3, 5, "DeepONet error", field=deep_phi - target_phi, cmap="coolwarm", symmetric=True, frame_name=frame_name)

    plt.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def maybe_write_gif(frame_dir: Path, gif_path: Path, enabled: bool) -> None:
    if not enabled or imageio is None:
        return
    frames = [imageio.imread(path) for path in sorted(frame_dir.glob("*.png"))]
    if frames:
        imageio.mimsave(gif_path, frames, duration=0.2)


def write_text_config(path: Path, data: dict[str, object]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf-8")


def write_metrics_file(path: Path, metrics: dict[str, object]) -> None:
    lines = []
    for key, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"{key} = {value:.8f}")
        else:
            lines.append(f"{key} = {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def jacobi_resolvent(rhs: torch.Tensor, x0: torch.Tensor, nu: float, dt: float, dx: float, dy: float, iters: int) -> torch.Tensor:
    beta_x = dt * nu / (dx * dx)
    beta_y = dt * nu / (dy * dy)
    denom = 1.0 + 2.0 * beta_x + 2.0 * beta_y
    x = x0.clone()
    for _ in range(iters):
        # Replicated edge values remove the old torus coupling during each Jacobi sweep.
        _, left, right, up, down = _replicate_neighbors(x)
        x = (
            rhs
            + beta_x * (left + right)
            + beta_y * (up + down)
        ) / denom
    return x


def resolvent_lhs(state: torch.Tensor, nu: float, dt: float, dx: float, dy: float) -> torch.Tensor:
    return state - dt * nu * laplacian(state, dx=dx, dy=dy)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpsampleRefineBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.net(x)


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes_y: int, modes_x: int) -> None:
        super().__init__()
        scale = 1.0 / max(1, in_channels * out_channels)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_y = modes_y
        self.modes_x = modes_x
        self.weights_top = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_y, modes_x, dtype=torch.cfloat)
        )
        self.weights_bottom = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_y, modes_x, dtype=torch.cfloat)
        )

    def compl_mul2d(self, input_ft: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bcyx,co yx->boyx".replace(" ", ""), input_ft, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(
            batch,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        modes_y = min(self.modes_y, height)
        modes_x = min(self.modes_x, width // 2 + 1)
        out_ft[:, :, :modes_y, :modes_x] = self.compl_mul2d(
            x_ft[:, :, :modes_y, :modes_x],
            self.weights_top[:, :, :modes_y, :modes_x],
        )
        out_ft[:, :, -modes_y:, :modes_x] = self.compl_mul2d(
            x_ft[:, :, -modes_y:, :modes_x],
            self.weights_bottom[:, :, :modes_y, :modes_x],
        )
        return torch.fft.irfft2(out_ft, s=(height, width))


class FNO2D(nn.Module):
    def __init__(self, in_channels: int, width: int, modes: int) -> None:
        super().__init__()
        self.in_proj = nn.Conv2d(in_channels, width, kernel_size=1)
        self.spec1 = SpectralConv2d(width, width, modes, modes)
        self.spec2 = SpectralConv2d(width, width, modes, modes)
        self.point1 = nn.Conv2d(width, width, kernel_size=1)
        self.point2 = nn.Conv2d(width, width, kernel_size=1)
        self.out = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.cuda.amp.autocast(enabled=False):
            x = x.float()
            x = self.in_proj(x)
            x = F.gelu(self.spec1(x) + self.point1(x))
            x = F.gelu(self.spec2(x) + self.point2(x))
            return self.out(x)


class ConvDeepONet2D(nn.Module):
    def __init__(self, in_channels: int, latent_width: int) -> None:
        super().__init__()
        self.latent_width = latent_width
        self.branch = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.branch_fc = nn.Linear(24, latent_width)
        self.trunk = nn.Sequential(
            nn.Conv2d(2, 24, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(24, latent_width, kernel_size=1),
        )
        self.out_proj = nn.Conv2d(latent_width, 1, kernel_size=1)

    def coords(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, height, device=device)
        xs = torch.linspace(-1.0, 1.0, width, device=device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([yy, xx], dim=0).unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        branch = self.branch(x).flatten(1)
        branch = self.branch_fc(branch).view(batch, self.latent_width, 1, 1)
        trunk = self.trunk(self.coords(height, width, x.device))
        fused = branch * trunk
        return self.out_proj(fused)


class StateEncoder(nn.Module):
    def __init__(self, latent_channels: int, latent_hw: int) -> None:
        super().__init__()
        self.latent_hw = latent_hw
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, latent_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        phi_small = F.interpolate(phi, size=(self.latent_hw, self.latent_hw), mode="bilinear", align_corners=False)
        return self.net(phi_small)


class StateDecoder(nn.Module):
    def __init__(self, latent_channels: int, decoder_base_channels: int = 48) -> None:
        super().__init__()
        hidden_channels = max(16, min(decoder_base_channels, 32))
        # The latent state stays at latent_hw resolution; reconstruction uses
        # learned upsampling blocks before the final exact-size refinement.
        self.stem = nn.Sequential(
            nn.Conv2d(latent_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.up_blocks = nn.ModuleList(
            UpsampleRefineBlock(hidden_channels, hidden_channels)
            for _ in range(5)
        )
        self.full_res_refine = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.out_proj = nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1)

    def forward(self, latent: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        x = self.stem(latent)
        target_extent = max(out_hw)
        for block in self.up_blocks:
            if max(x.shape[-2:]) >= target_extent:
                break
            x = block(x)
        if x.shape[-2:] != out_hw:
            x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        x = self.full_res_refine(x)
        return self.out_proj(x)


class FourierLatentHead(nn.Module):
    def __init__(self, latent_channels: int, branch_channels: int = 24) -> None:
        super().__init__()
        hidden = max(8, branch_channels)
        self.net = nn.Sequential(
            nn.Conv2d(latent_channels, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=3, padding=1),
        )

    def forward(self, latent_full_res: torch.Tensor) -> torch.Tensor:
        return self.net(latent_full_res)


def time_feature_channels(
    reference: torch.Tensor,
    t_index: int | None,
    t_max: int | None,
    omega: float,
) -> list[torch.Tensor]:
    safe_t = 0 if t_index is None else max(0, t_index)
    safe_t_max = 1 if t_max is None else max(1, t_max)
    t_norm = min(1.0, float(safe_t) / float(safe_t_max))
    batch, _, height, width = reference.shape
    t_channel = reference.new_full((batch, 1, height, width), t_norm)
    sin_channel = reference.new_full((batch, 1, height, width), math.sin(omega * t_norm))
    cos_channel = reference.new_full((batch, 1, height, width), math.cos(omega * t_norm))
    return [t_channel, sin_channel, cos_channel]


class DirectPhiRENOIR(nn.Module):
    def __init__(
        self,
        in_channels: int,
        width: int,
        dt: float,
        dx: float,
        dy: float,
        nu: float,
        resolvent_iters: int,
    ) -> None:
        super().__init__()
        self.dt = dt
        self.dx = dx
        self.dy = dy
        self.nu = nu
        self.resolvent_iters = resolvent_iters
        self.shared = ConvBlock(in_channels, width)
        self.rhs_head = nn.Conv2d(width, 1, kernel_size=3, padding=1)

    def forward(self, features: torch.Tensor, phi_t: torch.Tensor, return_aux: bool = False):
        activation = self.shared(features)
        learned_rhs = self.rhs_head(activation)
        state_t = safe_logit(phi_t)
        rhs = state_t + self.dt * learned_rhs
        state_next = jacobi_resolvent(rhs, state_t, self.nu, self.dt, self.dx, self.dy, self.resolvent_iters)
        phi_next = torch.sigmoid(state_next)
        if not return_aux:
            return phi_next
        lhs = resolvent_lhs(state_next, self.nu, self.dt, self.dx, self.dy)
        aux = {
            "activation": activation,
            "rhs": rhs,
            "lhs": lhs,
        }
        return phi_next, aux


class LatentPhiRENOIR(nn.Module):
    def __init__(
        self,
        feature_channels: int,
        latent_channels: int,
        latent_hw: int,
        dt: float,
        latent_nu: float,
        resolvent_iters: int,
        learned_decoder: bool | None = None,
        decoder_base_channels: int = 48,
        laplacian_smooth_before_encoder: bool = True,
        laplacian_smooth_before_decoder: bool = True,
        laplacian_smooth_alpha_pre_enc: float = 0.01,
        laplacian_smooth_alpha_pre_dec: float = 0.005,
        fourier_path_before_encoder: bool = True,
        fourier_path_before_decoder: bool = True,
        fourier_pre_enc_blend: float = 0.35,
        fourier_pre_dec_blend: float = 0.15,
        fourier_branch_channels: int = 24,
    ) -> None:
        super().__init__()
        self.dt = dt
        self.latent_nu = latent_nu
        self.resolvent_iters = resolvent_iters
        self.latent_hw = latent_hw
        self.laplacian_smooth_before_encoder = laplacian_smooth_before_encoder
        self.laplacian_smooth_before_decoder = laplacian_smooth_before_decoder
        self.laplacian_smooth_alpha_pre_enc = laplacian_smooth_alpha_pre_enc
        self.laplacian_smooth_alpha_pre_dec = laplacian_smooth_alpha_pre_dec
        self.fourier_path_before_encoder = fourier_path_before_encoder
        self.fourier_path_before_decoder = fourier_path_before_decoder
        self.fourier_pre_enc_blend = fourier_pre_enc_blend
        self.fourier_pre_dec_blend = fourier_pre_dec_blend
        self.encoder = StateEncoder(latent_channels, latent_hw)
        self.feature_proj = nn.Sequential(
            nn.Conv2d(feature_channels, latent_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.shared = ConvBlock(latent_channels, latent_channels)
        self.rhs_head = nn.Conv2d(latent_channels, latent_channels, kernel_size=3, padding=1)
        self.decoder = StateDecoder(latent_channels, decoder_base_channels)
        self.fourier_head = FourierLatentHead(latent_channels, fourier_branch_channels)

    def _encoder_input(self, phi_t: torch.Tensor) -> torch.Tensor:
        encoder_input = phi_t
        if self.laplacian_smooth_before_encoder:
            # Keep smoothing external to the encoder so the encoder architecture stays intact.
            encoder_input = laplacian_smooth(
                encoder_input,
                self.laplacian_smooth_alpha_pre_enc,
                clamp_range=(0.0, 1.0),
            )
        if self.fourier_path_before_encoder:
            spatial_small = F.interpolate(
                encoder_input,
                size=(self.latent_hw, self.latent_hw),
                mode="bilinear",
                align_corners=False,
            )
            fourier_small = fourier_resize_2d(encoder_input, (self.latent_hw, self.latent_hw))
            encoder_input = _blend_fields(spatial_small, fourier_small, self.fourier_pre_enc_blend)
        return encoder_input

    def _decoder_input(self, latent_state: torch.Tensor) -> torch.Tensor:
        decoder_input = latent_state
        if self.laplacian_smooth_before_decoder:
            # Apply latent smoothing just before decoding; do not blur the final output field.
            decoder_input = laplacian_smooth(decoder_input, self.laplacian_smooth_alpha_pre_dec)
        return decoder_input

    def forward(self, features: torch.Tensor, phi_t: torch.Tensor, return_aux: bool = False):
        latent_state = self.encoder(self._encoder_input(phi_t))
        feature_state = F.interpolate(
            self.feature_proj(features),
            size=(self.latent_hw, self.latent_hw),
            mode="bilinear",
            align_corners=False,
        )
        z_t = latent_state + feature_state
        activation = self.shared(z_t)
        learned_rhs = self.rhs_head(activation)
        rhs = z_t + self.dt * learned_rhs
        z_next = jacobi_resolvent(rhs, z_t, self.latent_nu, self.dt, 1.0, 1.0, self.resolvent_iters)
        decoder_input = self._decoder_input(z_next)
        decoder_logits = self.decoder(decoder_input, phi_t.shape[-2:])
        if self.fourier_path_before_decoder:
            # The Fourier branch stays outside the decoder internals and provides a
            # full-resolution auxiliary reconstruction path via FFT/IFFT resizing.
            fourier_latent = fourier_resize_2d(decoder_input, phi_t.shape[-2:])
            fourier_logits = self.fourier_head(fourier_latent)
            logits = _blend_fields(decoder_logits, fourier_logits, self.fourier_pre_dec_blend)
        else:
            logits = decoder_logits
        phi_next = torch.sigmoid(logits)
        if not return_aux:
            return phi_next
        lhs = resolvent_lhs(z_next, self.latent_nu, self.dt, 1.0, 1.0)
        aux = {
            "activation": activation,
            "rhs": feature_energy_map(rhs).unsqueeze(0).unsqueeze(0),
            "lhs": feature_energy_map(lhs).unsqueeze(0).unsqueeze(0),
        }
        return phi_next, aux


def phi_loss(pred: torch.Tensor, target: torch.Tensor, mse_weight: float) -> torch.Tensor:
    with torch.cuda.amp.autocast(enabled=False):
        pred32 = safe_prob(pred.float())
        target32 = target.float()
        bce = F.binary_cross_entropy(pred32, target32)
        mse = F.mse_loss(pred32, target32)
    return bce + mse_weight * mse


def latent_recon_loss(pred: torch.Tensor, target: torch.Tensor, weight: float) -> torch.Tensor:
    if weight <= 0.0:
        return pred.new_zeros(())
    with torch.cuda.amp.autocast(enabled=False):
        pred32 = safe_prob(pred.float())
        target32 = target.float()
        recon = F.mse_loss(pred32, target32)
    return weight * recon


def ssim_aux_loss(pred: torch.Tensor, target: torch.Tensor, weight: float) -> torch.Tensor:
    if weight <= 0.0:
        return pred.new_zeros(())
    with torch.cuda.amp.autocast(enabled=False):
        loss = 1.0 - ssim_per_image(pred, target).mean()
    return weight * loss


def roi_emphasis_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if not USE_ROI_LOSS or ROI_LOSS_WEIGHT <= 0.0:
        return pred.new_zeros(())
    # Keep full-image supervision for completeness, but overweight the lower ROI because
    # the upper region is often stagnant vapor and can otherwise dominate the scalar loss.
    with torch.cuda.amp.autocast(enabled=False):
        pred_roi = safe_prob(roi_crop(pred.float()))
        target_roi = roi_crop(target.float())
        loss = F.binary_cross_entropy(pred_roi, target_roi)
        loss = loss + ROI_MSE_LOSS_WEIGHT * F.mse_loss(pred_roi, target_roi)
        if ROI_L1_LOSS_WEIGHT > 0.0:
            loss = loss + ROI_L1_LOSS_WEIGHT * F.l1_loss(pred_roi, target_roi)
        if ROI_SSIM_LOSS_WEIGHT > 0.0:
            loss = loss + ROI_SSIM_LOSS_WEIGHT * (1.0 - ssim_per_image(pred_roi, target_roi).mean())
    return ROI_LOSS_WEIGHT * loss


def resized_roi_view(field: torch.Tensor, max_extent: int = ROI_DYNAMICS_LOSS_RESIZE) -> torch.Tensor:
    view = roi_crop(field)
    if max_extent <= 0:
        return view
    height, width = view.shape[-2:]
    current_extent = max(height, width)
    if current_extent <= max_extent:
        return view
    scale = float(max_extent) / float(current_extent)
    out_h = max(8, int(round(height * scale)))
    out_w = max(8, int(round(width * scale)))
    return F.interpolate(view, size=(out_h, out_w), mode="bilinear", align_corners=False)


def resized_full_view(field: torch.Tensor, max_extent: int) -> torch.Tensor:
    if max_extent <= 0:
        return field
    height, width = field.shape[-2:]
    current_extent = max(height, width)
    if current_extent <= max_extent:
        return field
    scale = float(max_extent) / float(current_extent)
    out_h = max(8, int(round(height * scale)))
    out_w = max(8, int(round(width * scale)))
    return F.interpolate(field, size=(out_h, out_w), mode="bilinear", align_corners=False)


def soft_interface_centroid(phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    phi32 = safe_prob(phi.float())
    weight = torch.sqrt(grad_x(phi32).square() + grad_y(phi32).square() + 1e-6)
    batch, _, height, width = phi32.shape
    y = torch.linspace(0.0, 1.0, height, device=phi32.device, dtype=phi32.dtype).view(1, 1, height, 1)
    x = torch.linspace(0.0, 1.0, width, device=phi32.device, dtype=phi32.dtype).view(1, 1, 1, width)
    denom = torch.clamp(weight.sum(dim=(-1, -2, -3)), min=1e-6)
    cy = (weight * y).sum(dim=(-1, -2, -3)) / denom
    cx = (weight * x).sum(dim=(-1, -2, -3)) / denom
    return cy, cx


def top_band_crop(field: torch.Tensor, frac: float = TOP_BAND_FRACTION) -> torch.Tensor:
    height = field.shape[-2]
    rows = max(1, min(height, int(round(height * frac))))
    return field[..., :rows, :]


def selected_phase_prob(phi: torch.Tensor) -> torch.Tensor:
    prob = safe_prob(phi.float())
    return prob if DETACHED_PERSISTENCE_PHASE_IS_ONE else 1.0 - prob


def selected_phase_mask(phi: torch.Tensor) -> torch.Tensor:
    return (selected_phase_prob(phi) >= 0.5).float()


def top_connected_phase_mask(binary_phase: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        binary = (binary_phase > 0.5).float()
        connected = torch.zeros_like(binary)
        connected[..., :1, :] = binary[..., :1, :]
        max_iters = max(binary.shape[-2], binary.shape[-1])
        for _ in range(max_iters):
            expanded = F.max_pool2d(connected, kernel_size=3, stride=1, padding=1)
            next_connected = expanded * binary
            if torch.equal(next_connected, connected):
                break
            connected = next_connected
    return connected


def detached_phase_mask(phi: torch.Tensor) -> torch.Tensor:
    phase_mask = selected_phase_mask(phi)
    return torch.clamp(phase_mask - top_connected_phase_mask(phase_mask), min=0.0, max=1.0)


def roi_dynamics_alignment_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    reference: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    if not USE_ROI_DYNAMICS_LOSS or scale <= 0.0:
        return pred.new_zeros(())
    total_weight = (
        ROI_DELTA_LOSS_WEIGHT
        + ROI_PHASE_FRACTION_LOSS_WEIGHT
        + ROI_INTERFACE_CENTROID_LOSS_WEIGHT
        + ROI_EDGE_ENERGY_LOSS_WEIGHT
    )
    if total_weight <= 0.0:
        return pred.new_zeros(())
    with torch.cuda.amp.autocast(enabled=False):
        pred_roi = safe_prob(resized_roi_view(pred.float()))
        target_roi = resized_roi_view(target.float())
        reference_roi = resized_roi_view(reference.float())

        loss = pred.new_zeros((), dtype=pred_roi.dtype).float()
        if ROI_DELTA_LOSS_WEIGHT > 0.0:
            pred_delta = pred_roi - reference_roi
            target_delta = target_roi - reference_roi
            loss = loss + ROI_DELTA_LOSS_WEIGHT * F.l1_loss(pred_delta, target_delta)
        if ROI_PHASE_FRACTION_LOSS_WEIGHT > 0.0:
            pred_frac = pred_roi.mean(dim=(-1, -2, -3))
            target_frac = target_roi.mean(dim=(-1, -2, -3))
            loss = loss + ROI_PHASE_FRACTION_LOSS_WEIGHT * torch.mean(torch.abs(pred_frac - target_frac))
        if ROI_INTERFACE_CENTROID_LOSS_WEIGHT > 0.0:
            pred_cy, pred_cx = soft_interface_centroid(pred_roi)
            target_cy, target_cx = soft_interface_centroid(target_roi)
            centroid_l1 = torch.mean(torch.abs(pred_cy - target_cy) + torch.abs(pred_cx - target_cx))
            loss = loss + ROI_INTERFACE_CENTROID_LOSS_WEIGHT * centroid_l1
        if ROI_EDGE_ENERGY_LOSS_WEIGHT > 0.0:
            pred_edge = torch.sqrt(grad_x(pred_roi).square() + grad_y(pred_roi).square() + 1e-6).mean(dim=(-1, -2, -3))
            target_edge = torch.sqrt(grad_x(target_roi).square() + grad_y(target_roi).square() + 1e-6).mean(dim=(-1, -2, -3))
            loss = loss + ROI_EDGE_ENERGY_LOSS_WEIGHT * torch.mean(torch.abs(pred_edge - target_edge))
    return scale * loss


def global_anchor_loss(pred: torch.Tensor, target: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    if not USE_GLOBAL_ANCHOR_LOSS or scale <= 0.0:
        return pred.new_zeros(())
    total_weight = (
        GLOBAL_PHASE_FRACTION_LOSS_WEIGHT
        + GLOBAL_INTERFACE_CENTROID_Y_LOSS_WEIGHT
        + GLOBAL_TOP_BAND_LOSS_WEIGHT
    )
    if total_weight <= 0.0:
        return pred.new_zeros(())
    with torch.cuda.amp.autocast(enabled=False):
        pred_full = safe_prob(resized_full_view(pred.float(), GLOBAL_ANCHOR_LOSS_RESIZE))
        target_full = resized_full_view(target.float(), GLOBAL_ANCHOR_LOSS_RESIZE)
        loss = pred.new_zeros((), dtype=pred_full.dtype).float()
        if GLOBAL_PHASE_FRACTION_LOSS_WEIGHT > 0.0:
            pred_frac = pred_full.mean(dim=(-1, -2, -3))
            target_frac = target_full.mean(dim=(-1, -2, -3))
            loss = loss + GLOBAL_PHASE_FRACTION_LOSS_WEIGHT * torch.mean(torch.abs(pred_frac - target_frac))
        if GLOBAL_INTERFACE_CENTROID_Y_LOSS_WEIGHT > 0.0:
            pred_cy, _ = soft_interface_centroid(pred_full)
            target_cy, _ = soft_interface_centroid(target_full)
            loss = loss + GLOBAL_INTERFACE_CENTROID_Y_LOSS_WEIGHT * torch.mean(torch.abs(pred_cy - target_cy))
        if GLOBAL_TOP_BAND_LOSS_WEIGHT > 0.0:
            pred_top = top_band_crop(pred_full).mean(dim=(-1, -2, -3))
            target_top = top_band_crop(target_full).mean(dim=(-1, -2, -3))
            loss = loss + GLOBAL_TOP_BAND_LOSS_WEIGHT * torch.mean(torch.abs(pred_top - target_top))
    return scale * loss


def detached_persistence_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    reference: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    if not USE_DETACHED_PERSISTENCE_LOSS or scale <= 0.0:
        return pred.new_zeros(())
    total_weight = DETACHED_PERSISTENCE_BCE_WEIGHT + DETACHED_PERSISTENCE_MASS_WEIGHT
    if total_weight <= 0.0:
        return pred.new_zeros(())
    with torch.cuda.amp.autocast(enabled=False):
        pred_full = resized_full_view(pred.float(), DETACHED_PERSISTENCE_LOSS_RESIZE)
        target_full = resized_full_view(target.float(), DETACHED_PERSISTENCE_LOSS_RESIZE)
        reference_full = resized_full_view(reference.float(), DETACHED_PERSISTENCE_LOSS_RESIZE)
        pred_phase = selected_phase_prob(pred_full)
        target_phase = selected_phase_prob(target_full)
        keep_mask = detached_phase_mask(reference_full) * detached_phase_mask(target_full)
        keep_mass = keep_mask.sum(dim=(-1, -2, -3))
        valid = keep_mass > 0.0
        if not torch.any(valid):
            return pred.new_zeros(())
        loss = pred.new_zeros((), dtype=pred_phase.dtype).float()
        keep_mass = torch.clamp(keep_mass, min=1.0)
        if DETACHED_PERSISTENCE_BCE_WEIGHT > 0.0:
            bce = F.binary_cross_entropy(pred_phase, target_phase, reduction="none")
            masked_bce = (bce * keep_mask).sum(dim=(-1, -2, -3)) / keep_mass
            loss = loss + DETACHED_PERSISTENCE_BCE_WEIGHT * masked_bce[valid].mean()
        if DETACHED_PERSISTENCE_MASS_WEIGHT > 0.0:
            pred_mass = (pred_phase * keep_mask).sum(dim=(-1, -2, -3)) / keep_mass
            target_mass = (target_phase * keep_mask).sum(dim=(-1, -2, -3)) / keep_mass
            loss = loss + DETACHED_PERSISTENCE_MASS_WEIGHT * torch.mean(torch.abs(pred_mass[valid] - target_mass[valid]))
    return scale * loss


def edge_energy_metric(phi: torch.Tensor) -> float:
    grad_mag = torch.sqrt(grad_x(phi).square() + grad_y(phi).square() + 1e-6)
    return float(grad_mag.mean().item())


def interface_centroid_metric(phi: torch.Tensor) -> tuple[float, float]:
    phi_bin = (phi >= 0.5).float()
    weight = torch.sqrt(grad_x(phi_bin).square() + grad_y(phi_bin).square() + 1e-6)
    height, width = phi.shape[-2:]
    y = torch.linspace(0.0, 1.0, height, device=phi.device, dtype=phi.dtype).view(1, 1, height, 1)
    x = torch.linspace(0.0, 1.0, width, device=phi.device, dtype=phi.dtype).view(1, 1, 1, width)
    denom = torch.clamp(weight.sum(), min=1e-6)
    cy = float(((weight * y).sum() / denom).item())
    cx = float(((weight * x).sum() / denom).item())
    return cy, cx


def flatten_model_metrics(model_metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for model_name, metrics in model_metrics.items():
        for key, value in metrics.items():
            flat[f"{model_name}_{key}"] = value
    return flat


def checkpoint_paths(checkpoint_dir: Path) -> dict[str, Path]:
    return {
        "direct_renoir": checkpoint_dir / "direct_renoir.pt",
        "latent_renoir": checkpoint_dir / "latent_renoir.pt",
        "fno": checkpoint_dir / "fno.pt",
        "deeponet": checkpoint_dir / "deeponet.pt",
    }


def rollout_summary_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    # Report both full-image and ROI scores: full metrics keep comparisons honest,
    # while the lower-half ROI is the primary structural criterion for this boiling setup.
    per_step_full_rmse = torch.sqrt(torch.mean((predictions - targets) ** 2, dim=(1, 2, 3)))
    per_step_full_ssim = ssim_per_image(predictions, targets)
    roi_predictions = roi_crop(predictions)
    roi_targets = roi_crop(targets)
    per_step_roi_rmse = torch.sqrt(torch.mean((roi_predictions - roi_targets) ** 2, dim=(1, 2, 3)))
    per_step_roi_ssim = ssim_per_image(roi_predictions, roi_targets)
    full_rollout_ssim_mean = float(per_step_full_ssim.mean().item())
    full_rollout_ssim_final = float(per_step_full_ssim[-1].item())
    roi_rollout_ssim_mean = float(per_step_roi_ssim.mean().item())
    roi_rollout_ssim_final = float(per_step_roi_ssim[-1].item())
    full_rollout_ssim_error_mean = 1.0 - full_rollout_ssim_mean
    full_rollout_ssim_error_final = 1.0 - full_rollout_ssim_final
    roi_rollout_ssim_error_mean = 1.0 - roi_rollout_ssim_mean
    roi_rollout_ssim_error_final = 1.0 - roi_rollout_ssim_final
    full_cy_pred, _ = soft_interface_centroid(predictions)
    full_cy_target, _ = soft_interface_centroid(targets)
    full_phase_fraction_error = torch.abs(predictions.mean(dim=(1, 2, 3)) - targets.mean(dim=(1, 2, 3)))
    top_band_phase_fraction_error = torch.abs(
        top_band_crop(predictions).mean(dim=(1, 2, 3)) - top_band_crop(targets).mean(dim=(1, 2, 3))
    )
    detached_phase_fraction_error = torch.abs(
        detached_phase_mask(predictions).mean(dim=(1, 2, 3)) - detached_phase_mask(targets).mean(dim=(1, 2, 3))
    )
    return {
        "rollout_rmse_mean": float(per_step_full_rmse.mean().item()),
        "rollout_rmse_final": float(per_step_full_rmse[-1].item()),
        "rollout_bce_mean": float(F.binary_cross_entropy(safe_prob(predictions), targets).item()),
        "rollout_ssim_mean": full_rollout_ssim_mean,
        "rollout_ssim_final": full_rollout_ssim_final,
        "rollout_ssim_error_mean": full_rollout_ssim_error_mean,
        "rollout_ssim_error_final": full_rollout_ssim_error_final,
        "rollout_composite_final": rollout_composite_score(
            float(per_step_full_rmse[-1].item()),
            full_rollout_ssim_error_final,
        ),
        "full_rollout_rmse_mean": float(per_step_full_rmse.mean().item()),
        "full_rollout_rmse_final": float(per_step_full_rmse[-1].item()),
        "full_rollout_bce_mean": float(F.binary_cross_entropy(safe_prob(predictions), targets).item()),
        "full_rollout_ssim_mean": full_rollout_ssim_mean,
        "full_rollout_ssim_final": full_rollout_ssim_final,
        "full_rollout_ssim_error_mean": full_rollout_ssim_error_mean,
        "full_rollout_ssim_error_final": full_rollout_ssim_error_final,
        "full_rollout_composite_final": rollout_composite_score(
            float(per_step_full_rmse[-1].item()),
            full_rollout_ssim_error_final,
        ),
        "roi_rollout_rmse_mean": float(per_step_roi_rmse.mean().item()),
        "roi_rollout_rmse_final": float(per_step_roi_rmse[-1].item()),
        "roi_rollout_bce_mean": float(F.binary_cross_entropy(safe_prob(roi_predictions), roi_targets).item()),
        "roi_rollout_ssim_mean": roi_rollout_ssim_mean,
        "roi_rollout_ssim_final": roi_rollout_ssim_final,
        "roi_rollout_ssim_error_mean": roi_rollout_ssim_error_mean,
        "roi_rollout_ssim_error_final": roi_rollout_ssim_error_final,
        "roi_rollout_composite_final": rollout_composite_score(
            float(per_step_roi_rmse[-1].item()),
            roi_rollout_ssim_error_final,
        ),
        "full_rollout_phase_fraction_abs_error_mean": float(full_phase_fraction_error.mean().item()),
        "full_rollout_phase_fraction_abs_error_final": float(full_phase_fraction_error[-1].item()),
        "full_rollout_interface_centroid_y_abs_error_mean": float(torch.abs(full_cy_pred - full_cy_target).mean().item()),
        "full_rollout_interface_centroid_y_abs_error_final": float(torch.abs(full_cy_pred - full_cy_target)[-1].item()),
        "full_rollout_top_band_phase_fraction_abs_error_mean": float(top_band_phase_fraction_error.mean().item()),
        "full_rollout_top_band_phase_fraction_abs_error_final": float(top_band_phase_fraction_error[-1].item()),
        "full_rollout_detached_phase_fraction_abs_error_mean": float(detached_phase_fraction_error.mean().item()),
        "full_rollout_detached_phase_fraction_abs_error_final": float(detached_phase_fraction_error[-1].item()),
        "primary_rollout_composite_final": primary_rollout_composite_score(
            float(per_step_full_rmse[-1].item()),
            full_rollout_ssim_error_final,
            float(per_step_roi_rmse[-1].item()),
            roi_rollout_ssim_error_final,
        ),
    }


def rollout_step_records(
    model_name: str,
    predictions: torch.Tensor,
    targets: torch.Tensor,
    initial_phi: torch.Tensor | None = None,
) -> list[dict[str, float | int | str]]:
    records: list[dict[str, float | int | str]] = []
    prev_pred = initial_phi.float() if initial_phi is not None else None
    prev_target = initial_phi.float() if initial_phi is not None else None
    for step_idx in range(predictions.shape[0]):
        pred = predictions[step_idx : step_idx + 1].float()
        target = targets[step_idx : step_idx + 1].float()
        pred_roi = roi_crop(pred)
        target_roi = roi_crop(target)
        record: dict[str, float | int | str] = {
            "model": model_name,
            "step": step_idx + 1,
            "rmse": rmse(pred, target),
            "bce": bce_metric(pred, target),
            "ssim": ssim_metric(pred, target),
            "full_rmse": rmse(pred, target),
            "full_bce": bce_metric(pred, target),
            "full_ssim": ssim_metric(pred, target),
            "roi_rmse": rmse(pred_roi, target_roi),
            "roi_bce": bce_metric(pred_roi, target_roi),
            "roi_ssim": ssim_metric(pred_roi, target_roi),
        }
        record["ssim_error"] = 1.0 - float(record["ssim"])
        record["full_ssim_error"] = 1.0 - float(record["full_ssim"])
        record["roi_ssim_error"] = 1.0 - float(record["roi_ssim"])
        record["phase_fraction_pred"] = float(pred.mean().item())
        record["phase_fraction_target"] = float(target.mean().item())
        record["phase_fraction_abs_error"] = abs(
            float(record["phase_fraction_pred"]) - float(record["phase_fraction_target"])
        )
        record["top_band_phase_fraction_pred"] = float(top_band_crop(pred).mean().item())
        record["top_band_phase_fraction_target"] = float(top_band_crop(target).mean().item())
        record["top_band_phase_fraction_abs_error"] = abs(
            float(record["top_band_phase_fraction_pred"]) - float(record["top_band_phase_fraction_target"])
        )
        record["roi_phase_fraction_pred"] = float(pred_roi.mean().item())
        record["roi_phase_fraction_target"] = float(target_roi.mean().item())
        record["roi_phase_fraction_abs_error"] = abs(
            float(record["roi_phase_fraction_pred"]) - float(record["roi_phase_fraction_target"])
        )
        record["detached_phase_fraction_pred"] = float(detached_phase_mask(pred).mean().item())
        record["detached_phase_fraction_target"] = float(detached_phase_mask(target).mean().item())
        record["detached_phase_fraction_abs_error"] = abs(
            float(record["detached_phase_fraction_pred"]) - float(record["detached_phase_fraction_target"])
        )
        record["binary_ssim"] = ssim_metric((pred >= 0.5).float(), (target >= 0.5).float())
        record["roi_binary_ssim"] = ssim_metric((pred_roi >= 0.5).float(), (target_roi >= 0.5).float())
        full_cy_pred, full_cx_pred = interface_centroid_metric(pred)
        full_cy_target, full_cx_target = interface_centroid_metric(target)
        record["interface_centroid_y_pred"] = full_cy_pred
        record["interface_centroid_y_target"] = full_cy_target
        record["interface_centroid_y_abs_error"] = abs(full_cy_pred - full_cy_target)
        record["interface_centroid_x_pred"] = full_cx_pred
        record["interface_centroid_x_target"] = full_cx_target
        record["interface_centroid_x_abs_error"] = abs(full_cx_pred - full_cx_target)
        record["roi_edge_energy_pred"] = edge_energy_metric(pred_roi)
        record["roi_edge_energy_target"] = edge_energy_metric(target_roi)
        record["roi_edge_energy_abs_error"] = abs(
            float(record["roi_edge_energy_pred"]) - float(record["roi_edge_energy_target"])
        )
        roi_cy_pred, roi_cx_pred = interface_centroid_metric(pred_roi)
        roi_cy_target, roi_cx_target = interface_centroid_metric(target_roi)
        record["roi_interface_centroid_y_pred"] = roi_cy_pred
        record["roi_interface_centroid_y_target"] = roi_cy_target
        record["roi_interface_centroid_y_abs_error"] = abs(roi_cy_pred - roi_cy_target)
        record["roi_interface_centroid_x_pred"] = roi_cx_pred
        record["roi_interface_centroid_x_target"] = roi_cx_target
        record["roi_interface_centroid_x_abs_error"] = abs(roi_cx_pred - roi_cx_target)
        if prev_pred is not None:
            record["pred_change_magnitude"] = float((pred - prev_pred).abs().mean().item())
            record["target_change_magnitude"] = float((target - prev_target).abs().mean().item())
            prev_pred_roi = roi_crop(prev_pred)
            prev_target_roi = roi_crop(prev_target)
            record["roi_pred_change_magnitude"] = float((pred_roi - prev_pred_roi).abs().mean().item())
            record["roi_target_change_magnitude"] = float((target_roi - prev_target_roi).abs().mean().item())
        else:
            record["pred_change_magnitude"] = 0.0
            record["target_change_magnitude"] = 0.0
            record["roi_pred_change_magnitude"] = 0.0
            record["roi_target_change_magnitude"] = 0.0
        prev_pred = pred
        prev_target = target
        records.append(record)
    return records


def write_rollout_step_metrics(csv_path: Path, json_path: Path, records: list[dict[str, float | int | str]]) -> None:
    if not records:
        return
    fieldnames = list(records[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def model_device(module: nn.Module) -> torch.device:
    return next(module.parameters()).device


def stack_tensors(items: Iterable[torch.Tensor]) -> torch.Tensor:
    return torch.stack([item.float() for item in items], dim=0)
