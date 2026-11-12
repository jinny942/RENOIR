from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.metrics import structural_similarity

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def numeric_pngs(root: Path) -> list[Path]:
    return sorted(path for path in root.glob("*.png") if re.fullmatch(r"\d+", path.stem))


def resize_gray(field: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    pil = Image.fromarray(np.round(np.clip(field, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    resized = pil.resize((out_hw[1], out_hw[0]), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def load_binary_mask(path: Path, out_hw: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    mask = (arr > 127).astype(np.float32)
    return resize_gray(mask, out_hw)


def phi_from_bubble(mask01: np.ndarray) -> np.ndarray:
    return (1.0 - 2.0 * mask01).astype(np.float32)


def bubble_prob_from_phi_np(phi: np.ndarray) -> np.ndarray:
    return (phi < 0.0).astype(np.float32)


def build_coords(out_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    y_lin = np.linspace(0.0, 1.0, out_hw[0], dtype=np.float32)[:, None]
    x_lin = np.linspace(0.0, 1.0, out_hw[1], dtype=np.float32)[None, :]
    y_coord = np.repeat(y_lin, out_hw[1], axis=1)
    x_coord = np.repeat(x_lin, out_hw[0], axis=0)
    return x_coord, y_coord


def signed_distance_px_from_bubble(mask01: np.ndarray) -> np.ndarray:
    inside = mask01 > 0.5
    outside = ~inside
    dist_outside = distance_transform_edt(outside).astype(np.float32)
    dist_inside = distance_transform_edt(inside).astype(np.float32)
    return dist_outside - dist_inside


def build_static_features(heater: np.ndarray, x_coord: np.ndarray, y_coord: np.ndarray) -> np.ndarray:
    heater_mask = heater > 0.5
    dist_to_heater = distance_transform_edt(~heater_mask).astype(np.float32)
    dist_to_heater = dist_to_heater / max(1.0, float(dist_to_heater.max()))
    dist_to_bottom = (1.0 - y_coord).astype(np.float32)
    return np.stack([heater, x_coord, y_coord, dist_to_heater, dist_to_bottom], axis=0).astype(np.float32)


class PhiHistoryDataset(Dataset):
    def __init__(
        self,
        phi: np.ndarray,
        sdf_px: np.ndarray,
        start_indices: np.ndarray,
        static: np.ndarray,
    ) -> None:
        self.phi = torch.from_numpy(phi.astype(np.float32))
        self.sdf_px = torch.from_numpy(sdf_px.astype(np.float32))
        self.start_indices = torch.from_numpy(start_indices.astype(np.int64))
        self.static = torch.from_numpy(static.astype(np.float32))

    def __len__(self) -> int:
        return int(self.start_indices.numel())

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = int(self.start_indices[idx])
        t0 = max(0, t - 2)
        t1 = max(0, t - 1)
        phi_nm2 = self.phi[t0]
        phi_nm1 = self.phi[t1]
        phi_n = self.phi[t]
        dphi_1 = phi_n - phi_nm1
        dphi_2 = phi_nm1 - phi_nm2
        dynamic = torch.stack([phi_nm2, phi_nm1, phi_n, dphi_1, dphi_2], dim=0)
        features = torch.cat([dynamic, self.static], dim=0)
        return features, self.phi[t + 1 : t + 2], self.sdf_px[t + 1 : t + 2], self.start_indices[idx], torch.tensor(t, dtype=torch.long)


def make_activation(name: str = "gelu") -> nn.Module:
    key = str(name).strip().lower()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU(inplace=False)
    if key == "tanh":
        return nn.Tanh()
    if key == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unsupported activation: {name!r}")


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, activation: str = "gelu") -> None:
        super().__init__()
        groups = max(1, min(8, out_channels // 8))
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            make_activation(activation),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            make_activation(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Archive6LitePhiUNet(nn.Module):
    def __init__(self, in_channels: int, base_channels: int = 16) -> None:
        super().__init__()
        b = base_channels
        self.enc1 = ConvBlock(in_channels, b)
        self.enc2 = ConvBlock(b, b * 2)
        self.enc3 = ConvBlock(b * 2, b * 4)
        self.bottleneck = ConvBlock(b * 4, b * 8)
        self.up3 = ConvBlock(b * 8 + b * 4, b * 4)
        self.up2 = ConvBlock(b * 4 + b * 2, b * 2)
        self.up1 = ConvBlock(b * 2 + b, b)
        self.tau_head = nn.Conv2d(b, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        u3 = F.interpolate(b, size=e3.shape[-2:], mode="nearest")
        u3 = self.up3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(u3, size=e2.shape[-2:], mode="nearest")
        u2 = self.up2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(u2, size=e1.shape[-2:], mode="nearest")
        u1 = self.up1(torch.cat([u1, e1], dim=1))
        return self.tau_head(u1)


def build_operator_symbol(height: int, width: int, alpha: float, device: torch.device) -> torch.Tensor:
    ky = 2.0 * math.pi * torch.fft.fftfreq(height, d=1.0, device=device)
    kx = 2.0 * math.pi * torch.fft.fftfreq(width, d=1.0, device=device)
    ky_grid, kx_grid = torch.meshgrid(ky, kx, indexing="ij")
    lap_symbol = 2.0 * torch.cos(kx_grid) + 2.0 * torch.cos(ky_grid) - 4.0
    return 1.0 - alpha * lap_symbol


def build_operator_symbol_continuous(height: int, width: int, alpha: float, device: torch.device) -> torch.Tensor:
    ky = 2.0 * math.pi * torch.fft.fftfreq(height, d=1.0, device=device)
    kx = 2.0 * math.pi * torch.fft.fftfreq(width, d=1.0, device=device)
    ky_grid, kx_grid = torch.meshgrid(ky, kx, indexing="ij")
    lap_symbol = -(kx_grid**2 + ky_grid**2)
    return 1.0 - alpha * lap_symbol


def exact_resolvent_step_periodic(rhs: torch.Tensor, alpha: float) -> torch.Tensor:
    _, _, h, w = rhs.shape
    symbol = build_operator_symbol(h, w, alpha, rhs.device)
    rhs_hat = torch.fft.fft2(rhs.squeeze(1).float())
    solved = torch.fft.ifft2(rhs_hat / symbol).real
    return solved.unsqueeze(1).to(rhs.dtype)


def exact_resolvent_step_periodic_continuous(rhs: torch.Tensor, alpha: float) -> torch.Tensor:
    _, _, h, w = rhs.shape
    symbol = build_operator_symbol_continuous(h, w, alpha, rhs.device)
    rhs_hat = torch.fft.fft2(rhs.squeeze(1).float())
    solved = torch.fft.ifft2(rhs_hat / symbol).real
    return solved.unsqueeze(1).to(rhs.dtype)


def soft_bubble_prob(phi: torch.Tensor, sharpness: float) -> torch.Tensor:
    return torch.sigmoid(-sharpness * phi)


def per_sample_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(pred - target), dim=(1, 2, 3))


def per_sample_weighted_l1(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    loss = torch.abs(pred - target) * weight
    return torch.mean(loss, dim=(1, 2, 3))


def per_sample_area_loss(pred_phi: torch.Tensor, target_phi: torch.Tensor, sharpness: float) -> torch.Tensor:
    pred_prob = soft_bubble_prob(pred_phi, sharpness)
    target_prob = (target_phi < 0.0).to(pred_phi.dtype)
    return torch.abs(pred_prob.mean(dim=(1, 2, 3)) - target_prob.mean(dim=(1, 2, 3)))


def per_sample_void_fraction_loss(pred_phi: torch.Tensor, target_phi: torch.Tensor, sharpness: float) -> torch.Tensor:
    return per_sample_area_loss(pred_phi, target_phi, sharpness)


def per_sample_quarter_void_fraction_loss(
    pred_phi: torch.Tensor,
    target_phi: torch.Tensor,
    sharpness: float,
    num_bands: int = 4,
) -> torch.Tensor:
    pred_prob = soft_bubble_prob(pred_phi, sharpness)
    target_prob = (target_phi < 0.0).to(pred_phi.dtype)
    height = int(pred_phi.shape[-2])
    bands = max(1, int(num_bands))
    band_losses: list[torch.Tensor] = []
    for band_idx in range(bands):
        y0 = int(round(height * band_idx / bands))
        y1 = int(round(height * (band_idx + 1) / bands))
        y1 = max(y0 + 1, min(height, y1))
        pred_band = pred_prob[..., y0:y1, :].mean(dim=(1, 2, 3))
        target_band = target_prob[..., y0:y1, :].mean(dim=(1, 2, 3))
        band_losses.append(torch.abs(pred_band - target_band))
    return torch.stack(band_losses, dim=0).mean(dim=0)


def per_sample_wall_site_density_loss(
    pred_phi: torch.Tensor,
    target_phi: torch.Tensor,
    sharpness: float,
    wall_band_px: int = 4,
) -> torch.Tensor:
    pred_prob = soft_bubble_prob(pred_phi, sharpness)
    target_prob = (target_phi < 0.0).to(pred_phi.dtype)
    height = int(pred_phi.shape[-2])
    width = int(pred_phi.shape[-1])
    band_px = min(max(1, int(wall_band_px)), height)
    pred_wall = torch.amax(pred_prob[..., height - band_px : height, :], dim=-2)
    target_wall = torch.amax(target_prob[..., height - band_px : height, :], dim=-2)

    def soft_run_count(occupancy: torch.Tensor) -> torch.Tensor:
        left_pad = torch.zeros_like(occupancy[..., :1])
        previous = torch.cat([left_pad, occupancy[..., :-1]], dim=-1)
        starts = torch.relu(occupancy - previous)
        return starts.sum(dim=(1, 2)) / max(1, width)

    return torch.abs(soft_run_count(pred_wall) - soft_run_count(target_wall))


def per_sample_bernoulli_kl_loss(pred_phi: torch.Tensor, target_phi: torch.Tensor, sharpness: float) -> torch.Tensor:
    pred_prob = torch.clamp(soft_bubble_prob(pred_phi, sharpness), min=1.0e-6, max=1.0 - 1.0e-6)
    target_prob = (target_phi < 0.0).to(pred_phi.dtype)
    kl = -(target_prob * torch.log(pred_prob) + (1.0 - target_prob) * torch.log(1.0 - pred_prob))
    return torch.mean(kl, dim=(1, 2, 3))


def per_sample_centroid_loss(
    pred_phi: torch.Tensor,
    target_phi: torch.Tensor,
    x_coord: torch.Tensor,
    y_coord: torch.Tensor,
    sharpness: float,
) -> torch.Tensor:
    pred_prob = soft_bubble_prob(pred_phi, sharpness)
    target_prob = (target_phi < 0.0).to(pred_phi.dtype)
    eps = pred_phi.new_tensor(1.0e-6)
    pred_mass = torch.clamp(pred_prob.sum(dim=(1, 2, 3)), min=eps)
    target_mass = torch.clamp(target_prob.sum(dim=(1, 2, 3)), min=eps)
    pred_cx = (pred_prob * x_coord).sum(dim=(1, 2, 3)) / pred_mass
    pred_cy = (pred_prob * y_coord).sum(dim=(1, 2, 3)) / pred_mass
    target_cx = (target_prob * x_coord).sum(dim=(1, 2, 3)) / target_mass
    target_cy = (target_prob * y_coord).sum(dim=(1, 2, 3)) / target_mass
    return torch.sqrt((pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2 + eps)


def per_sample_circularity_loss(pred_phi: torch.Tensor, target_phi: torch.Tensor, sharpness: float) -> torch.Tensor:
    pred_prob = soft_bubble_prob(pred_phi, sharpness)
    target_prob = (target_phi < 0.0).to(pred_phi.dtype)

    def circularity(prob: torch.Tensor) -> torch.Tensor:
        dx = prob[..., :, 1:] - prob[..., :, :-1]
        dy = prob[..., 1:, :] - prob[..., :-1, :]
        perimeter = torch.sum(torch.abs(dx), dim=(1, 2, 3)) + torch.sum(torch.abs(dy), dim=(1, 2, 3))
        area = torch.clamp(torch.sum(prob, dim=(1, 2, 3)), min=1.0)
        return perimeter * perimeter / torch.clamp(4.0 * math.pi * area, min=1.0e-6)

    return torch.abs(circularity(pred_prob) - circularity(target_prob))


def causal_weighted_loss(sample_total: torch.Tensor, sample_causal_base: torch.Tensor, time_indices: torch.Tensor, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    if sample_total.numel() == 0 or float(beta) <= 0.0:
        return torch.mean(sample_total), sample_total.new_ones(sample_total.shape)
    order = torch.argsort(time_indices)
    ordered_total = sample_total[order]
    ordered_base = sample_causal_base[order].detach()
    prefix = torch.cumsum(ordered_base, dim=0) - ordered_base
    weights = torch.exp(-float(beta) * prefix)
    loss = torch.mean(weights * ordered_total)
    restored = torch.empty_like(weights)
    restored[order] = weights
    return loss, restored


def make_features_for_history(history: list[np.ndarray], static: np.ndarray) -> np.ndarray:
    phi_nm2, phi_nm1, phi_n = history[-3], history[-2], history[-1]
    dphi_1 = phi_n - phi_nm1
    dphi_2 = phi_nm1 - phi_nm2
    dynamic = np.stack([phi_nm2, phi_nm1, phi_n, dphi_1, dphi_2], axis=0).astype(np.float32)
    return np.concatenate([dynamic, static], axis=0).astype(np.float32)


def rollout_sequence(
    model: nn.Module,
    phi_stack: np.ndarray,
    start_ordinal: int,
    horizon: int,
    static: np.ndarray,
    alpha: float,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    history = [
        phi_stack[max(0, start_ordinal - 2)].copy(),
        phi_stack[max(0, start_ordinal - 1)].copy(),
        phi_stack[start_ordinal].copy(),
    ]
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(horizon):
            features = torch.from_numpy(make_features_for_history(history, static)[None]).to(device)
            current = torch.from_numpy(history[-1][None, None].astype(np.float32)).to(device)
            tau = model(features)
            pred = exact_resolvent_step_periodic(current + tau, alpha)
            pred_np = pred.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)
            preds.append(pred_np)
            history = [history[-2], history[-1], pred_np]
    return np.stack(preds, axis=0)


def render_example(path: Path, start_phi: np.ndarray, pred_phi: np.ndarray, target_phi: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.0), dpi=120)
    fields = [
        np.where(start_phi < 0.0, 0.0, 1.0),
        np.where(pred_phi < 0.0, 0.0, 1.0),
        np.where(target_phi < 0.0, 0.0, 1.0),
        np.abs(pred_phi - target_phi),
    ]
    titles = ["start", "pred", "target", "|err|"]
    cmaps = ["gray", "gray", "gray", "magma"]
    vranges = [(0, 1), (0, 1), (0, 1), (0, 2)]
    for ax, field, title, cmap, (vmin, vmax) in zip(axes, fields, titles, cmaps, vranges):
        ax.imshow(field, cmap=cmap, origin="upper", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_history(path: Path, rows: list[dict[str, float]]) -> None:
    epochs = [row["epoch"] for row in rows]
    train_loss = [row["train_loss"] for row in rows]
    val_l1 = [row["val_l1"] for row in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=120)
    ax.plot(epochs, train_loss, label="train total")
    ax.plot(epochs, val_l1, label="val L1")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


@dataclass
class TrainConfig:
    bubble_dir: str
    heater_mask_path: str
    output_dir: str
    frame_start: int = 0
    frame_last: int = 1000
    image_width: int = 128
    image_height: int = 96
    batch_size: int = 128
    epochs: int = 10000
    lr: float = 1.0e-3
    min_lr: float = 1.0e-7
    warmup_epochs: int = 3
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    causal_beta: float = 100.0
    alpha: float = 0.02
    base_channels: int = 16
    interface_weight: float = 0.75
    interface_band_px: float = 3.0
    area_weight: float = 0.15
    centroid_weight: float = 0.20
    circularity_weight: float = 0.02
    prob_sharpness: float = 10.0
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True
    print_every: int = 100
    save_every: int = 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a history/location Archive6-lite exact-head phi predictor.")
    parser.add_argument("--bubble-dir", type=Path, required=True)
    parser.add_argument("--heater-mask-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--frame-last", type=int, default=1000)
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--min-lr", type=float, default=1.0e-7)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--causal-beta", type=float, default=100.0)
    parser.add_argument("--alpha", type=float, default=0.02)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--interface-weight", type=float, default=0.75)
    parser.add_argument("--interface-band-px", type=float, default=3.0)
    parser.add_argument("--area-weight", type=float, default=0.15)
    parser.add_argument("--centroid-weight", type=float, default=0.20)
    parser.add_argument("--circularity-weight", type=float, default=0.02)
    parser.add_argument("--prob-sharpness", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=1000)
    return parser.parse_args()


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        bubble_dir=str(args.bubble_dir),
        heater_mask_path=str(args.heater_mask_path),
        output_dir=str(args.output_dir),
        frame_start=args.frame_start,
        frame_last=args.frame_last,
        image_width=args.image_width,
        image_height=args.image_height,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        causal_beta=args.causal_beta,
        alpha=args.alpha,
        base_channels=args.base_channels,
        interface_weight=args.interface_weight,
        interface_band_px=args.interface_band_px,
        area_weight=args.area_weight,
        centroid_weight=args.centroid_weight,
        circularity_weight=args.circularity_weight,
        prob_sharpness=args.prob_sharpness,
        seed=args.seed,
        device=args.device,
        amp=not args.no_amp,
        print_every=args.print_every,
        save_every=args.save_every,
    )

    set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    out_hw = (cfg.image_height, cfg.image_width)

    frame_paths_all = numeric_pngs(Path(cfg.bubble_dir))
    frame_paths = frame_paths_all[cfg.frame_start : cfg.frame_last + 1]
    if len(frame_paths) < 3:
        raise ValueError("Need at least three frames in the selected range.")
    frame_ids = np.asarray([int(path.stem) for path in frame_paths], dtype=np.int64)
    heater = load_binary_mask(Path(cfg.heater_mask_path), out_hw)
    phi_stack = np.stack([phi_from_bubble(load_binary_mask(path, out_hw)) for path in frame_paths], axis=0).astype(np.float32)
    bubble_stack = bubble_prob_from_phi_np(phi_stack)
    sdf_stack = np.stack([signed_distance_px_from_bubble(mask) for mask in bubble_stack], axis=0).astype(np.float32)
    x_coord, y_coord = build_coords(out_hw)
    static = build_static_features(heater, x_coord, y_coord)
    start_indices = np.arange(0, phi_stack.shape[0] - 1, dtype=np.int64)

    ds = PhiHistoryDataset(phi_stack, sdf_stack, start_indices, static)
    loader = DataLoader(ds, batch_size=min(cfg.batch_size, len(ds)), shuffle=False, num_workers=0)
    model = Archive6LitePhiUNet(in_channels=10, base_channels=cfg.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and device.type == "cuda")
    x_coord_t = torch.from_numpy(x_coord[None, None].astype(np.float32)).to(device)
    y_coord_t = torch.from_numpy(y_coord[None, None].astype(np.float32)).to(device)

    def lr_at_epoch(epoch: int) -> float:
        if cfg.epochs <= 1:
            return cfg.min_lr
        if epoch <= cfg.warmup_epochs:
            if cfg.warmup_epochs <= 1:
                return cfg.lr
            frac = float(epoch - 1) / float(cfg.warmup_epochs - 1)
            return cfg.min_lr + frac * (cfg.lr - cfg.min_lr)
        progress = float(epoch - cfg.warmup_epochs) / float(max(1, cfg.epochs - cfg.warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_lr + cosine * (cfg.lr - cfg.min_lr)

    save_json(
        output_dir / "dataset_summary.json",
        {
            "num_frames": int(phi_stack.shape[0]),
            "num_transitions": int(len(start_indices)),
            "frame_start_ordinal": int(cfg.frame_start),
            "frame_last_ordinal": int(cfg.frame_last),
            "first_frame_id": int(frame_ids[0]),
            "last_frame_id": int(frame_ids[-1]),
            "frame_ids": frame_ids.tolist(),
            "same_split_all": True,
            "split_indices": {
                "train": start_indices.tolist(),
                "val": start_indices.tolist(),
                "test": start_indices.tolist(),
            },
            "output_resolution": [cfg.image_height, cfg.image_width],
            "input_channels": [
                "phi_n_minus_2",
                "phi_n_minus_1",
                "phi_n",
                "phi_n_minus_phi_n_minus_1",
                "phi_n_minus_1_minus_phi_n_minus_2",
                "heater_mask",
                "x_coord",
                "y_coord",
                "distance_to_heater",
                "distance_to_bottom",
            ],
            "alpha": float(cfg.alpha),
        },
    )

    history_rows: list[dict[str, float]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_val = math.inf
    best_epoch = -1
    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        current_lr = lr_at_epoch(epoch)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        model.train()
        total_train = 0.0
        total_val_l1 = 0.0
        total_seen = 0
        for features, target_phi, target_sdf_px, time_indices, _ in loader:
            features = features.to(device)
            target_phi = target_phi.to(device)
            target_sdf_px = target_sdf_px.to(device)
            time_indices = time_indices.to(device)
            current_phi = features[:, 2:3]
            interface = torch.exp(-torch.abs(target_sdf_px) / max(1.0e-6, cfg.interface_band_px))
            interface_weight = 1.0 + cfg.interface_weight * interface

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg.amp and device.type == "cuda"):
                tau = model(features)
                pred_phi = exact_resolvent_step_periodic(current_phi + tau, cfg.alpha)
                sample_l1 = per_sample_l1(pred_phi, target_phi)
                sample_interface = per_sample_weighted_l1(pred_phi, target_phi, interface_weight)
                sample_area = per_sample_area_loss(pred_phi, target_phi, cfg.prob_sharpness)
                sample_centroid = per_sample_centroid_loss(pred_phi, target_phi, x_coord_t, y_coord_t, cfg.prob_sharpness)
                sample_circularity = per_sample_circularity_loss(pred_phi, target_phi, cfg.prob_sharpness)
                sample_total = (
                    sample_l1
                    + cfg.interface_weight * sample_interface
                    + cfg.area_weight * sample_area
                    + cfg.centroid_weight * sample_centroid
                    + cfg.circularity_weight * sample_circularity
                )
                loss, _ = causal_weighted_loss(sample_total, sample_l1, time_indices, cfg.causal_beta)
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                tau_eval = model(features)
                pred_eval = exact_resolvent_step_periodic(current_phi + tau_eval, cfg.alpha)
                val_l1 = float(torch.mean(torch.abs(pred_eval - target_phi)).item())
                n = int(features.shape[0])
                total_train += float(loss.item()) * n
                total_val_l1 += val_l1 * n
                total_seen += n

        train_loss = total_train / max(1, total_seen)
        val_l1 = total_val_l1 / max(1, total_seen)
        row = {"epoch": float(epoch), "lr": float(current_lr), "train_loss": float(train_loss), "val_l1": float(val_l1)}
        history_rows.append(row)
        if val_l1 < best_val:
            best_val = val_l1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "config": asdict(cfg)}, output_dir / "best.pt")
        if epoch % cfg.print_every == 0 or epoch == 1 or epoch == cfg.epochs:
            print(f"[epoch {epoch:06d}] lr={current_lr:.3e} train={train_loss:.6e} val_l1={val_l1:.6e}", flush=True)
        if epoch % cfg.save_every == 0 or epoch == cfg.epochs:
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "config": asdict(cfg)}, output_dir / f"checkpoint_epoch_{epoch:06d}.pt")
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "config": asdict(cfg)}, output_dir / "last.pt")
            save_json(output_dir / f"l1_snapshot_epoch_{epoch:06d}.json", row)

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    total_l1_values: list[float] = []
    total_ssim_values: list[float] = []
    with torch.no_grad():
        for features, target_phi, _, _, _ in loader:
            features = features.to(device)
            target_phi = target_phi.to(device)
            current_phi = features[:, 2:3]
            pred_phi = exact_resolvent_step_periodic(current_phi + model(features), cfg.alpha)
            pred_np = pred_phi.detach().cpu().numpy()
            target_np = target_phi.detach().cpu().numpy()
            total_l1_values.extend(np.mean(np.abs(pred_np - target_np), axis=(1, 2, 3)).astype(float).tolist())
            total_ssim_values.extend(
                [
                    float(structural_similarity(pred_np[i, 0], target_np[i, 0], data_range=2.0))
                    for i in range(pred_np.shape[0])
                ]
            )

    example_pred = rollout_sequence(model, phi_stack, 0, 1, static, cfg.alpha, device)[0]
    render_example(output_dir / "example_predictions.png", phi_stack[0], example_pred, phi_stack[1])
    plot_history(output_dir / "loss_curve.png", history_rows)
    save_json(output_dir / "train_history.json", {"rows": history_rows})
    metrics = {
        "best_epoch": int(best_epoch),
        "best_val_l1": float(best_val),
        "test_total_l1": float(np.mean(total_l1_values)),
        "test_mean_ssim": float(np.mean(total_ssim_values)),
        "num_frames": int(phi_stack.shape[0]),
        "frame_start_ordinal": int(cfg.frame_start),
        "frame_last_ordinal": int(cfg.frame_last),
        "first_frame_id": int(frame_ids[0]),
        "last_frame_id": int(frame_ids[-1]),
        "same_split_all": True,
        "alpha": float(cfg.alpha),
        "runtime_seconds": float(time.time() - start_time),
    }
    save_json(output_dir / "metrics.json", metrics)
    save_json(output_dir / "config.json", asdict(cfg))
    (output_dir / "summary.md").write_text(
        "\n".join(
            [
                "# Bubble Phi Archive6-Lite Case",
                "",
                f"- Ordinal PNGs: `{cfg.frame_start}..{cfg.frame_last}`",
                f"- Actual frame IDs: `{frame_ids[0]}..{frame_ids[-1]}`",
                f"- Resolution: `{cfg.image_height} x {cfg.image_width}`",
                f"- Alpha: `{cfg.alpha}`",
                f"- Best epoch: `{best_epoch}`",
                f"- One-step L1: `{metrics['test_total_l1']:.8e}`",
                f"- One-step mean SSIM: `{metrics['test_mean_ssim']:.8f}`",
                "- Input: 3-frame phi history, two temporal deltas, heater, x/y, distance-to-heater, distance-to-bottom.",
                "- Loss: causal L1 plus interface-band, area, centroid, and circularity terms.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
