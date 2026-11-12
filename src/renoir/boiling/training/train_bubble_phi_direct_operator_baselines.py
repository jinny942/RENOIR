from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader, Dataset

THIS_DIR = Path(__file__).resolve().parent
RENOIR_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(RENOIR_ROOT) not in sys.path:
    sys.path.insert(0, str(RENOIR_ROOT))

from renoir.models.ldc_backbones import build_ldc_backbone  # noqa: E402
from train_bubble_phi_archive6lite_case import (  # noqa: E402
    build_coords,
    build_static_features,
    load_binary_mask,
    numeric_pngs,
    per_sample_bernoulli_kl_loss,
    per_sample_centroid_loss,
    per_sample_circularity_loss,
    per_sample_l1,
    per_sample_quarter_void_fraction_loss,
    per_sample_void_fraction_loss,
    phi_from_bubble,
    set_seed,
)
from train_bubble_phi_archive6transport_case import parse_frame_ranges  # noqa: E402
from train_bubble_phi_case7_exact_tau import (  # noqa: E402
    per_sample_hard_iou_dice,
    per_sample_phase_change_sign_loss,
    per_sample_soft_dice_loss,
    per_sample_soft_iou_loss,
    per_sample_vapor_change_loss,
)


@dataclass
class TrainConfig:
    bubble_dir: str
    heater_mask_path: str
    output_dir: str
    model_type: str = "fno"
    frame_ranges: tuple[tuple[int, int], ...] = ()
    image_width: int = 35
    image_height: int = 258
    input_frames: int = 20
    include_dphi: bool = True
    include_static: bool = True
    batch_size: int = 4
    epochs: int = 1200
    lr: float = 3.0e-5
    min_lr: float = 1.0e-6
    warmup_epochs: int = 3
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    base_channels: int = 32
    num_blocks: int = 4
    fno_modes1: int = 16
    fno_modes2: int = 12
    deeponet_basis_dim: int = 64
    deeponet_branch_hidden_dim: int = 128
    deeponet_trunk_hidden_dim: int = 128
    deeponet_trunk_depth: int = 3
    output_tanh_scale: float = 2.0
    rollout_train_steps: int = 20
    rollout_weight: float = 2.0
    rollout_step_weight_power: float = 2.0
    full_bptt_rollout: bool = False
    phase_loss_weight: float = 0.10
    void_fraction_weight: float = 2.0
    quarter_void_fraction_weight: float = 0.50
    kl_weight: float = 0.50
    soft_iou_weight: float = 3.0
    soft_dice_weight: float = 2.0
    vapor_change_weight: float = 1.0
    phase_change_sign_weight: float = 0.05
    phase_change_deadband: float = 0.02
    centroid_weight: float = 0.10
    circularity_weight: float = 0.005
    delta_tv_weight: float = 0.001
    prob_sharpness: float = 10.0
    select_recurrent_horizon: int = 20
    select_recurrent_starts: str = "300,800,1300"
    select_recurrent_weight: float = 0.25
    select_recurrent_iou_weight: float = 4.0
    select_recurrent_dice_weight: float = 1.0
    select_mask_iou_weight: float = 0.25
    select_mask_dice_weight: float = 0.05
    eval_horizons: tuple[int, ...] = (10, 19, 40, 100)
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True
    print_every: int = 10
    save_every: int = 100


class DirectPhiWindowDataset(Dataset):
    def __init__(self, phi: np.ndarray, source_ordinals: np.ndarray, input_frames: int, rollout_steps: int) -> None:
        self.phi = torch.from_numpy(phi.astype(np.float32))
        self.source_ordinals = torch.from_numpy(source_ordinals.astype(np.int64))
        self.input_frames = int(input_frames)
        self.rollout_steps = int(rollout_steps)

    def __len__(self) -> int:
        return int(self.source_ordinals.numel())

    def _history_indices(self, source_ordinal: int) -> list[int]:
        # Exactly input_frames frames ending at source_ordinal; early frames are left-padded.
        first = max(0, int(source_ordinal) - self.input_frames + 1)
        indices = list(range(first, int(source_ordinal) + 1))
        if len(indices) < self.input_frames:
            indices = [indices[0]] * (self.input_frames - len(indices)) + indices
        return indices[-self.input_frames :]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        source = int(self.source_ordinals[idx])
        history = self.phi[self._history_indices(source)]
        future = self.phi[source + 1 : source + 1 + self.rollout_steps]
        return history, future, self.source_ordinals[idx]


def selected_source_ordinals(num_frames: int, frame_ranges: tuple[tuple[int, int], ...], rollout_steps: int) -> np.ndarray:
    starts: list[np.ndarray] = []
    for start, end in frame_ranges:
        lo = max(0, int(start))
        hi = min(int(end), int(num_frames) - 1)
        if hi <= lo:
            continue
        arr = np.arange(lo, hi, dtype=np.int64)
        arr = arr[arr + int(rollout_steps) < int(num_frames)]
        if arr.size:
            starts.append(arr)
    if not starts:
        raise ValueError("No valid source ordinals remain after frame-range and rollout filtering.")
    return np.concatenate(starts, axis=0)


def build_direct_features(
    history: torch.Tensor,
    static: torch.Tensor,
    include_dphi: bool,
    include_static: bool,
) -> torch.Tensor:
    channels = [history]
    if bool(include_dphi) and history.shape[1] > 1:
        channels.append(history[:, 1:] - history[:, :-1])
    if bool(include_static):
        b, _, h, w = history.shape
        static_b = static.unsqueeze(0).expand(b, -1, h, w)
        channels.append(static_b)
    return torch.cat(channels, dim=1)


def model_predict_phi(model: torch.nn.Module, features: torch.Tensor, output_tanh_scale: float) -> torch.Tensor:
    raw = model(features)
    if float(output_tanh_scale) > 0.0:
        return torch.tanh(float(output_tanh_scale) * raw)
    return raw


def per_sample_tv(field: torch.Tensor) -> torch.Tensor:
    dx = torch.abs(field[..., :, 1:] - field[..., :, :-1]).mean(dim=(1, 2, 3))
    dy = torch.abs(field[..., 1:, :] - field[..., :-1, :]).mean(dim=(1, 2, 3))
    return dx + dy


def one_step_loss(
    pred_phi: torch.Tensor,
    target_phi: torch.Tensor,
    current_phi: torch.Tensor,
    cfg: TrainConfig,
    x_coord: torch.Tensor,
    y_coord: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    terms: dict[str, torch.Tensor] = {}
    terms["l1"] = per_sample_l1(pred_phi, target_phi)
    terms["void_fraction"] = per_sample_void_fraction_loss(pred_phi, target_phi, cfg.prob_sharpness)
    terms["quarter_void_fraction"] = per_sample_quarter_void_fraction_loss(pred_phi, target_phi, cfg.prob_sharpness)
    terms["kl_bce"] = per_sample_bernoulli_kl_loss(pred_phi, target_phi, cfg.prob_sharpness)
    terms["soft_iou"] = per_sample_soft_iou_loss(pred_phi, target_phi, cfg.prob_sharpness)
    terms["soft_dice"] = per_sample_soft_dice_loss(pred_phi, target_phi, cfg.prob_sharpness)
    terms["vapor_change"] = per_sample_vapor_change_loss(pred_phi, target_phi, current_phi, cfg.prob_sharpness)
    terms["phase_change_sign"] = per_sample_phase_change_sign_loss(
        pred_phi,
        target_phi,
        current_phi,
        cfg.phase_change_deadband,
    )
    terms["centroid"] = per_sample_centroid_loss(pred_phi, target_phi, x_coord, y_coord, cfg.prob_sharpness)
    terms["circularity"] = per_sample_circularity_loss(pred_phi, target_phi, cfg.prob_sharpness)
    terms["delta_tv"] = per_sample_tv(pred_phi - current_phi)
    weighted = (
        float(cfg.phase_loss_weight) * terms["l1"]
        + float(cfg.void_fraction_weight) * terms["void_fraction"]
        + float(cfg.quarter_void_fraction_weight) * terms["quarter_void_fraction"]
        + float(cfg.kl_weight) * terms["kl_bce"]
        + float(cfg.soft_iou_weight) * terms["soft_iou"]
        + float(cfg.soft_dice_weight) * terms["soft_dice"]
        + float(cfg.vapor_change_weight) * terms["vapor_change"]
        + float(cfg.phase_change_sign_weight) * terms["phase_change_sign"]
        + float(cfg.centroid_weight) * terms["centroid"]
        + float(cfg.circularity_weight) * terms["circularity"]
        + float(cfg.delta_tv_weight) * terms["delta_tv"]
    )
    means = {name: float(value.detach().mean().item()) for name, value in terms.items()}
    return weighted.mean(), means


def hard_metrics(pred_phi: torch.Tensor, target_phi: torch.Tensor) -> dict[str, float]:
    with torch.no_grad():
        iou, dice = per_sample_hard_iou_dice(pred_phi, target_phi, threshold=0.0)
        l1 = per_sample_l1(pred_phi, target_phi)
    return {
        "l1": float(l1.mean().item()),
        "iou": float(iou.mean().item()),
        "dice": float(dice.mean().item()),
    }


def rollout_loss_and_metrics(
    model: torch.nn.Module,
    history: torch.Tensor,
    future: torch.Tensor,
    static: torch.Tensor,
    cfg: TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    steps = int(future.shape[1])
    cur_history = history
    total = history.new_zeros(())
    accum: dict[str, list[float]] = {"l1": [], "iou": [], "dice": []}
    if steps <= 0:
        return total, {key: float("nan") for key in accum}
    weights = torch.ones(steps, device=history.device, dtype=history.dtype)
    if float(cfg.rollout_step_weight_power) > 0.0:
        idx = torch.arange(1, steps + 1, device=history.device, dtype=history.dtype)
        weights = (idx / float(steps)) ** float(cfg.rollout_step_weight_power)
    weights = weights / weights.sum().clamp_min(1.0e-8)
    for step in range(steps):
        current = cur_history[:, -1:]
        features = build_direct_features(cur_history, static, cfg.include_dphi, cfg.include_static)
        pred = model_predict_phi(model, features, cfg.output_tanh_scale)
        target = future[:, step : step + 1]
        step_loss, _ = one_step_loss(pred, target, current, cfg, static[1:2].unsqueeze(0), static[2:3].unsqueeze(0))
        total = total + weights[step] * step_loss
        metrics = hard_metrics(pred.detach(), target.detach())
        for key in accum:
            accum[key].append(metrics[key])
        cur_history = torch.cat([cur_history[:, 1:], pred], dim=1)
    return total, {key: float(np.mean(values)) for key, values in accum.items()}


def evaluate_one_step(
    model: torch.nn.Module,
    loader: DataLoader,
    static: torch.Tensor,
    cfg: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {"loss": 0.0, "l1": 0.0, "iou": 0.0, "dice": 0.0}
    count = 0
    with torch.no_grad():
        for history, future, _ in loader:
            history = history.to(device)
            future = future.to(device)
            current = history[:, -1:]
            target = future[:, :1]
            pred = model_predict_phi(
                model,
                build_direct_features(history, static, cfg.include_dphi, cfg.include_static),
                cfg.output_tanh_scale,
            )
            loss, _ = one_step_loss(
                pred,
                target,
                current,
                cfg,
                static[1:2].unsqueeze(0),
                static[2:3].unsqueeze(0),
            )
            metrics = hard_metrics(pred, target)
            batch = int(history.shape[0])
            totals["loss"] += float(loss.item()) * batch
            for key in ("l1", "iou", "dice"):
                totals[key] += metrics[key] * batch
            count += batch
    return {key: value / max(1, count) for key, value in totals.items()}


def history_from_phi_np(phi: np.ndarray, source_ordinal: int, input_frames: int) -> np.ndarray:
    first = max(0, int(source_ordinal) - int(input_frames) + 1)
    indices = list(range(first, int(source_ordinal) + 1))
    if len(indices) < int(input_frames):
        indices = [indices[0]] * (int(input_frames) - len(indices)) + indices
    return phi[np.asarray(indices[-int(input_frames) :], dtype=np.int64)]


def rollout_np(
    model: torch.nn.Module,
    phi: np.ndarray,
    source_ordinal: int,
    horizon: int,
    static: torch.Tensor,
    cfg: TrainConfig,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    hist_np = history_from_phi_np(phi, int(source_ordinal), int(cfg.input_frames))
    history = torch.from_numpy(hist_np.astype(np.float32))[None].to(device)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(int(horizon)):
            features = build_direct_features(history, static, cfg.include_dphi, cfg.include_static)
            pred = model_predict_phi(model, features, cfg.output_tanh_scale)
            preds.append(pred[0, 0].detach().cpu().numpy().astype(np.float32))
            history = torch.cat([history[:, 1:], pred], dim=1)
    return np.stack(preds, axis=0)


def binary_metrics_np(pred_phi: np.ndarray, target_phi: np.ndarray) -> dict[str, float]:
    pred = pred_phi < 0.0
    target = target_phi < 0.0
    inter = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    pred_sum = pred.sum()
    target_sum = target.sum()
    iou = 1.0 if union == 0 else float(inter / max(1, union))
    dice = 1.0 if pred_sum + target_sum == 0 else float(2.0 * inter / max(1, pred_sum + target_sum))
    return {
        "l1": float(np.mean(np.abs(pred_phi - target_phi))),
        "iou": iou,
        "dice": dice,
    }


def ssim_np(pred_phi: np.ndarray, target_phi: np.ndarray) -> float:
    pred_img = np.clip((1.0 - pred_phi) * 0.5, 0.0, 1.0)
    target_img = np.clip((1.0 - target_phi) * 0.5, 0.0, 1.0)
    return float(structural_similarity(target_img, pred_img, data_range=1.0))


def evaluate_rollout_starts(
    model: torch.nn.Module,
    phi: np.ndarray,
    starts: list[int],
    horizons: tuple[int, ...],
    static: torch.Tensor,
    cfg: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    out: dict[str, float] = {}
    max_h = max(int(h) for h in horizons)
    eligible = [int(s) for s in starts if 0 <= int(s) < len(phi) and int(s) + max_h < len(phi)]
    out["num_starts"] = float(len(eligible))
    if not eligible:
        for h in horizons:
            for key in ("l1", "iou", "dice", "ssim"):
                out[f"H{h}_{key}"] = float("nan")
        return out
    per_h: dict[int, dict[str, list[float]]] = {
        int(h): {"l1": [], "iou": [], "dice": [], "ssim": []} for h in horizons
    }
    for start in eligible:
        pred = rollout_np(model, phi, start, max_h, static, cfg, device)
        target = phi[start + 1 : start + 1 + max_h]
        for h in horizons:
            idx = int(h) - 1
            metrics = binary_metrics_np(pred[idx], target[idx])
            per_h[int(h)]["l1"].append(metrics["l1"])
            per_h[int(h)]["iou"].append(metrics["iou"])
            per_h[int(h)]["dice"].append(metrics["dice"])
            per_h[int(h)]["ssim"].append(ssim_np(pred[idx], target[idx]))
    for h, metrics in per_h.items():
        for key, values in metrics.items():
            out[f"H{h}_{key}"] = float(np.mean(values))
    return out


def parse_int_list(text: str) -> list[int]:
    if not text.strip():
        return []
    return [int(tok) for tok in text.replace(",", " ").split()]


def save_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, float]] = []
        for row in reader:
            parsed: dict[str, float] = {}
            for key, value in row.items():
                if value is None or value == "":
                    parsed[key] = float("nan")
                else:
                    parsed[key] = float(value)
            rows.append(parsed)
    return rows


def save_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def atomic_torch_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def save_resume_payload(
    path: Path,
    *,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    cfg: TrainConfig,
    dataset_summary: dict[str, object],
    runtime_sec: float,
    latest_payload: dict[str, float] | None = None,
) -> None:
    atomic_torch_save(
        {
            "epoch": int(epoch),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "config": asdict(cfg),
            "dataset_summary": dataset_summary,
            "runtime_sec": float(runtime_sec),
            "latest_payload": latest_payload,
        },
        path,
    )


def lr_at_epoch(epoch: int, cfg: TrainConfig) -> float:
    if cfg.epochs <= 1:
        return cfg.min_lr
    if epoch <= cfg.warmup_epochs:
        frac = 1.0 if cfg.warmup_epochs <= 1 else float(epoch - 1) / float(cfg.warmup_epochs - 1)
        return cfg.min_lr + frac * (cfg.lr - cfg.min_lr)
    progress = float(epoch - cfg.warmup_epochs) / float(max(1, cfg.epochs - cfg.warmup_epochs))
    return cfg.min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (cfg.lr - cfg.min_lr)


def require_finite(name: str, value: torch.Tensor, epoch: int, step: int | None = None) -> None:
    if torch.isfinite(value.detach()).all():
        return
    step_text = "" if step is None else f" step={step}"
    scalar = float(value.detach().mean().item()) if value.numel() else float("nan")
    raise FloatingPointError(f"nonfinite {name} at epoch={epoch}{step_text}: {scalar}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train direct phi-to-phi operator baselines for JEON phase fields.")
    parser.add_argument("--bubble-dir", type=Path, required=True)
    parser.add_argument("--heater-mask-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-type", choices=["fno", "deeponet", "k12_unet"], required=True)
    parser.add_argument("--frame-range", action="append", default=[])
    parser.add_argument("--image-width", type=int, default=35)
    parser.add_argument("--image-height", type=int, default=258)
    parser.add_argument("--input-frames", type=int, default=20)
    parser.add_argument("--no-dphi", action="store_true")
    parser.add_argument("--no-static", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--lr", type=float, default=3.0e-5)
    parser.add_argument("--min-lr", type=float, default=1.0e-6)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--fno-modes1", type=int, default=16)
    parser.add_argument("--fno-modes2", type=int, default=12)
    parser.add_argument("--deeponet-basis-dim", type=int, default=64)
    parser.add_argument("--deeponet-branch-hidden-dim", type=int, default=128)
    parser.add_argument("--deeponet-trunk-hidden-dim", type=int, default=128)
    parser.add_argument("--deeponet-trunk-depth", type=int, default=3)
    parser.add_argument("--output-tanh-scale", type=float, default=2.0)
    parser.add_argument("--rollout-train-steps", type=int, default=20)
    parser.add_argument("--rollout-weight", type=float, default=2.0)
    parser.add_argument("--rollout-step-weight-power", type=float, default=2.0)
    parser.add_argument(
        "--full-bptt-rollout",
        action="store_true",
        help="Keep the whole recurrent rollout graph. Default is detached-state sequential backward to avoid OOM.",
    )
    parser.add_argument("--phase-loss-weight", type=float, default=0.10)
    parser.add_argument("--void-fraction-weight", type=float, default=2.0)
    parser.add_argument("--quarter-void-fraction-weight", type=float, default=0.50)
    parser.add_argument("--kl-weight", type=float, default=0.50)
    parser.add_argument("--soft-iou-weight", type=float, default=3.0)
    parser.add_argument("--soft-dice-weight", type=float, default=2.0)
    parser.add_argument("--vapor-change-weight", type=float, default=1.0)
    parser.add_argument("--phase-change-sign-weight", type=float, default=0.05)
    parser.add_argument("--centroid-weight", type=float, default=0.10)
    parser.add_argument("--circularity-weight", type=float, default=0.005)
    parser.add_argument("--delta-tv-weight", type=float, default=0.001)
    parser.add_argument("--prob-sharpness", type=float, default=10.0)
    parser.add_argument("--select-recurrent-horizon", type=int, default=20)
    parser.add_argument("--select-recurrent-starts", type=str, default="300,800,1300")
    parser.add_argument("--select-recurrent-weight", type=float, default=0.25)
    parser.add_argument("--select-recurrent-iou-weight", type=float, default=4.0)
    parser.add_argument("--select-recurrent-dice-weight", type=float, default=1.0)
    parser.add_argument("--select-mask-iou-weight", type=float, default=0.25)
    parser.add_argument("--select-mask-dice-weight", type=float, default=0.05)
    parser.add_argument("--eval-horizons", type=str, default="10,19,40,100")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--best-checkpoint", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame_ranges = parse_frame_ranges(list(args.frame_range))
    if not frame_ranges:
        raise ValueError("At least one --frame-range is required.")
    cfg = TrainConfig(
        bubble_dir=str(args.bubble_dir),
        heater_mask_path=str(args.heater_mask_path),
        output_dir=str(args.output_dir),
        model_type=str(args.model_type),
        frame_ranges=frame_ranges,
        image_width=int(args.image_width),
        image_height=int(args.image_height),
        input_frames=int(args.input_frames),
        include_dphi=not bool(args.no_dphi),
        include_static=not bool(args.no_static),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        lr=float(args.lr),
        min_lr=float(args.min_lr),
        warmup_epochs=int(args.warmup_epochs),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        base_channels=int(args.base_channels),
        num_blocks=int(args.num_blocks),
        fno_modes1=int(args.fno_modes1),
        fno_modes2=int(args.fno_modes2),
        deeponet_basis_dim=int(args.deeponet_basis_dim),
        deeponet_branch_hidden_dim=int(args.deeponet_branch_hidden_dim),
        deeponet_trunk_hidden_dim=int(args.deeponet_trunk_hidden_dim),
        deeponet_trunk_depth=int(args.deeponet_trunk_depth),
        output_tanh_scale=float(args.output_tanh_scale),
        rollout_train_steps=int(args.rollout_train_steps),
        rollout_weight=float(args.rollout_weight),
        rollout_step_weight_power=float(args.rollout_step_weight_power),
        full_bptt_rollout=bool(args.full_bptt_rollout),
        phase_loss_weight=float(args.phase_loss_weight),
        void_fraction_weight=float(args.void_fraction_weight),
        quarter_void_fraction_weight=float(args.quarter_void_fraction_weight),
        kl_weight=float(args.kl_weight),
        soft_iou_weight=float(args.soft_iou_weight),
        soft_dice_weight=float(args.soft_dice_weight),
        vapor_change_weight=float(args.vapor_change_weight),
        phase_change_sign_weight=float(args.phase_change_sign_weight),
        centroid_weight=float(args.centroid_weight),
        circularity_weight=float(args.circularity_weight),
        delta_tv_weight=float(args.delta_tv_weight),
        prob_sharpness=float(args.prob_sharpness),
        select_recurrent_horizon=int(args.select_recurrent_horizon),
        select_recurrent_starts=str(args.select_recurrent_starts),
        select_recurrent_weight=float(args.select_recurrent_weight),
        select_recurrent_iou_weight=float(args.select_recurrent_iou_weight),
        select_recurrent_dice_weight=float(args.select_recurrent_dice_weight),
        select_mask_iou_weight=float(args.select_mask_iou_weight),
        select_mask_dice_weight=float(args.select_mask_dice_weight),
        eval_horizons=tuple(int(x) for x in parse_int_list(str(args.eval_horizons))),
        seed=int(args.seed),
        device=str(args.device),
        amp=not bool(args.no_amp),
        print_every=int(args.print_every),
        save_every=int(args.save_every),
    )
    set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    out_hw = (cfg.image_height, cfg.image_width)

    frame_paths = numeric_pngs(Path(cfg.bubble_dir))
    if not frame_paths:
        raise ValueError(f"No numeric PNGs found under {cfg.bubble_dir}")
    frame_ids = np.asarray([int(path.stem) for path in frame_paths], dtype=np.int64)
    if not np.array_equal(frame_ids, np.arange(len(frame_ids), dtype=np.int64)):
        raise ValueError("This direct baseline expects contiguous frame IDs 0..N-1.")

    heater = load_binary_mask(Path(cfg.heater_mask_path), out_hw)
    phi_stack = np.stack([phi_from_bubble(load_binary_mask(path, out_hw)) for path in frame_paths], axis=0).astype(np.float32)
    x_coord, y_coord = build_coords(out_hw)
    static_np = build_static_features(heater, x_coord, y_coord).astype(np.float32)
    static_t = torch.from_numpy(static_np).to(device)

    sources = selected_source_ordinals(len(frame_paths), cfg.frame_ranges, cfg.rollout_train_steps)
    dataset = DirectPhiWindowDataset(phi_stack, sources, cfg.input_frames, cfg.rollout_train_steps)
    loader = DataLoader(dataset, batch_size=min(cfg.batch_size, len(dataset)), shuffle=True, num_workers=0)
    eval_loader = DataLoader(dataset, batch_size=min(cfg.batch_size, len(dataset)), shuffle=False, num_workers=0)
    in_channels = (
        int(cfg.input_frames)
        + (int(cfg.input_frames) - 1 if cfg.include_dphi else 0)
        + (int(static_np.shape[0]) if cfg.include_static else 0)
    )
    model = build_ldc_backbone(
        cfg.model_type,
        modes1=cfg.fno_modes1,
        modes2=cfg.fno_modes2,
        basis_dim=cfg.deeponet_basis_dim,
        in_channels=in_channels,
        out_channels=1,
        width=cfg.base_channels,
        num_blocks=cfg.num_blocks,
        branch_hidden_dim=cfg.deeponet_branch_hidden_dim,
        trunk_hidden_dim=cfg.deeponet_trunk_hidden_dim,
        trunk_depth=cfg.deeponet_trunk_depth,
    ).to(device)
    parameter_count = {
        "trainable_parameter_elements": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "parameter_elements": int(sum(p.numel() for p in model.parameters())),
        "real_scalar_dof": int(sum((2 if p.is_complex() else 1) * p.numel() for p in model.parameters())),
        "complex_parameter_elements": int(sum(p.numel() for p in model.parameters() if p.is_complex())),
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp_enabled = bool(cfg.amp and device.type == "cuda" and cfg.model_type != "fno")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    selected_recurrent_starts = parse_int_list(cfg.select_recurrent_starts)
    dataset_summary = {
        "formulation": "direct phi-to-phi baseline; no tau, no resolvent",
        "input_window": "exactly input_frames phase fields -> next phase field",
        "input_frames": int(cfg.input_frames),
        "feature_channels": int(in_channels),
        "include_dphi": bool(cfg.include_dphi),
        "include_static": bool(cfg.include_static),
        "frame_ranges": [list(x) for x in cfg.frame_ranges],
        "num_frames": int(len(frame_paths)),
        "num_training_sources": int(len(sources)),
        "first_frame_id": int(frame_ids[0]),
        "last_frame_id": int(frame_ids[-1]),
        "same_split_all": True,
        "parameter_count": parameter_count,
        "loss_terms": {
            "L_one_step": "0.10 L1 + 2.00 L_void + 0.50 L_quarter_void + 0.50 L_KL/BCE + 3.00 L_soft_IoU + 2.00 L_soft_Dice + 1.00 L_vapor_change + 0.05 L_phase_change_sign + 0.10 L_centroid + 0.005 L_circularity + 0.001 TV(delta_phi)",
            "direct_baseline_change": "TV(tau) is replaced by TV(pred_phi-current_phi) because direct phi-to-phi has no tau field.",
            "rollout_training": "Default direct-baseline rollout training detaches the generated state before refeeding it, and accumulates step losses with sequential backward to avoid storing the full recurrent graph.",
        },
        "config": asdict(cfg),
    }
    save_json(output_dir / "dataset_summary.json", dataset_summary)
    save_json(output_dir / "config.json", asdict(cfg))

    history_path = output_dir / "train_history.csv"
    best_score = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_payload: dict[str, float] = {}
    rows = load_csv(history_path)
    start_epoch = 1
    prior_runtime_sec = 0.0
    if args.resume_checkpoint is not None:
        resume_payload = torch.load(args.resume_checkpoint, map_location=device)
        model.load_state_dict(resume_payload["model_state"], strict=True)
        if "optimizer_state" in resume_payload:
            optimizer.load_state_dict(resume_payload["optimizer_state"])
        if "scaler_state" in resume_payload:
            scaler.load_state_dict(resume_payload["scaler_state"])
        resumed_epoch = int(resume_payload["epoch"])
        start_epoch = resumed_epoch + 1
        prior_runtime_sec = float(resume_payload.get("runtime_sec", 0.0))
        rows = [row for row in rows if int(row.get("epoch", 0.0)) <= resumed_epoch]
        print(
            json.dumps(
                {
                    "resume_checkpoint": str(args.resume_checkpoint),
                    "resume_epoch": resumed_epoch,
                    "resume_start_epoch": start_epoch,
                    "history_rows_loaded": len(rows),
                },
                indent=2,
            ),
            flush=True,
        )
    best_checkpoint = args.best_checkpoint if args.best_checkpoint is not None else output_dir / "best.pt"
    if best_checkpoint.exists():
        best_resume_payload = torch.load(best_checkpoint, map_location="cpu")
        raw_best_payload = best_resume_payload.get("best_payload", {})
        if raw_best_payload:
            best_payload = {str(key): float(value) for key, value in raw_best_payload.items()}
            best_score = float(best_payload.get("selection_score", math.inf))
        model_state = best_resume_payload.get("model_state")
        if model_state is not None:
            best_state = {key: value.detach().cpu().clone() for key, value in model_state.items()}
    elif rows:
        best_payload = min(rows, key=lambda row: float(row.get("selection_score", math.inf))).copy()
        best_score = float(best_payload.get("selection_score", math.inf))
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    start_time = time.time()
    print(json.dumps(dataset_summary, indent=2), flush=True)

    for epoch in range(start_epoch, cfg.epochs + 1):
        lr = lr_at_epoch(epoch, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for history, future, _ in loader:
            history = history.to(device)
            future = future.to(device)
            optimizer.zero_grad(set_to_none=True)
            if bool(cfg.full_bptt_rollout):
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    current = history[:, -1:]
                    one_pred = model_predict_phi(
                        model,
                        build_direct_features(history, static_t, cfg.include_dphi, cfg.include_static),
                        cfg.output_tanh_scale,
                    )
                    one_loss, _ = one_step_loss(
                        one_pred,
                        future[:, :1],
                        current,
                        cfg,
                        static_t[1:2].unsqueeze(0),
                        static_t[2:3].unsqueeze(0),
                    )
                    roll_loss, _ = rollout_loss_and_metrics(model, history, future, static_t, cfg)
                    loss = one_loss + float(cfg.rollout_weight) * roll_loss
                require_finite("loss", loss, epoch)
                scaler.scale(loss).backward()
                loss_value = float(loss.detach().item())
            else:
                steps = int(future.shape[1])
                step_weights = torch.ones(steps, device=device, dtype=history.dtype)
                if float(cfg.rollout_step_weight_power) > 0.0 and steps > 0:
                    idx = torch.arange(1, steps + 1, device=device, dtype=history.dtype)
                    step_weights = (idx / float(steps)) ** float(cfg.rollout_step_weight_power)
                step_weights = step_weights / step_weights.sum().clamp_min(1.0e-8)
                loss_value = 0.0
                cur_history = history
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    current = history[:, -1:]
                    one_pred = model_predict_phi(
                        model,
                        build_direct_features(history, static_t, cfg.include_dphi, cfg.include_static),
                        cfg.output_tanh_scale,
                    )
                    one_loss, _ = one_step_loss(
                        one_pred,
                        future[:, :1],
                        current,
                        cfg,
                        static_t[1:2].unsqueeze(0),
                        static_t[2:3].unsqueeze(0),
                    )
                require_finite("one_step_loss", one_loss, epoch, 0)
                scaler.scale(one_loss).backward()
                loss_value += float(one_loss.detach().item())
                for step in range(steps):
                    with torch.autocast(device_type=device.type, enabled=amp_enabled):
                        current = cur_history[:, -1:]
                        pred = model_predict_phi(
                            model,
                            build_direct_features(cur_history, static_t, cfg.include_dphi, cfg.include_static),
                            cfg.output_tanh_scale,
                        )
                        step_loss, _ = one_step_loss(
                            pred,
                            future[:, step : step + 1],
                            current,
                            cfg,
                            static_t[1:2].unsqueeze(0),
                            static_t[2:3].unsqueeze(0),
                        )
                        weighted_step_loss = float(cfg.rollout_weight) * step_weights[step] * step_loss
                    require_finite("rollout_step_loss", weighted_step_loss, epoch, step + 1)
                    scaler.scale(weighted_step_loss).backward()
                    loss_value += float(weighted_step_loss.detach().item())
                    cur_history = torch.cat([cur_history[:, 1:], pred.detach()], dim=1)
            if cfg.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            batch = int(history.shape[0])
            train_loss_sum += loss_value * batch
            train_count += batch

        val = evaluate_one_step(model, eval_loader, static_t, cfg, device)
        recurrent = evaluate_rollout_starts(
            model,
            phi_stack,
            selected_recurrent_starts,
            (max(1, int(cfg.select_recurrent_horizon)),),
            static_t,
            cfg,
            device,
        )
        hkey = f"H{max(1, int(cfg.select_recurrent_horizon))}"
        recurrent_l1 = recurrent.get(f"{hkey}_l1", float("nan"))
        recurrent_iou = recurrent.get(f"{hkey}_iou", float("nan"))
        recurrent_dice = recurrent.get(f"{hkey}_dice", float("nan"))
        score = (
            val["l1"]
            + float(cfg.select_recurrent_weight) * recurrent_l1
            - float(cfg.select_recurrent_iou_weight) * recurrent_iou
            - float(cfg.select_recurrent_dice_weight) * recurrent_dice
            - float(cfg.select_mask_iou_weight) * val["iou"]
            - float(cfg.select_mask_dice_weight) * val["dice"]
        )
        if not math.isfinite(float(score)):
            raise FloatingPointError(f"nonfinite selection score at epoch={epoch}: {score}")
        row = {
            "epoch": float(epoch),
            "lr": float(lr),
            "train_loss": train_loss_sum / max(1, train_count),
            "val_loss": float(val["loss"]),
            "val_l1": float(val["l1"]),
            "val_iou": float(val["iou"]),
            "val_dice": float(val["dice"]),
            "recurrent_l1": float(recurrent_l1),
            "recurrent_iou": float(recurrent_iou),
            "recurrent_dice": float(recurrent_dice),
            "selection_score": float(score),
        }
        rows.append(row)
        if score < best_score:
            best_score = float(score)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_payload = row.copy()
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "model_state": best_state,
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "config": asdict(cfg),
                    "dataset_summary": dataset_summary,
                    "best_payload": best_payload,
                    "runtime_sec": prior_runtime_sec + (time.time() - start_time),
                },
                output_dir / "best.pt",
            )
        if epoch % max(1, int(cfg.print_every)) == 0 or epoch == 1:
            print(
                f"epoch {epoch:04d} | train={row['train_loss']:.6f} | val_l1={row['val_l1']:.5f} "
                f"| val_iou={row['val_iou']:.4f} | rec_l1={row['recurrent_l1']:.5f} "
                f"| rec_iou={row['recurrent_iou']:.4f} | score={row['selection_score']:.5f}",
                flush=True,
            )
            save_csv(history_path, rows)
            save_resume_payload(
                output_dir / "latest.pt",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                cfg=cfg,
                dataset_summary=dataset_summary,
                runtime_sec=prior_runtime_sec + (time.time() - start_time),
                latest_payload=row.copy(),
            )
        if epoch % max(1, int(cfg.save_every)) == 0:
            save_csv(history_path, rows)
            save_resume_payload(
                output_dir / f"checkpoint_epoch_{epoch:06d}.pt",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                cfg=cfg,
                dataset_summary=dataset_summary,
                runtime_sec=prior_runtime_sec + (time.time() - start_time),
                latest_payload=row.copy(),
            )

    save_csv(history_path, rows)
    if best_state is None:
        raise RuntimeError("No best state was saved.")
    model.load_state_dict(best_state, strict=True)
    final_rollout = evaluate_rollout_starts(
        model,
        phi_stack,
        selected_recurrent_starts,
        cfg.eval_horizons,
        static_t,
        cfg,
        device,
    )
    metrics = {
        "best": best_payload,
        "final_eval_on_best": final_rollout,
        "runtime_sec": prior_runtime_sec + (time.time() - start_time),
    }
    save_json(output_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
