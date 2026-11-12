from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from train_bubble_phi_archive6lite_case import (  # noqa: E402
    ConvBlock,
    bubble_prob_from_phi_np,
    build_coords,
    build_static_features,
    causal_weighted_loss,
    load_binary_mask,
    numeric_pngs,
    per_sample_area_loss,
    per_sample_centroid_loss,
    per_sample_circularity_loss,
    per_sample_l1,
    per_sample_weighted_l1,
    phi_from_bubble,
    render_example,
    set_seed,
    signed_distance_px_from_bubble,
)


def parse_frame_ranges(specs: list[str]) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    for spec in specs:
        for token in spec.replace(",", " ").split():
            if ":" in token:
                start_text, end_text = token.split(":", 1)
            elif "-" in token:
                start_text, end_text = token.split("-", 1)
            else:
                raise ValueError(f"Invalid frame range token '{token}'. Use start:end.")
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"Invalid frame range '{token}': end < start.")
            ranges.append((start, end))
    if not ranges:
        return ()
    ranges.sort()
    merged: list[list[int]] = []
    for start, end in ranges:
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return tuple((int(start), int(end)) for start, end in merged)


def build_selected_start_ordinals(num_frames: int, frame_ranges: tuple[tuple[int, int], ...]) -> np.ndarray:
    starts: list[np.ndarray] = []
    for start, end in frame_ranges:
        clipped_start = max(0, int(start))
        clipped_end = min(int(end), num_frames - 1)
        if clipped_end - clipped_start < 1:
            continue
        starts.append(np.arange(clipped_start, clipped_end, dtype=np.int64))
    if not starts:
        raise ValueError("No valid source starts remain after clipping frame ranges to the dataset.")
    return np.concatenate(starts, axis=0)


class FlexiblePhiHistoryDataset(Dataset):
    def __init__(
        self,
        phi: np.ndarray,
        sdf_px: np.ndarray,
        start_indices: np.ndarray,
        static: np.ndarray,
        history_k: int = 2,
        frame_ordinals: np.ndarray | None = None,
    ) -> None:
        self.phi = torch.from_numpy(phi.astype(np.float32))
        self.sdf_px = torch.from_numpy(sdf_px.astype(np.float32))
        self.start_indices = torch.from_numpy(start_indices.astype(np.int64))
        self.static = torch.from_numpy(static.astype(np.float32))
        self.history_k = int(history_k)
        self.frame_ordinals = None if frame_ordinals is None else np.asarray(frame_ordinals, dtype=np.int64)
        self.ordinal_to_row = (
            None
            if self.frame_ordinals is None
            else {int(ordinal): row for row, ordinal in enumerate(self.frame_ordinals.tolist())}
        )

    def __len__(self) -> int:
        return int(self.start_indices.numel())

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = int(self.start_indices[idx])
        if self.ordinal_to_row is None:
            hist_rows = [max(0, t - offset) for offset in range(self.history_k, -1, -1)]
            target_row = t + 1
        else:
            hist_ordinals = [max(0, t - offset) for offset in range(self.history_k, -1, -1)]
            try:
                hist_rows = [self.ordinal_to_row[int(ordinal)] for ordinal in hist_ordinals]
                target_row = self.ordinal_to_row[int(t + 1)]
            except KeyError as exc:
                raise KeyError(f"Sparse frame loading missed required frame ordinal {exc.args[0]} for source {t}.") from exc
        hist = [self.phi[row] for row in hist_rows]
        diffs = [hist[i + 1] - hist[i] for i in range(len(hist) - 1)]
        dynamic = torch.stack(hist + diffs, dim=0)
        features = torch.cat([dynamic, self.static], dim=0)
        return (
            features,
            self.phi[target_row : target_row + 1],
            self.sdf_px[target_row : target_row + 1],
            self.start_indices[idx],
            torch.tensor(t, dtype=torch.long),
        )


def probability_to_logit(prob: torch.Tensor, eps: float = 1.0e-4) -> torch.Tensor:
    prob = torch.clamp(prob, eps, 1.0 - eps)
    return torch.log(prob) - torch.log1p(-prob)


def phi_to_bubble_prob(phi: torch.Tensor) -> torch.Tensor:
    return torch.clamp(0.5 * (1.0 - phi), 0.0, 1.0)


def bubble_prob_to_phi(prob: torch.Tensor) -> torch.Tensor:
    return 1.0 - 2.0 * torch.clamp(prob, 0.0, 1.0)


def build_base_grid(height: int, width: int, device: torch.device, dtype: torch.dtype, batch: int) -> torch.Tensor:
    y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)
    return grid.expand(batch, -1, -1, -1)


def warp_probability_with_flow(prob: torch.Tensor, flow_px: torch.Tensor) -> torch.Tensor:
    _, _, height, width = prob.shape
    base = build_base_grid(height, width, prob.device, prob.dtype, prob.shape[0])
    denom_x = max(1, width - 1)
    denom_y = max(1, height - 1)
    dx = 2.0 * flow_px[:, 0] / float(denom_x)
    dy = 2.0 * flow_px[:, 1] / float(denom_y)
    disp = torch.stack([dx, dy], dim=-1)
    grid = base - disp
    return F.grid_sample(prob, grid, mode="bilinear", padding_mode="border", align_corners=True)


def per_sample_flow_tv(flow_px: torch.Tensor) -> torch.Tensor:
    dx = torch.abs(flow_px[..., :, 1:] - flow_px[..., :, :-1]).mean(dim=(1, 2, 3))
    dy = torch.abs(flow_px[..., 1:, :] - flow_px[..., :-1, :]).mean(dim=(1, 2, 3))
    return dx + dy


def per_sample_flow_mag(flow_px: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.sum(flow_px * flow_px, dim=1, keepdim=True) + 1.0e-8).mean(dim=(1, 2, 3))


class Archive6TransportPhiUNet(nn.Module):
    def __init__(self, in_channels: int, base_channels: int = 16, max_flow_px: float = 4.0) -> None:
        super().__init__()
        b = base_channels
        self.max_flow_px = float(max_flow_px)
        self.enc1 = ConvBlock(in_channels, b)
        self.enc2 = ConvBlock(b, b * 2)
        self.enc3 = ConvBlock(b * 2, b * 4)
        self.bottleneck = ConvBlock(b * 4, b * 8)
        self.up3 = ConvBlock(b * 8 + b * 4, b * 4)
        self.up2 = ConvBlock(b * 4 + b * 2, b * 2)
        self.up1 = ConvBlock(b * 2 + b, b)
        self.flow_head = nn.Conv2d(b, 2, 1)
        self.correction_head = nn.Conv2d(b, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, features: torch.Tensor, current_phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e1 = self.enc1(features)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        bottleneck = self.bottleneck(self.pool(e3))
        u3 = F.interpolate(bottleneck, size=e3.shape[-2:], mode="nearest")
        u3 = self.up3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(u3, size=e2.shape[-2:], mode="nearest")
        u2 = self.up2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(u2, size=e1.shape[-2:], mode="nearest")
        u1 = self.up1(torch.cat([u1, e1], dim=1))
        flow_px = self.max_flow_px * torch.tanh(self.flow_head(u1))
        correction_logit = self.correction_head(u1)
        current_prob = phi_to_bubble_prob(current_phi)
        prior_prob = warp_probability_with_flow(current_prob, flow_px)
        pred_prob = torch.sigmoid(probability_to_logit(prior_prob) + correction_logit)
        pred_phi = bubble_prob_to_phi(pred_prob)
        return pred_phi, prior_prob, flow_px, correction_logit


def make_features_for_history(history: list[np.ndarray], static: np.ndarray, history_k: int = 2) -> np.ndarray:
    hist = history[-(history_k + 1) :]
    if len(hist) < history_k + 1:
        hist = [hist[0]] * (history_k + 1 - len(hist)) + hist
    diffs = [hist[i + 1] - hist[i] for i in range(len(hist) - 1)]
    dynamic = np.stack(hist + diffs, axis=0).astype(np.float32)
    return np.concatenate([dynamic, static], axis=0).astype(np.float32)


def rollout_sequence(
    model: nn.Module,
    phi_stack: np.ndarray,
    start_ordinal: int,
    horizon: int,
    static: np.ndarray,
    device: torch.device,
    history_k: int = 2,
) -> np.ndarray:
    model.eval()
    history = [phi_stack[max(0, start_ordinal - offset)].copy() for offset in range(history_k, -1, -1)]
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(horizon):
            features = torch.from_numpy(make_features_for_history(history, static, history_k=history_k)[None]).to(device)
            current = torch.from_numpy(history[-1][None, None].astype(np.float32)).to(device)
            pred_phi, _, _, _ = model(features, current)
            pred_np = pred_phi.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)
            preds.append(pred_np)
            history = history[-history_k:] + [pred_np]
    return np.stack(preds, axis=0)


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
    frame_ranges: tuple[tuple[int, int], ...] = ()
    sparse_frame_loading: bool = False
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
    base_channels: int = 16
    history_k: int = 2
    max_flow_px: float = 4.0
    interface_weight: float = 0.75
    interface_band_px: float = 3.0
    area_weight: float = 0.15
    centroid_weight: float = 0.20
    circularity_weight: float = 0.02
    flow_tv_weight: float = 0.02
    flow_mag_weight: float = 0.002
    transport_prior_weight: float = 0.05
    prob_sharpness: float = 10.0
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True
    print_every: int = 100
    save_every: int = 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a phi-only Archive6 transport-prior bubble predictor.")
    parser.add_argument("--bubble-dir", type=Path, required=True)
    parser.add_argument("--heater-mask-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--frame-last", type=int, default=1000)
    parser.add_argument("--frame-range", action="append", default=[])
    parser.add_argument("--sparse-frame-loading", action="store_true")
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
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--history-k", type=int, default=2)
    parser.add_argument("--max-flow-px", type=float, default=4.0)
    parser.add_argument("--interface-weight", type=float, default=0.75)
    parser.add_argument("--interface-band-px", type=float, default=3.0)
    parser.add_argument("--area-weight", type=float, default=0.15)
    parser.add_argument("--centroid-weight", type=float, default=0.20)
    parser.add_argument("--circularity-weight", type=float, default=0.02)
    parser.add_argument("--flow-tv-weight", type=float, default=0.02)
    parser.add_argument("--flow-mag-weight", type=float, default=0.002)
    parser.add_argument("--transport-prior-weight", type=float, default=0.05)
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
    frame_ranges = parse_frame_ranges(list(args.frame_range))
    cfg = TrainConfig(
        bubble_dir=str(args.bubble_dir),
        heater_mask_path=str(args.heater_mask_path),
        output_dir=str(args.output_dir),
        frame_start=args.frame_start,
        frame_last=args.frame_last,
        frame_ranges=frame_ranges,
        sparse_frame_loading=args.sparse_frame_loading,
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
        base_channels=args.base_channels,
        history_k=args.history_k,
        max_flow_px=args.max_flow_px,
        interface_weight=args.interface_weight,
        interface_band_px=args.interface_band_px,
        area_weight=args.area_weight,
        centroid_weight=args.centroid_weight,
        circularity_weight=args.circularity_weight,
        flow_tv_weight=args.flow_tv_weight,
        flow_mag_weight=args.flow_mag_weight,
        transport_prior_weight=args.transport_prior_weight,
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
    selected_ranges = cfg.frame_ranges or ((int(cfg.frame_start), int(cfg.frame_last)),)
    selected_start_ordinals = build_selected_start_ordinals(len(frame_paths_all), selected_ranges)
    if cfg.sparse_frame_loading:
        required_ordinals: set[int] = set()
        for source_ordinal in selected_start_ordinals.tolist():
            for ordinal in range(max(0, int(source_ordinal) - int(cfg.history_k)), int(source_ordinal) + 2):
                if 0 <= ordinal < len(frame_paths_all):
                    required_ordinals.add(int(ordinal))
        loaded_ordinals = np.asarray(sorted(required_ordinals), dtype=np.int64)
        if loaded_ordinals.size == 0:
            raise ValueError("Sparse frame loading produced no required frames.")
        context_start = int(loaded_ordinals.min())
        context_last = int(loaded_ordinals.max())
        frame_paths = [frame_paths_all[int(ordinal)] for ordinal in loaded_ordinals.tolist()]
    else:
        context_start = max(0, int(selected_start_ordinals.min()) - int(cfg.history_k))
        context_last = min(len(frame_paths_all) - 1, max(end for _, end in selected_ranges))
        loaded_ordinals = np.arange(context_start, context_last + 1, dtype=np.int64)
        frame_paths = frame_paths_all[context_start : context_last + 1]
    if len(frame_paths) < 3:
        raise ValueError("Need at least three frames in the selected range.")
    frame_ids = np.asarray([int(path.stem) for path in frame_paths], dtype=np.int64)
    heater = load_binary_mask(Path(cfg.heater_mask_path), out_hw)
    phi_stack = np.stack([phi_from_bubble(load_binary_mask(path, out_hw)) for path in frame_paths], axis=0).astype(np.float32)
    bubble_stack = bubble_prob_from_phi_np(phi_stack)
    sdf_stack = np.stack([signed_distance_px_from_bubble(mask) for mask in bubble_stack], axis=0).astype(np.float32)
    x_coord, y_coord = build_coords(out_hw)
    static = build_static_features(heater, x_coord, y_coord)
    start_indices = selected_start_ordinals if cfg.sparse_frame_loading else selected_start_ordinals - int(context_start)

    if cfg.history_k < 0:
        raise ValueError("history_k must be non-negative")
    input_channels = 2 * int(cfg.history_k) + 6
    ds = FlexiblePhiHistoryDataset(
        phi_stack,
        sdf_stack,
        start_indices,
        static,
        history_k=cfg.history_k,
        frame_ordinals=loaded_ordinals if cfg.sparse_frame_loading else None,
    )
    loader = DataLoader(ds, batch_size=min(cfg.batch_size, len(ds)), shuffle=False, num_workers=0)
    model = Archive6TransportPhiUNet(in_channels=input_channels, base_channels=cfg.base_channels, max_flow_px=cfg.max_flow_px).to(device)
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
            "frame_start_ordinal": int(context_start),
            "frame_last_ordinal": int(context_last),
            "sparse_frame_loading": bool(cfg.sparse_frame_loading),
            "loaded_frame_ordinals": loaded_ordinals.tolist(),
            "selected_frame_ranges_ordinal": [[int(a), int(b)] for a, b in selected_ranges],
            "selected_source_starts_ordinal": selected_start_ordinals.tolist(),
            "first_frame_id": int(frame_ids[0]),
            "last_frame_id": int(frame_ids[-1]),
            "frame_ids": frame_ids.tolist(),
            "same_split_all": True,
            "split_indices": {
                "train": selected_start_ordinals.tolist(),
                "val": selected_start_ordinals.tolist(),
                "test": selected_start_ordinals.tolist(),
            },
            "output_resolution": [cfg.image_height, cfg.image_width],
            "input_channels": [
                *[f"phi_n_minus_{offset}" for offset in range(cfg.history_k, 0, -1)],
                "phi_n",
                *[f"dphi_history_{idx}" for idx in range(1, cfg.history_k + 1)],
                "heater_mask",
                "x_coord",
                "y_coord",
                "distance_to_heater",
                "distance_to_bottom",
            ],
            "formulation": "phi_next = phi_from_sigmoid(logit(warp(prob(phi_n), pseudo_flow)) + correction)",
            "history_k": int(cfg.history_k),
            "model_input_channels": int(input_channels),
            "uses_tau": False,
            "uses_measured_velocity": False,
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
            current_phi = features[:, cfg.history_k : cfg.history_k + 1]
            interface = torch.exp(-torch.abs(target_sdf_px) / max(1.0e-6, cfg.interface_band_px))
            interface_weight = 1.0 + cfg.interface_weight * interface

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg.amp and device.type == "cuda"):
                pred_phi, prior_prob, flow_px, _ = model(features, current_phi)
                target_prob = phi_to_bubble_prob(target_phi)
                prior_phi = bubble_prob_to_phi(prior_prob)
                sample_l1 = per_sample_l1(pred_phi, target_phi)
                sample_interface = per_sample_weighted_l1(pred_phi, target_phi, interface_weight)
                sample_area = per_sample_area_loss(pred_phi, target_phi, cfg.prob_sharpness)
                sample_centroid = per_sample_centroid_loss(pred_phi, target_phi, x_coord_t, y_coord_t, cfg.prob_sharpness)
                sample_circularity = per_sample_circularity_loss(pred_phi, target_phi, cfg.prob_sharpness)
                sample_prior = per_sample_l1(prior_phi, target_phi)
                sample_flow_tv = per_sample_flow_tv(flow_px)
                sample_flow_mag = per_sample_flow_mag(flow_px)
                sample_total = (
                    sample_l1
                    + cfg.interface_weight * sample_interface
                    + cfg.area_weight * sample_area
                    + cfg.centroid_weight * sample_centroid
                    + cfg.circularity_weight * sample_circularity
                    + cfg.transport_prior_weight * sample_prior
                    + cfg.flow_tv_weight * sample_flow_tv
                    + cfg.flow_mag_weight * sample_flow_mag
                )
                _ = target_prob
                loss, _ = causal_weighted_loss(sample_total, sample_l1, time_indices, cfg.causal_beta)
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                pred_eval, _, _, _ = model(features, current_phi)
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

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        rollout_h10 = rollout_sequence(model, phi_stack, 0, min(10, phi_stack.shape[0] - 1), static, device, history_k=cfg.history_k)
        rollout_h19 = rollout_sequence(model, phi_stack, 0, min(19, phi_stack.shape[0] - 1), static, device, history_k=cfg.history_k)
    h10 = min(10, phi_stack.shape[0] - 1)
    h19 = min(19, phi_stack.shape[0] - 1)
    h10_l1 = float(np.mean(np.abs(rollout_h10[-1] - phi_stack[h10])))
    h19_l1 = float(np.mean(np.abs(rollout_h19[-1] - phi_stack[h19])))

    test_l1_values: list[float] = []
    test_ssim_values: list[float] = []
    with torch.no_grad():
        for features, target_phi, _, _, _ in loader:
            features = features.to(device)
            target_phi = target_phi.to(device)
            current_phi = features[:, cfg.history_k : cfg.history_k + 1]
            pred_phi, _, _, _ = model(features, current_phi)
            test_l1_values.append(float(torch.mean(torch.abs(pred_phi - target_phi)).item()))
            pred_np = pred_phi.detach().cpu().numpy()
            target_np = target_phi.detach().cpu().numpy()
            for idx in range(pred_np.shape[0]):
                from skimage.metrics import structural_similarity

                test_ssim_values.append(
                    float(structural_similarity(target_np[idx, 0], pred_np[idx, 0], data_range=2.0))
                )

    metrics = {
        "best_epoch": int(best_epoch),
        "best_val_l1": float(best_val),
        "test_total_l1": float(np.mean(test_l1_values)),
        "test_mean_ssim": float(np.mean(test_ssim_values)),
        "h10_start0_l1": h10_l1,
        "h19_start0_l1": h19_l1,
        "num_frames": int(phi_stack.shape[0]),
        "frame_start_ordinal": int(context_start),
        "frame_last_ordinal": int(context_last),
        "sparse_frame_loading": bool(cfg.sparse_frame_loading),
        "loaded_frame_ordinals": loaded_ordinals.tolist(),
        "selected_frame_ranges_ordinal": [[int(a), int(b)] for a, b in selected_ranges],
        "selected_source_starts_ordinal": selected_start_ordinals.tolist(),
        "first_frame_id": int(frame_ids[0]),
        "last_frame_id": int(frame_ids[-1]),
        "same_split_all": True,
        "history_k": int(cfg.history_k),
        "uses_tau": False,
        "uses_measured_velocity": False,
        "runtime_seconds": float(time.time() - start_time),
    }
    save_json(output_dir / "config.json", asdict(cfg))
    save_json(output_dir / "train_history.json", {"history": history_rows})
    save_json(output_dir / "metrics.json", metrics)
    plot_history(output_dir / "loss_curve.png", history_rows)
    render_example(
        output_dir / "example_predictions.png",
        phi_stack[0],
        rollout_h10[-1],
        phi_stack[h10],
    )
    (output_dir / "summary.md").write_text(
        "\n".join(
            [
                "# Bubble Phi Archive6 Transport Case",
                "",
                "This run uses a phi-only Archive6-style transport prior.",
                "",
                "- No measured velocity field is required.",
                "- No tau/algebraic resolvent formulation is used.",
                f"- History: `phi^{{n-{cfg.history_k}}}` through `phi^n` plus finite differences.",
                "- The model learns a pseudo-motion field and a phase-logit correction.",
                "- Update: `p_next = sigmoid(logit(warp(p_n, flow)) + correction)`, `phi_next = 1 - 2 p_next`.",
                "",
                f"- best_epoch: `{best_epoch}`",
                f"- best_val_l1: `{best_val:.8f}`",
                f"- test_total_l1: `{metrics['test_total_l1']:.8f}`",
                f"- test_mean_ssim: `{metrics['test_mean_ssim']:.8f}`",
                f"- h10_start0_l1: `{h10_l1:.8f}`",
                f"- h19_start0_l1: `{h19_l1:.8f}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
