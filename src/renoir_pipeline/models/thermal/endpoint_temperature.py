#!/usr/bin/env python3
from __future__ import annotations

from defense_paths import repo_path, data_path

from pathlib import Path
import argparse
import csv
import json
import math
import os
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy import signal
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = repo_path()
DATASET_ROOT = Path(str(data_path('kdh', '')))
PREPARED_ROOT = ROOT / "data/phase"
INTERP_CASE_ROOT = (
    ROOT
    / "bubble_spectral_results/multihf_k12_interpolation_analysis/"
    / "interpolation_products/cases/mid_high_from_mid_low_high/frame_outputs"
)
OUT_ROOT = ROOT / "outputs/tr_ir_endpoints"

HEAT_FLUXES = ()  # supply operating conditions through the calling CLI
HEIGHT = 258
WIDTH = 35
TEMP_MIN_C = 100.0
TEMP_MAX_C = 140.0
TEMP_RANGE_C = TEMP_MAX_C - TEMP_MIN_C
FRAME_COUNT = 1800
LAST800_BLOCKS = (
    "train_block10_start1000",
    "train_block11_start1100",
    "train_block12_start1200",
    "validation_block13_start1300",
    "test_block14_start1400",
    "train_block15_start1500",
    "train_block16_start1600",
    "train_block17_start1700",
)
CONDITION_MODES = ("true_history", "all_liquid_history", "all_vapor_history")
MODEL_KINDS = ("GT", "direct", "interpolated")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_savefig(fig, path: Path, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, **kwargs)
    os.replace(tmp, path)


def atomic_save_image(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    image.save(tmp)
    os.replace(tmp, path)


def temperature_csv_path(heat_flux: int, ordinal: int) -> Path:
    return DATASET_ROOT / str(int(heat_flux)) / "IR_numbered" / f"{int(ordinal) + 1:06d}.csv"


def load_temperature_csv_resized(path: Path) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        values = np.fromfile(path, sep=",", dtype=np.float32)
    expected = 216 * 46
    if values.size != expected:
        raise ValueError(f"Unexpected CSV value count for {path}: got {values.size}, expected {expected}")
    field = values.reshape(216, 46)[8:216, :]
    image = Image.fromarray(field.astype(np.float32), mode="F")
    image = image.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32)


def normalize_temperature(temp_c: np.ndarray) -> np.ndarray:
    return np.clip((temp_c - TEMP_MIN_C) / TEMP_RANGE_C, 0.0, 1.0).astype(np.float32)


def denormalize_temperature(temp_norm: np.ndarray) -> np.ndarray:
    return (TEMP_MIN_C + TEMP_RANGE_C * temp_norm).astype(np.float32)


def prepared_tr_path(heat_flux: int, ordinal: int) -> tuple[Path, str]:
    black = PREPARED_ROOT / f"jeon_tr_{int(heat_flux)}" / "binary_vapor_black" / f"{int(ordinal):05d}.png"
    if black.exists():
        return black, "binary_vapor_black"
    white = PREPARED_ROOT / f"jeon_tr_{int(heat_flux)}" / "binary_vapor_white" / f"{int(ordinal):05d}.png"
    if white.exists():
        return white, "binary_vapor_white_inverted_to_black"
    raise FileNotFoundError(f"Missing clean decontaminated TR for heat flux {heat_flux}, ordinal {ordinal}")


def load_vapor_mask_black_semantics(path: Path, source_kind: str | None = None) -> np.ndarray:
    img = Image.open(path).convert("L")
    if img.size != (WIDTH, HEIGHT):
        img = img.resize((WIDTH, HEIGHT), Image.Resampling.NEAREST)
    arr = np.asarray(img, dtype=np.uint8)
    if source_kind == "binary_vapor_white_inverted_to_black":
        # Source image is white-vapor, but this cache/run stores semantic vapor
        # as the black phase after inversion.
        vapor = arr >= 128
    else:
        vapor = arr < 128
    return vapor.astype(np.float32)


def load_vapor_mask_from_black_png(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    if img.size != (WIDTH, HEIGHT):
        img = img.resize((WIDTH, HEIGHT), Image.Resampling.NEAREST)
    return (np.asarray(img, dtype=np.uint8) < 128).astype(np.float32)


def phase_features(vapor_mask: np.ndarray) -> np.ndarray:
    vapor = np.asarray(vapor_mask, dtype=np.float32)
    liquid = 1.0 - vapor
    vapor_bool = vapor > 0.5
    liquid_bool = ~vapor_bool
    diag = float(math.sqrt(HEIGHT * HEIGHT + WIDTH * WIDTH))
    dist_to_vapor = ndi.distance_transform_edt(liquid_bool).astype(np.float32) / diag
    dist_to_liquid = ndi.distance_transform_edt(vapor_bool).astype(np.float32) / diag
    signed = np.clip(dist_to_vapor - dist_to_liquid, -1.0, 1.0)
    if vapor_bool.any() and liquid_bool.any():
        edge = np.logical_xor(ndi.binary_dilation(vapor_bool), ndi.binary_erosion(vapor_bool)).astype(np.float32)
    elif vapor_bool.any():
        edge = np.ones_like(vapor, dtype=np.float32)
    else:
        edge = np.zeros_like(vapor, dtype=np.float32)
    y = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, WIDTH, dtype=np.float32)[None, :]
    y_grid = np.repeat(y, WIDTH, axis=1)
    x_grid = np.repeat(x, HEIGHT, axis=0)
    alpha = np.full_like(vapor, float(vapor.mean()), dtype=np.float32)
    return np.stack([vapor, liquid, signed, edge, y_grid, x_grid, alpha], axis=0).astype(np.float32)


def build_cache(heat_flux: int, cache_path: Path, force: bool = False) -> Path:
    if cache_path.exists() and not force:
        return cache_path
    features = np.empty((FRAME_COUNT, 7, HEIGHT, WIDTH), dtype=np.float32)
    targets = np.empty((FRAME_COUNT, 1, HEIGHT, WIDTH), dtype=np.float32)
    masks = np.empty((FRAME_COUNT, HEIGHT, WIDTH), dtype=np.float32)
    source_kinds: list[str] = []
    for ordinal in range(FRAME_COUNT):
        tr_path, source_kind = prepared_tr_path(heat_flux, ordinal)
        temp_path = temperature_csv_path(heat_flux, ordinal)
        vapor = load_vapor_mask_black_semantics(tr_path, source_kind)
        temp = normalize_temperature(load_temperature_csv_resized(temp_path))
        features[ordinal] = phase_features(vapor)
        targets[ordinal, 0] = temp
        masks[ordinal] = vapor
        source_kinds.append(source_kind)
        if (ordinal + 1) % 300 == 0:
            print(f"[cache {heat_flux}] {ordinal + 1:04d}/{FRAME_COUNT:04d}", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f".{cache_path.name}.tmp")
    np.savez_compressed(
        tmp,
        features=features,
        targets=targets,
        masks=masks,
        ordinals=np.arange(FRAME_COUNT, dtype=np.int32),
        heat_flux=np.asarray(int(heat_flux), dtype=np.int32),
        tr_black_semantics="vapor pixels are black in the model input; white-vapor source folders were inverted semantically",
        tr_source_kinds=np.asarray(source_kinds),
        target_temperature_c_min=np.asarray(TEMP_MIN_C, dtype=np.float32),
        target_temperature_c_max=np.asarray(TEMP_MAX_C, dtype=np.float32),
        target_source="direct Celsius IR_numbered CSV, crop rows 8:216, bilinear resize to 35x258",
    )
    os.replace(str(tmp) + ".npz", cache_path)
    print(f"[cache {heat_flux}] wrote {cache_path}", flush=True)
    return cache_path


class TRIRDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray, indices: np.ndarray):
        self.features = features
        self.targets = targets
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        j = int(self.indices[idx])
        return torch.from_numpy(self.features[j]), torch.from_numpy(self.targets[j])


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(4, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(4, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Generator(nn.Module):
    def __init__(self, in_ch: int = 7, base: int = 16):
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
    def __init__(self, in_ch: int = 8, base: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base, base * 2, 4, stride=2, padding=1),
            nn.GroupNorm(4, base * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1),
            nn.GroupNorm(4, base * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 4, 1, 3, padding=1),
        )

    def forward(self, condition: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([condition, target], dim=1))


def split_indices(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n, dtype=np.int64)
    rng.shuffle(idx)
    train_end = int(round(0.80 * n))
    val_end = train_end + int(round(0.10 * n))
    return {
        "train": np.sort(idx[:train_end]),
        "val": np.sort(idx[train_end:val_end]),
        "test": np.sort(idx[val_end:]),
    }


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pdx = pred[..., :, 1:] - pred[..., :, :-1]
    tdx = target[..., :, 1:] - target[..., :, :-1]
    pdy = pred[..., 1:, :] - pred[..., :-1, :]
    tdy = target[..., 1:, :] - target[..., :-1, :]
    return F.l1_loss(pdx, tdx) + F.l1_loss(pdy, tdy)


def run_validation(model: Generator, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    sums = {"l1": 0.0, "rmse_c": 0.0, "grad": 0.0}
    count = 0
    with torch.no_grad():
        for features, target in loader:
            features = features.to(device=device, dtype=torch.float32)
            target = target.to(device=device, dtype=torch.float32)
            pred = model(features)
            b = int(features.shape[0])
            count += b
            l1 = F.l1_loss(pred, target).item()
            rmse_c = torch.sqrt(torch.mean((pred - target) ** 2)).item() * TEMP_RANGE_C
            grad = gradient_loss(pred, target).item()
            sums["l1"] += l1 * b
            sums["rmse_c"] += rmse_c * b
            sums["grad"] += grad * b
    return {k: v / max(count, 1) for k, v in sums.items()}


def save_training_preview(
    model: Generator,
    features: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray,
    path: Path,
    device: torch.device,
) -> None:
    chosen = np.asarray(indices[:6], dtype=np.int64)
    if not len(chosen):
        return
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(features[chosen]).to(device=device, dtype=torch.float32)).cpu().numpy()[:, 0]
    fig, axes = plt.subplots(len(chosen), 4, figsize=(7.5, 1.8 * len(chosen)), squeeze=False)
    for r, idx in enumerate(chosen):
        panels = [
            features[idx, 0],
            denormalize_temperature(targets[idx, 0]),
            denormalize_temperature(pred[r]),
            TEMP_RANGE_C * (pred[r] - targets[idx, 0]),
        ]
        titles = ["TR vapor mask", "target C", "pred C", "pred-target C"]
        for ax, panel, title in zip(axes[r], panels, titles):
            ax.set_axis_off()
            if title == "TR vapor mask":
                ax.imshow(panel, cmap="gray_r", vmin=0, vmax=1)
            elif title == "pred-target C":
                ax.imshow(panel, cmap="coolwarm", vmin=-3, vmax=3)
            else:
                ax.imshow(panel, cmap="jet", vmin=110, vmax=130)
            ax.set_title(title, fontsize=8)
    fig.tight_layout()
    atomic_savefig(fig, path, dpi=160)
    plt.close(fig)


def train_one(heat_flux: int, args: argparse.Namespace) -> Path:
    run_dir = OUT_ROOT / "models" / f"jeon_tr_{int(heat_flux)}_black_vapor_cgan"
    best_path = run_dir / "best.pt"
    if best_path.exists() and not args.force_train:
        print(f"[train {heat_flux}] found existing {best_path}; skipping", flush=True)
        return best_path

    cache_path = OUT_ROOT / "cache" / f"jeon_tr_{int(heat_flux)}_black_vapor_temperature_cache.npz"
    build_cache(heat_flux, cache_path, force=args.force_cache)
    cache = np.load(cache_path)
    features = cache["features"].astype(np.float32)
    targets = cache["targets"].astype(np.float32)
    splits = split_indices(len(features), args.seed + int(heat_flux))
    train_loader = DataLoader(
        TRIRDataset(features, targets, splits["train"]),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        TRIRDataset(features, targets, splits["val"]),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device(args.device)
    gen = Generator(base=args.base_channels).to(device)
    dis = PatchDiscriminator(base=args.base_channels).to(device)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.5, 0.999), weight_decay=args.weight_decay)
    opt_d = torch.optim.AdamW(dis.parameters(), lr=args.lr, betas=(0.5, 0.999), weight_decay=args.weight_decay)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "heat_flux": int(heat_flux),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "device": str(args.device),
        "base_channels": int(args.base_channels),
        "temperature_min_C": TEMP_MIN_C,
        "temperature_max_C": TEMP_MAX_C,
        "cache_path": str(cache_path),
        "input_semantics": "black vapor, white liquid; white-vapor clean sources are inverted semantically",
        "target_source": "direct Celsius IR_numbered CSV resized to 35x258",
        "loss": "LSGAN adversarial + L1 + gradient",
        "seed": int(args.seed),
    }
    atomic_write_text(run_dir / "config.json", json.dumps(config, indent=2))

    history: list[dict[str, object]] = []
    best_score = float("inf")
    mse = nn.MSELoss()
    for epoch in range(1, args.epochs + 1):
        gen.train()
        dis.train()
        sums = {"g": 0.0, "d": 0.0, "l1": 0.0, "adv": 0.0, "grad": 0.0}
        count = 0
        for features_b, target_b in train_loader:
            features_b = features_b.to(device=device, dtype=torch.float32)
            target_b = target_b.to(device=device, dtype=torch.float32)
            b = int(features_b.shape[0])
            count += b

            with torch.no_grad():
                fake_detached = gen(features_b).detach()
            opt_d.zero_grad(set_to_none=True)
            pred_real = dis(features_b, target_b)
            pred_fake = dis(features_b, fake_detached)
            d_loss = 0.5 * (mse(pred_real, torch.ones_like(pred_real)) + mse(pred_fake, torch.zeros_like(pred_fake)))
            d_loss.backward()
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            fake = gen(features_b)
            pred_fake_for_g = dis(features_b, fake)
            adv_loss = mse(pred_fake_for_g, torch.ones_like(pred_fake_for_g))
            l1 = F.l1_loss(fake, target_b)
            grad = gradient_loss(fake, target_b)
            g_loss = args.lambda_l1 * l1 + args.lambda_grad * grad + args.lambda_adv * adv_loss
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            opt_g.step()

            sums["g"] += float(g_loss.detach().cpu()) * b
            sums["d"] += float(d_loss.detach().cpu()) * b
            sums["l1"] += float(l1.detach().cpu()) * b
            sums["adv"] += float(adv_loss.detach().cpu()) * b
            sums["grad"] += float(grad.detach().cpu()) * b

        train_metrics = {k: v / max(count, 1) for k, v in sums.items()}
        val_metrics = run_validation(gen, val_loader, device)
        score = val_metrics["l1"] + 0.25 * val_metrics["grad"]
        row = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "selection_score": score,
        }
        history.append(row)
        print(
            f"[train {heat_flux}] epoch={epoch:03d} "
            f"val_l1={val_metrics['l1']:.5f} val_rmse_C={val_metrics['rmse_c']:.3f} "
            f"val_grad={val_metrics['grad']:.5f} train_d={train_metrics['d']:.4f}",
            flush=True,
        )
        payload = {
            "model": "black_vapor_tr_to_temperature_cgan",
            "heat_flux": int(heat_flux),
            "epoch": epoch,
            "config": config,
            "gen_state": gen.state_dict(),
            "dis_state": dis.state_dict(),
            "temperature_min_C": TEMP_MIN_C,
            "temperature_max_C": TEMP_MAX_C,
            "best_score": min(best_score, float(score)),
        }
        torch.save(payload, run_dir / "last.pt")
        if score < best_score:
            best_score = float(score)
            torch.save(payload, best_path)
            save_training_preview(gen, features, targets, splits["val"], run_dir / "preview_val.png", device)
        with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    atomic_write_text(
        run_dir / "README.md",
        "\n".join(
            [
                f"# Clean Black-Vapor TR-to-Temperature cGAN, Jeon {heat_flux}",
                "",
                "Input semantics: black pixels are vapor/bubble and white pixels are liquid.",
                "Target: direct Celsius IR CSV, cropped and resized to the K12 TR geometry.",
                "The checkpoint is a conditional GAN generator trained with adversarial, L1, and gradient losses.",
                "",
                f"Best checkpoint: `{best_path}`",
            ]
        )
        + "\n",
    )
    return best_path


def load_generator(checkpoint_path: Path, device: torch.device) -> Generator:
    payload = torch.load(checkpoint_path, map_location=device)
    base_ch = int(payload.get("config", {}).get("base_channels", 16))
    gen = Generator(base=base_ch).to(device)
    gen.load_state_dict(payload["gen_state"])
    gen.eval()
    return gen


def predict_temperature_from_tr(model: Generator, path: Path, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    vapor = load_vapor_mask_from_black_png(path)
    features = phase_features(vapor)[None]
    with torch.no_grad():
        pred = model(torch.from_numpy(features).to(device=device, dtype=torch.float32)).cpu().numpy()[0, 0]
    return denormalize_temperature(pred), vapor


def frame_global_index(block_name: str, local_idx: int) -> int:
    match = re.search(r"start(\d+)", block_name)
    if not match:
        raise ValueError(f"Could not parse block start from {block_name}")
    return int(match.group(1)) + int(local_idx)


def condition_path(block_name: str, mode: str, kind: str, local_idx: int) -> Path:
    if kind == "GT":
        subdir = "GT"
    else:
        subdir = f"{kind}__{mode}"
    return INTERP_CASE_ROOT / block_name / subdir / f"{local_idx:03d}.png"


def simple_ssim(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    c1 = (0.01 * TEMP_RANGE_C) ** 2
    c2 = (0.03 * TEMP_RANGE_C) ** 2
    mux = ndi.uniform_filter(x, size=7)
    muy = ndi.uniform_filter(y, size=7)
    mux2 = mux * mux
    muy2 = muy * muy
    muxy = mux * muy
    sigx2 = ndi.uniform_filter(x * x, size=7) - mux2
    sigy2 = ndi.uniform_filter(y * y, size=7) - muy2
    sigxy = ndi.uniform_filter(x * y, size=7) - muxy
    score = ((2 * muxy + c1) * (2 * sigxy + c2)) / ((mux2 + muy2 + c1) * (sigx2 + sigy2 + c2))
    return float(np.nanmean(score))


def metrics_between(
    a: np.ndarray,
    b: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    if mask is None:
        diff = (a - b).astype(np.float64).ravel()
        av = a.astype(np.float64).ravel()
        bv = b.astype(np.float64).ravel()
    else:
        keep = mask.astype(bool)
        if not keep.any():
            return {"mae_C": float("nan"), "rmse_C": float("nan"), "bias_C": float("nan"), "p95_abs_C": float("nan"), "pearson": float("nan")}
        diff = (a[keep] - b[keep]).astype(np.float64)
        av = a[keep].astype(np.float64)
        bv = b[keep].astype(np.float64)
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    bias = float(np.mean(diff))
    p95 = float(np.percentile(np.abs(diff), 95))
    if av.size > 2 and np.std(av) > 1e-8 and np.std(bv) > 1e-8:
        pearson = float(np.corrcoef(av, bv)[0, 1])
    else:
        pearson = float("nan")
    return {"mae_C": mae, "rmse_C": rmse, "bias_C": bias, "p95_abs_C": p95, "pearson": pearson}


def gradient_mae(a: np.ndarray, b: np.ndarray) -> float:
    adx = a[:, 1:] - a[:, :-1]
    bdx = b[:, 1:] - b[:, :-1]
    ady = a[1:, :] - a[:-1, :]
    bdy = b[1:, :] - b[:-1, :]
    return float(0.5 * (np.mean(np.abs(adx - bdx)) + np.mean(np.abs(ady - bdy))))


def save_temp_png(temp: np.ndarray, path: Path, cmap: str = "jet", vmin: float = 110.0, vmax: float = 130.0) -> None:
    arr = np.clip((temp - vmin) / (vmax - vmin), 0.0, 1.0)
    cm = plt.get_cmap(cmap)
    rgba = (cm(arr)[:, :, :3] * 255.0).astype(np.uint8)
    atomic_save_image(Image.fromarray(rgba), path)


def compare_direct_vs_interpolated(args: argparse.Namespace) -> None:
    checkpoint = OUT_ROOT / "models/jeon_tr_mid_high_black_vapor_cgan/best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing target temperature cGAN checkpoint: {checkpoint}")
    out = OUT_ROOT / "comparison_direct_vs_endpoints_interpolated_last800"
    maps_root = out / "temperature_maps"
    device = torch.device(args.device)
    model = load_generator(checkpoint, device)

    frame_rows: list[dict[str, object]] = []
    timeseries_rows: list[dict[str, object]] = []
    accum_diff: dict[str, list[np.ndarray]] = {mode: [] for mode in CONDITION_MODES}
    snapshot_records: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]] = []
    snapshot_indices = {1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1799}

    for mode in CONDITION_MODES:
        print(f"[compare] mode={mode}", flush=True)
        for block_name in LAST800_BLOCKS:
            for local_idx in range(100):
                frame = frame_global_index(block_name, local_idx)
                gt_path = condition_path(block_name, mode, "GT", local_idx)
                direct_path = condition_path(block_name, mode, "direct", local_idx)
                interp_path = condition_path(block_name, mode, "interpolated", local_idx)
                gt_temp, gt_vapor = predict_temperature_from_tr(model, gt_path, device)
                direct_temp, direct_vapor = predict_temperature_from_tr(model, direct_path, device)
                interp_temp, interp_vapor = predict_temperature_from_tr(model, interp_path, device)

                if args.save_maps:
                    for label, temp in [("GT", gt_temp), ("direct", direct_temp), ("interpolated", interp_temp)]:
                        save_temp_png(temp, maps_root / mode / label / f"frame_{frame:04d}.png")

                union_vapor = (direct_vapor > 0.5) | (interp_vapor > 0.5)
                common_liquid = ~union_vapor
                interface = ndi.binary_dilation(union_vapor, iterations=2) & ~union_vapor
                far_liquid = ~ndi.binary_dilation(union_vapor, iterations=2)
                domains = {
                    "full": None,
                    "common_liquid": common_liquid,
                    "union_vapor": union_vapor,
                    "interface_2px": interface,
                    "far_liquid": far_liquid,
                    "gt_liquid": ~(gt_vapor > 0.5),
                    "gt_vapor": gt_vapor > 0.5,
                }
                for domain, mask in domains.items():
                    m = metrics_between(interp_temp, direct_temp, mask=mask)
                    frame_rows.append(
                        {
                            "comparison": "interpolated_minus_direct",
                            "mode": mode,
                            "block": block_name,
                            "frame": frame,
                            "domain": domain,
                            **m,
                        }
                    )
                    m_gt = metrics_between(interp_temp, gt_temp, mask=mask)
                    frame_rows.append(
                        {
                            "comparison": "interpolated_minus_GT",
                            "mode": mode,
                            "block": block_name,
                            "frame": frame,
                            "domain": domain,
                            **m_gt,
                        }
                    )
                    m_dir_gt = metrics_between(direct_temp, gt_temp, mask=mask)
                    frame_rows.append(
                        {
                            "comparison": "direct_minus_GT",
                            "mode": mode,
                            "block": block_name,
                            "frame": frame,
                            "domain": domain,
                            **m_dir_gt,
                        }
                    )

                frame_rows.append(
                    {
                        "comparison": "interpolated_minus_direct",
                        "mode": mode,
                        "block": block_name,
                        "frame": frame,
                        "domain": "gradient",
                        "mae_C": gradient_mae(interp_temp, direct_temp),
                        "rmse_C": float("nan"),
                        "bias_C": float("nan"),
                        "p95_abs_C": float("nan"),
                        "pearson": float("nan"),
                    }
                )
                frame_rows.append(
                    {
                        "comparison": "interpolated_minus_direct",
                        "mode": mode,
                        "block": block_name,
                        "frame": frame,
                        "domain": "ssim_full",
                        "mae_C": 1.0 - simple_ssim(interp_temp, direct_temp),
                        "rmse_C": float("nan"),
                        "bias_C": float("nan"),
                        "p95_abs_C": float("nan"),
                        "pearson": float("nan"),
                    }
                )

                timeseries_rows.append(
                    {
                        "mode": mode,
                        "block": block_name,
                        "frame": frame,
                        "GT_mean_C": float(gt_temp.mean()),
                        "direct_mean_C": float(direct_temp.mean()),
                        "interpolated_mean_C": float(interp_temp.mean()),
                        "interp_minus_direct_mean_C": float(interp_temp.mean() - direct_temp.mean()),
                        "GT_alpha": float(gt_vapor.mean()),
                        "direct_alpha": float(direct_vapor.mean()),
                        "interpolated_alpha": float(interp_vapor.mean()),
                    }
                )
                accum_diff[mode].append(np.abs(interp_temp - direct_temp).astype(np.float32))
                if frame in snapshot_indices:
                    snapshot_records.append((mode, frame, gt_temp, direct_temp, interp_temp))

    frame_csv = out / "temperature_frame_metrics_last800.csv"
    out.mkdir(parents=True, exist_ok=True)
    with frame_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
        writer.writeheader()
        writer.writerows(frame_rows)

    timeseries_csv = out / "temperature_timeseries_last800.csv"
    with timeseries_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(timeseries_rows[0].keys()))
        writer.writeheader()
        writer.writerows(timeseries_rows)

    summary_rows: list[dict[str, object]] = []
    by_key: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in frame_rows:
        key = (str(row["comparison"]), str(row["mode"]), str(row["domain"]))
        by_key.setdefault(key, []).append(row)
    for (comparison, mode, domain), rows in sorted(by_key.items()):
        for metric in ("mae_C", "rmse_C", "bias_C", "p95_abs_C", "pearson"):
            vals = np.asarray([float(r[metric]) for r in rows], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            summary_rows.append(
                {
                    "comparison": comparison,
                    "mode": mode,
                    "domain": domain,
                    "metric": metric,
                    "mean": float(vals.mean()),
                    "median": float(np.median(vals)),
                    "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
                    "p05": float(np.percentile(vals, 5)),
                    "p95": float(np.percentile(vals, 95)),
                    "n": int(vals.size),
                }
            )
    summary_csv = out / "temperature_summary_metrics_last800.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    for mode, diffs in accum_diff.items():
        mean_abs = np.mean(np.stack(diffs, axis=0), axis=0)
        save_temp_png(mean_abs, out / f"mean_abs_error_map_interp_vs_direct_{mode}.png", cmap="inferno", vmin=0.0, vmax=4.0)

    make_summary_figures(out, timeseries_rows, summary_rows)
    make_snapshot_panel(out, snapshot_records)
    make_readme(out, frame_csv, timeseries_csv, summary_csv, checkpoint)
    print(
        json.dumps(
            {
                "out": str(out),
                "frame_metrics": str(frame_csv),
                "timeseries": str(timeseries_csv),
                "summary": str(summary_csv),
            },
            indent=2,
        ),
        flush=True,
    )


def make_summary_figures(out: Path, timeseries_rows: list[dict[str, object]], summary_rows: list[dict[str, object]]) -> None:
    import pandas as pd

    ts = pd.DataFrame(timeseries_rows)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, mode in zip(axes, CONDITION_MODES):
        sub = ts[ts["mode"] == mode]
        ax.plot(sub["frame"], sub["GT_mean_C"], label="GT TR -> target temp cGAN", color="#555555", linestyle="--")
        ax.plot(sub["frame"], sub["direct_mean_C"], label="direct target K12", color="#1f77b4")
        ax.plot(sub["frame"], sub["interpolated_mean_C"], label="target from endpoint average", color="#d62728")
        ax.set_ylabel("mean T (C)")
        ax.set_title(mode)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=3)
    axes[-1].set_xlabel("global frame index")
    fig.tight_layout()
    atomic_savefig(fig, out / "temperature_mean_timeseries_last800.png", dpi=170)
    plt.close(fig)

    summary = pd.DataFrame(summary_rows)
    focus = summary[
        (summary["comparison"] == "interpolated_minus_direct")
        & (summary["metric"] == "mae_C")
        & (summary["domain"].isin(["full", "common_liquid", "union_vapor", "interface_2px", "far_liquid", "gradient", "ssim_full"]))
    ].copy()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    domains = list(focus["domain"].drop_duplicates())
    x = np.arange(len(domains))
    width = 0.24
    for i, mode in enumerate(CONDITION_MODES):
        vals = []
        for domain in domains:
            row = focus[(focus["mode"] == mode) & (focus["domain"] == domain)]
            vals.append(float(row["mean"].iloc[0]) if len(row) else np.nan)
        ax.bar(x + (i - 1) * width, vals, width=width, label=mode)
    ax.set_xticks(x, domains, rotation=25, ha="right")
    ax.set_ylabel("mean metric value")
    ax.set_title("Interpolated target temperature vs direct target temperature, last 800 frames")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    atomic_savefig(fig, out / "temperature_error_summary_last800.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
    for ax, mode in zip(axes, CONDITION_MODES):
        sub = ts[ts["mode"] == mode]
        ax.plot(sub["frame"], sub["interp_minus_direct_mean_C"], color="#6a3d9a")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_ylabel("interp-direct mean T (C)")
        ax.set_title(mode)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("global frame index")
    fig.tight_layout()
    atomic_savefig(fig, out / "temperature_mean_bias_interp_minus_direct_last800.png", dpi=170)
    plt.close(fig)


def make_snapshot_panel(out: Path, records: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    by_mode: dict[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = {mode: [] for mode in CONDITION_MODES}
    for mode, frame, gt, direct, interp in records:
        by_mode[mode].append((frame, gt, direct, interp))
    for mode in CONDITION_MODES:
        rows = sorted(by_mode[mode], key=lambda x: x[0])
        if not rows:
            continue
        fig, axes = plt.subplots(len(rows), 4, figsize=(8.2, 1.65 * len(rows)), squeeze=False)
        for r, (frame, gt, direct, interp) in enumerate(rows):
            panels = [gt, direct, interp, interp - direct]
            titles = [f"GT {frame}", "direct target", "endpoint average to target", "interp-direct"]
            for ax, panel, title in zip(axes[r], panels, titles):
                ax.set_axis_off()
                if title == "interp-direct":
                    ax.imshow(panel, cmap="coolwarm", vmin=-4.0, vmax=4.0)
                else:
                    ax.imshow(panel, cmap="jet", vmin=110.0, vmax=130.0)
                ax.set_title(title, fontsize=8)
        fig.tight_layout()
        atomic_savefig(fig, out / f"snapshot_panel_{mode}_last800.png", dpi=170)
        plt.close(fig)


def make_readme(out: Path, frame_csv: Path, timeseries_csv: Path, summary_csv: Path, checkpoint: Path) -> None:
    import pandas as pd

    summary = pd.read_csv(summary_csv)
    focus = summary[
        (summary["comparison"] == "interpolated_minus_direct")
        & (summary["domain"] == "full")
        & (summary["metric"].isin(["mae_C", "rmse_C", "bias_C", "pearson"]))
    ]
    lines = [
        "# Temperature Comparison: Direct Model vs Endpoint Interpolation",
        "",
        "This analysis maps K12 TR predictions into temperature fields using the clean black-vapor target TR-to-temperature cGAN.",
        "",
        f"- Temperature cGAN checkpoint: `{checkpoint}`",
        "- Compared window: global frames 1000-1799, the last 800 frames.",
        "- Modes: true-history, all-liquid-history, all-vapor-history.",
        "- Direct case: direct target K12 prediction.",
        "- Interpolated case: target model obtained by interpolating endpoint checkpoints.",
        "- Temperature scale: direct Celsius IR CSV targets, normalized over 100-140 C during training.",
        "",
        "## Main Full-Field Metrics",
        "",
        "| mode | metric | mean | median | p05 | p95 | n |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in focus.iterrows():
        lines.append(
            "| {mode} | {metric} | {mean:.4f} | {median:.4f} | {p05:.4f} | {p95:.4f} | {n:d} |".format(
                mode=row["mode"],
                metric=row["metric"],
                mean=float(row["mean"]),
                median=float(row["median"]),
                p05=float(row["p05"]),
                p95=float(row["p95"]),
                n=int(row["n"]),
            )
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- Frame metrics: `{frame_csv}`",
            f"- Mean-temperature timeseries: `{timeseries_csv}`",
            f"- Summary metrics: `{summary_csv}`",
            "- Figures: `temperature_mean_timeseries_last800.png`, `temperature_error_summary_last800.png`, snapshot panels, and mean absolute error maps.",
            "",
            "Caveat: this is a learned TR-to-temperature mapping. It is stronger than alpha-only temperature reduction because it is trained on paired TR/IR data, but it is still not a direct physical IR measurement for predicted frames.",
        ]
    )
    atomic_write_text(out / "README.md", "\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--lambda-l1", type=float, default=80.0)
    parser.add_argument("--lambda-grad", type=float, default=8.0)
    parser.add_argument("--lambda-adv", type=float, default=0.35)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--heat-fluxes", type=int, nargs="+", default=[])
    parser.add_argument("--skip-compare", action="store_true")
    parser.add_argument("--save-maps", action="store_true", default=True)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.skip_train:
        if not args.heat_fluxes:
            parser.error("--heat-fluxes is required unless --skip-train is set")
        for heat_flux in args.heat_fluxes:
            train_one(heat_flux, args)
    if not args.skip_compare:
        compare_direct_vs_interpolated(args)


if __name__ == "__main__":
    main()
