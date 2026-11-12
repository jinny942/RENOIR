#!/usr/bin/env python3
"""Train a direct low-case IR-to-signed-net-HF cGAN on aligned image geometry."""

from __future__ import annotations

from defense_paths import repo_path, data_path

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from renoir_pipeline import hf_common as hf_base


SCRIPT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = repo_path("outputs/heat_flux/low")
IR_ROOT = Path(str(data_path('kdh', 'low/IR')))
Q_ROOT = hf_base.KAERI_ROOT / "low/4_q_flux"
TRAIN_BLOCKS = [0, 1, 2, 5, 6, 7, 10, 11, 12, 15, 16, 17]
VAL_BLOCKS = [3, 8, 13]
TEST_BLOCKS = [4, 9, 14]
SPLIT_BLOCKS = {"train": TRAIN_BLOCKS, "validation": VAL_BLOCKS, "test": TEST_BLOCKS}


class LinearGenerator(hf_base.Generator):
    """Existing generator architecture with its final sigmoid removed."""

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
        return self.out(d1)


def load_generator(checkpoint: Path | str, device: torch.device | str):
    """Return model and normalization; netHF = output*q_scale + q_offset."""
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if not str(payload.get("model", "")).endswith("_ir_to_signed_net_hf_cgan"):
        raise ValueError("Expected an aligned low-case signed-net-HF checkpoint")
    model = LinearGenerator(in_ch=1, base=int(payload["config"]["base_channels"])).to(device)
    model.load_state_dict(payload["gen_state"])
    model.eval()
    return model, dict(payload["normalization"])


def read_aligned_net_heat_flux(path: Path, reference_flux: float) -> np.ndarray:
    raw = pd.read_csv(path, header=None).to_numpy(dtype=np.float32)
    if raw.shape not in [(216, 46), (216, 47)]:
        raise ValueError(f"Unexpected raw q-flux shape {raw.shape}: {path}")
    cropped = raw[12:204, 10:36]
    if not np.isfinite(cropped).all():
        raise ValueError(f"Nonfinite target pixels: {path}")
    signed_net = reference_flux - cropped / 1000.0
    return np.asarray(Image.fromarray(signed_net).resize((35, 258), Image.Resampling.BICUBIC), dtype=np.float32)


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_dataset(out_root: Path, global_frames: list[int] | None, reference_flux: float):
    frames = list(range(1800)) if global_frames is None else list(global_frames)
    if not frames or len(set(frames)) != len(frames) or any(g < 0 or g >= 1800 for g in frames):
        raise ValueError("Global frames must be distinct integers in0..1799")
    frames.sort()
    qfiles = hf_base.indexed_csvs(Q_ROOT, "q_flux")
    temperature = np.empty((len(frames), 1, 258, 35), dtype=np.float32)
    net_flux = np.empty_like(temperature)
    rows = []
    # Array indices are local; membership is always determined by GLOBAL frame.
    splits = {key: np.array([i for i, g in enumerate(frames) if g // 100 in blocks], dtype=np.int64)
              for key, blocks in SPLIT_BLOCKS.items()}
    if any(len(indices) == 0 for indices in splits.values()):
        raise ValueError("Every selection needs real train, validation and test blocks; e.g0,1,300,400")
    for i, g in enumerate(frames):
        ir_path = IR_ROOT / f"{g + 1:06d}.png"
        if not ir_path.is_file() or g + 2 not in qfiles:
            raise FileNotFoundError(f"Missing aligned pair for global frame{g}: IR{g+1:06d}.png/rawq index{g+2}")
        q_path = qfiles[g + 2]
        with Image.open(ir_path) as image:
            if image.size != (35, 258):
                raise ValueError(f"Saved aligned IR has unexpected size {image.size}: {ir_path}")
            gray = np.asarray(image.convert("L"), dtype=np.float32)
        temperature[i, 0] = 105.0 + 30.0 * gray / 255.0
        net_flux[i, 0] = read_aligned_net_heat_flux(q_path, reference_flux)
        split = next(key for key, blocks in SPLIT_BLOCKS.items() if g // 100 in blocks)
        rows.append({
            "global_frame": g, "block": g // 100, "split": split,
            "ir_file_number": g + 1, "raw_q_file_number": g + 2,
            "ir_path": str(ir_path), "raw_q_path": str(q_path),
        })
        if (i + 1) % 300 == 0 or i == len(frames)-1:
            print(f"[dataset] loaded {i + 1}/{len(frames)} aligned IR/net-HF pairs", flush=True)
    training_flux = net_flux[splits["train"]]
    offset = float(training_flux.mean(dtype=np.float64))
    scale = float(training_flux.std(dtype=np.float64, ddof=0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training target scale must be finite and positive")
    train_min, train_max = float(training_flux.min()), float(training_flux.max())
    statistics = {}
    for split, indices in splits.items():
        values = net_flux[indices]
        statistics[split] = {
            "frames": len(indices), "pixels": int(values.size),
            "min_kW_m2": float(values.min()), "max_kW_m2": float(values.max()),
            "mean_kW_m2": float(values.mean(dtype=np.float64)),
            "std_kW_m2": float(values.std(dtype=np.float64)),
            "negative_pixels": int((values < 0).sum()),
            "outside_train_extrema_pixels": int(((values < train_min) | (values > train_max)).sum()),
            "clipped_pixels": 0,
        }
    normalization = {
        "q_offset": offset, "q_scale": scale,
        "q_units": "kW/m^2",
        "method": "training-pixel population mean/std (ddof=0), no clipping",
        "forward_target": "(signed_net_q_kW_m2 - q_offset) / q_scale",
        "inverse_target": "generator_output * q_scale + q_offset",
        "input": "(T_C - 100) / 40; saved IR T_C = 105 + 30*gray/255",
        "output_activation": "identity / unbounded linear",
        "training_target_min": train_min, "training_target_max": train_max,
    }
    pd.DataFrame(rows).to_csv(out_root / "dataset_manifest.csv", index=False)
    metadata = {
        "ir_root": str(IR_ROOT), "raw_q_root": str(Q_ROOT),
        "global_frames": [frames[0], frames[-1]],
        "selected_global_frames": frames,
        "dataset_mode": "full1800" if frames == list(range(1800)) else "sparse_sample_not_published_model",
        "split_global_frames": {key: [frames[i] for i in indices] for key, indices in splits.items()},
        "time_alignment": "global g -> saved IR filename g+1 -> raw q_flux file index g+2",
        "geometry": {"raw_shape_hw": [216, 46], "crop_rows_python": [12, 204],
                     "crop_columns_python": [10, 36], "output_size_wh": [35, 258], "resize": "PIL BICUBIC"},
        "temperature": "Original saved low-case IR already contains this crop/resize; grayscale decoded 105..135 C",
        "target_formula": "signed_net_q_kW_m2 = reference_flux - raw_q_flux_W_m2[12:204,10:36] / 1000",
        "reference_flux": reference_flux,
        "target_clipping": "None: signed raw corrections, signed net targets, and interpolation overshoot preserved",
        "splits": SPLIT_BLOCKS, "normalization": normalization, "statistics": statistics,
        "implementation": str(Path(__file__).resolve()),
    }
    write_json(out_root / "dataset_metadata.json", metadata)
    print(json.dumps({"normalization": normalization, "statistics": statistics}), flush=True)
    inputs = (temperature - 100.0) / 40.0
    targets = (net_flux - offset) / scale
    training_mean_field = training_flux.mean(axis=0, dtype=np.float64).astype(np.float32)
    return inputs, targets, splits, normalization, metadata, training_mean_field


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device, scale: float) -> dict:
    model.eval()
    total_abs = total_square = total_bias = total_grad = total_frame_mean_abs = 0.0
    pixels = frames = 0
    for inputs, target in loader:
        inputs, target = inputs.to(device, non_blocking=True), target.to(device, non_blocking=True)
        prediction = model(inputs)
        delta = prediction - target
        total_abs += float(delta.abs().sum().item())
        total_square += float(delta.square().sum().item())
        total_bias += float(delta.sum().item())
        batch_frames = len(inputs)
        total_grad += float(hf_base.gradient_loss(prediction, target).item()) * batch_frames
        total_frame_mean_abs += float(delta.mean(dim=(1, 2, 3)).abs().sum().item())
        pixels += delta.numel()
        frames += batch_frames
    return {
        "frames": frames, "pixels": pixels,
        "l1_normalized": total_abs / pixels,
        "mae_kW_m2": total_abs / pixels * scale,
        "rmse_kW_m2": (total_square / pixels) ** 0.5 * scale,
        "bias_kW_m2": total_bias / pixels * scale,
        "frame_mean_mae_kW_m2": total_frame_mean_abs / frames * scale,
        "gradient_l1_normalized": total_grad / frames,
    }


def baseline_metrics(targets, indices, normalization, mean_field) -> dict:
    target = targets[indices] * normalization["q_scale"] + normalization["q_offset"]
    result = {}
    for name, prediction in [("training_global_mean", normalization["q_offset"]), ("training_mean_field", mean_field)]:
        delta = np.asarray(prediction - target, dtype=np.float64)
        result[name] = {"mae_kW_m2": float(np.abs(delta).mean()), "rmse_kW_m2": float(np.sqrt(np.mean(delta ** 2))),
                        "frame_mean_mae_kW_m2": float(np.abs(delta.mean(axis=(1, 2, 3))).mean())}
    return result


def main() -> None:
    global IR_ROOT, Q_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ir-root", type=Path, default=IR_ROOT)
    parser.add_argument("--q-root", type=Path, default=Q_ROOT)
    parser.add_argument("--reference-flux", type=float, required=True, help="Reference heat flux in kW/m² used to form the signed net target")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--global-frames",
                        help="Comma-separated actual frame indices, e.g0,1,300,400; omit for all1800")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        raise ValueError("epochs, batch_size and threads must be positive")
    IR_ROOT, Q_ROOT = args.ir_root.expanduser().resolve(), args.q_root.expanduser().resolve()
    selected = None if args.global_frames is None else [int(value) for value in args.global_frames.split(",")]
    out_root = args.out_root.resolve()
    model_root = out_root / "models"
    if any((model_root / name).exists() for name in ["best.pt", "last.pt", "config.json"]):
        raise FileExistsError(f"Refusing to overwrite existing training run: {model_root}")
    model_root.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    inputs, targets, splits, normalization, dataset_metadata, mean_field = prepare_dataset(out_root, selected, args.reference_flux)
    loaders = {
        split: DataLoader(
            TensorDataset(torch.from_numpy(inputs[indices]), torch.from_numpy(targets[indices])),
            batch_size=args.batch_size, shuffle=split == "train", num_workers=0, pin_memory=device.type == "cuda",
        ) for split, indices in splits.items()
    }
    generator = LinearGenerator(base=args.base_channels).to(device)
    discriminator = hf_base.PatchDiscriminator(base=args.base_channels).to(device)
    optimizer_g = torch.optim.AdamW(generator.parameters(), lr=args.lr, betas=(0.5, 0.999), weight_decay=1e-5)
    optimizer_d = torch.optim.AdamW(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999), weight_decay=1e-5)
    config = {
        "model": "aligned_low_case_ir_to_signed_net_hf_cgan", "base_channels": args.base_channels,
        "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
        "device": str(device), "lr": args.lr, "optimizer": "AdamW, betas=(0.5,0.999), weight_decay=1e-5",
        "loss": "80*L1 + 8*gradient_L1 + 0.35*LSGAN_adversarial",
        "generator_gradient_norm_clip": 1.0,
        "checkpoint_selection": "validation normalized MAE + 0.25*validation gradient_L1",
        "normalization": normalization, "dataset_metadata": dataset_metadata,
        "source_architecture": str(Path(hf_base.__file__).resolve()),
        "architecture_change": "Final sigmoid replaced with identity; all convolutional layers unchanged",
        "training_precision": "float32 with TF32 convolution/matmul enabled",
    }
    write_json(model_root / "config.json", config)
    baseline = {split: baseline_metrics(targets, splits[split], normalization, mean_field) for split in ["validation", "test"]}
    write_json(model_root / "baseline_metrics.json", baseline)
    history = []
    best_score = float("inf")
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.monotonic()
        generator.train()
        discriminator.train()
        totals = {"g": 0.0, "d": 0.0, "l1": 0.0, "gradient": 0.0, "adversarial": 0.0}
        count = 0
        for input_batch, target_batch in loaders["train"]:
            input_batch = input_batch.to(device, non_blocking=True)
            target_batch = target_batch.to(device, non_blocking=True)
            optimizer_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                detached_fake = generator(input_batch)
            real_logits = discriminator(input_batch, target_batch)
            fake_logits = discriminator(input_batch, detached_fake)
            loss_d = 0.5 * (F.mse_loss(real_logits, torch.ones_like(real_logits)) + F.mse_loss(fake_logits, torch.zeros_like(fake_logits)))
            loss_d.backward()
            optimizer_d.step()
            optimizer_g.zero_grad(set_to_none=True)
            discriminator.requires_grad_(False)
            fake = generator(input_batch)
            logits_g = discriminator(input_batch, fake)
            adversarial = F.mse_loss(logits_g, torch.ones_like(logits_g))
            l1 = F.l1_loss(fake, target_batch)
            gradient = hf_base.gradient_loss(fake, target_batch)
            loss_g = 80.0 * l1 + 8.0 * gradient + 0.35 * adversarial
            loss_g.backward()
            nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            optimizer_g.step()
            discriminator.requires_grad_(True)
            batch_count = len(input_batch)
            count += batch_count
            for key, value in {"g": loss_g, "d": loss_d, "l1": l1, "gradient": gradient, "adversarial": adversarial}.items():
                totals[key] += float(value.detach().item()) * batch_count
        validation = evaluate(generator, loaders["validation"], device, normalization["q_scale"])
        score = validation["l1_normalized"] + 0.25 * validation["gradient_l1_normalized"]
        if not np.isfinite(score):
            raise RuntimeError(f"Nonfinite validation selection score at epoch {epoch}")
        row = {
            "epoch": epoch, "epoch_seconds": time.monotonic() - epoch_started,
            **{f"train_{key}": value / count for key, value in totals.items()},
            **{f"validation_{key}": value for key, value in validation.items()}, "selection_score": score,
        }
        history.append(row)
        payload = {
            "model": "aligned_low_case_ir_to_signed_net_hf_cgan", "epoch": epoch,
            "gen_state": generator.state_dict(), "dis_state": discriminator.state_dict(),
            "config": config, "normalization": normalization, "validation_metrics": validation,
            "best_score": min(best_score, score),
        }
        torch.save(payload, model_root / "last.pt")
        if score < best_score:
            best_score = score
            torch.save(payload, model_root / "best.pt")
        pd.DataFrame(history).to_csv(model_root / "metrics.csv", index=False)
        write_json(model_root / "status.json", {"status": "training", "epoch": epoch, "epochs": args.epochs,
                   "elapsed_seconds": time.monotonic() - started, "validation": validation, "best_score": best_score})
        print(f"[epoch {epoch:02d}/{args.epochs}] {row['epoch_seconds']:.1f}s val_MAE={validation['mae_kW_m2']:.3f} "
              f"val_RMSE={validation['rmse_kW_m2']:.3f} frame_mean_MAE={validation['frame_mean_mae_kW_m2']:.3f} "
              f"score={score:.6f} best={best_score:.6f}", flush=True)
    best, _ = load_generator(model_root / "best.pt", device)
    payload = torch.load(model_root / "best.pt", map_location="cpu", weights_only=False)
    final = {
        "status": "complete", "epochs_completed": args.epochs, "selected_epoch": payload["epoch"],
        "elapsed_seconds": time.monotonic() - started, "checkpoint": str(model_root / "best.pt"),
        "validation": evaluate(best, loaders["validation"], device, normalization["q_scale"]),
        "test": evaluate(best, loaders["test"], device, normalization["q_scale"]),
        "baselines": baseline, "normalization": normalization,
    }
    write_json(model_root / "evaluation.json", final)
    write_json(model_root / "status.json", final)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
