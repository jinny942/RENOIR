#!/usr/bin/env python3
from __future__ import annotations

from defense_paths import repo_path, data_path

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageSequence


ARCHIVE_ROOT = Path(__file__).resolve().parents[1]
DEFENSE_ROOT = repo_path()
TRAINING_DIR = DEFENSE_ROOT / 'src/renoir/boiling/training'
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import train_bubble_phi_case7_exact_tau as trainer  # noqa: E402


DEFAULT_VALUES = [1, 5, 10, 20, 40, 80]
DEFAULT_BLOCK = 1
DEFAULT_BLOCK_START = 100
DEFAULT_ROLLOUT_STEPS = 1000
DEFAULT_FPS = 12.0
DEFAULT_SCALE = 2
DEFAULT_MODES = ["GT", "true_history", "all_liquid_history", "all_vapor_history"]


def parse_ints(raw: str) -> list[int]:
    values: list[int] = []
    for token in raw.replace(",", " ").split():
        value = int(token)
        if value not in values:
            values.append(value)
    return values


def parse_modes(raw: str) -> list[str]:
    aliases = {
        "gt": "GT",
        "ground_truth": "GT",
        "gt_conditioned": "true_history",
        "liquid_conditioned": "all_liquid_history",
        "vapor_conditioned": "all_vapor_history",
    }
    allowed = set(DEFAULT_MODES)
    values: list[str] = []
    for token in raw.replace(",", " ").split():
        raw_value = token.strip()
        value = aliases.get(raw_value, aliases.get(raw_value.lower(), raw_value))
        if not value:
            continue
        if value not in allowed:
            raise ValueError(f"Unsupported mode {value!r}; expected one of {sorted(allowed)}")
        if value not in values:
            values.append(value)
    return values


def relative(path: Path) -> str:
    return str(path.relative_to(ARCHIVE_ROOT))


def get_float(cfg: dict[str, Any], key: str, default: float = 0.0) -> float:
    return float(cfg.get(key, default))


def get_int(cfg: dict[str, Any], key: str, default: int = 0) -> int:
    return int(cfg.get(key, default))


def get_bool(cfg: dict[str, Any], key: str, default: bool = False) -> bool:
    return bool(cfg.get(key, default))


def model_dir(value: int) -> Path:
    return ARCHIVE_ROOT / "models" / f"h{int(value):02d}_H{int(value):02d}"


def load_model_config(value: int) -> dict[str, Any]:
    config_path = model_dir(value) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_badge_font() -> ImageFont.ImageFont:
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), 7)
    return ImageFont.load_default()


def format_time_ms(value: int) -> str:
    if value < 0:
        return f"t = -{abs(value):04d} ms"
    return f"t = {value:04d} ms"


def phi_to_image(phi: np.ndarray, scale: int) -> Image.Image:
    image = np.where(np.asarray(phi) < 0.0, 0, 255).astype(np.uint8)
    pil = Image.fromarray(image, mode="L")
    if int(scale) != 1:
        pil = pil.resize((pil.width * int(scale), pil.height * int(scale)), Image.Resampling.NEAREST)
    return pil


def timestamp_frame(phi: np.ndarray, time_ms: int, font: ImageFont.ImageFont, scale: int) -> Image.Image:
    frame = phi_to_image(phi, scale)
    draw = ImageDraw.Draw(frame)
    text = format_time_ms(time_ms)
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        text_left = bbox[0]
        text_top = bbox[1]
    except Exception:
        text_w = int(round(draw.textlength(text, font=font)))
        text_h = 8
        text_left = 0
        text_top = 0
    pad_x = 2
    pad_y = 2
    box_w = min(frame.width, int(round(text_w)) + 2 * pad_x)
    box_h = int(round(text_h)) + 2 * pad_y
    box_x = max(0, (frame.width - box_w) // 2)
    box_y = 0
    text_x = box_x + max(0, (box_w - int(round(text_w))) // 2) - int(round(text_left))
    text_y = box_y + max(0, (box_h - int(round(text_h))) // 2) - int(round(text_top))
    draw.rectangle((box_x, box_y, box_x + box_w - 1, box_y + box_h - 1), fill=211)
    draw.text((text_x, text_y), text, fill=0, font=font)
    return frame


def save_gif(frames: list[Image.Image], path: Path, fps: float) -> None:
    if not frames:
        raise ValueError(f"No frames to save: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(round(1000.0 / float(fps))))
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )


def vapor_fraction_summary(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "vapor_fraction_mean": "",
            "vapor_fraction_std": "",
            "vapor_fraction_min": "",
            "vapor_fraction_max": "",
            "vapor_fraction_first": "",
            "vapor_fraction_last": "",
        }
    return {
        "vapor_fraction_mean": float(arr.mean()),
        "vapor_fraction_std": float(arr.std(ddof=0)),
        "vapor_fraction_min": float(arr.min()),
        "vapor_fraction_max": float(arr.max()),
        "vapor_fraction_first": float(arr[0]),
        "vapor_fraction_last": float(arr[-1]),
    }


def raw_phi_summary(series: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(series, dtype=np.float32)
    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    finite = arr[np.isfinite(arr)]
    return {
        "raw_phi_min": "" if finite.size == 0 else float(finite.min()),
        "raw_phi_max": "" if finite.size == 0 else float(finite.max()),
        "nan_pixel_count": nan_count,
        "inf_pixel_count": inf_count,
        "divergence_flag": "nan_or_inf" if nan_count or inf_count else "",
    }


def build_model(cfg: dict[str, Any], checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    history_k = get_int(cfg, "history_k")
    input_channels = (
        2 * history_k
        + 6
        + (4 if get_bool(cfg, "bottom_view_site_prior_features", False) else 0)
        + (2 if get_bool(cfg, "bottom_view_age_features", False) else 0)
        + (4 if get_bool(cfg, "bottom_view_source_memory_features", False) else 0)
        + (1 if get_bool(cfg, "bottom_view_prior_tau_feature", False) else 0)
        + (
            2 * max(1, get_int(cfg, "cycle_phase_harmonics", 1))
            if get_int(cfg, "cycle_phase_period", 0) > 0
            else 0
        )
    )
    model_out_channels = (2 if get_bool(cfg, "bottom_view_signed_tau_components", False) else 1) * (
        1 + max(0, get_int(cfg, "refine_steps", 0))
    )
    model = trainer.Case7TauUNet(
        in_channels=input_channels,
        base_channels=get_int(cfg, "base_channels", 16),
        out_channels=model_out_channels,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint is not a dict: {checkpoint_path}")
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, checkpoint


def build_static(cfg: dict[str, Any]) -> np.ndarray:
    out_hw = (get_int(cfg, "image_height"), get_int(cfg, "image_width"))
    heater = trainer.load_binary_mask(Path(str(cfg["heater_mask_path"])), out_hw)
    x_coord, y_coord = trainer.build_coords(out_hw)
    static = trainer.build_static_features(heater, x_coord, y_coord)
    if get_bool(cfg, "bottom_view_site_prior_features", False):
        frame_paths = trainer.numeric_pngs(Path(str(cfg["bubble_dir"])))
        frame_ranges = tuple((int(start), int(end)) for start, end in cfg.get("frame_ranges", ()))
        selected_ranges = frame_ranges or ((get_int(cfg, "frame_start", 0), get_int(cfg, "frame_last", 100)),)
        required: set[int] = set()
        for start, end in selected_ranges:
            for ordinal in range(max(0, start), min(end, len(frame_paths) - 1) + 1):
                required.add(int(ordinal))
        phi_stack = np.stack(
            [
                trainer.phi_from_bubble(trainer.load_binary_mask(frame_paths[int(ordinal)], out_hw))
                for ordinal in sorted(required)
            ],
            axis=0,
        ).astype(np.float32)
        site_prior_features = trainer.build_bottom_view_site_prior_features(
            phi_stack,
            get_float(cfg, "prob_sharpness", 10.0),
        )
        static = np.concatenate([static, site_prior_features], axis=0).astype(np.float32)
    return static.astype(np.float32)


def load_phi_stack(cfg: dict[str, Any]) -> tuple[np.ndarray, list[Path]]:
    out_hw = (get_int(cfg, "image_height"), get_int(cfg, "image_width"))
    frame_paths = trainer.numeric_pngs(Path(str(cfg["bubble_dir"])))
    if not frame_paths:
        raise FileNotFoundError(f"No numeric PNG frames found in {cfg['bubble_dir']}")
    phi_stack = np.stack(
        [trainer.phi_from_bubble(trainer.load_binary_mask(path, out_hw)) for path in frame_paths],
        axis=0,
    ).astype(np.float32)
    return phi_stack, frame_paths


def zero_prior(cfg: dict[str, Any], features: torch.Tensor) -> torch.Tensor | None:
    del features
    if get_float(cfg, "bottom_view_prior_weight", 0.0) == 0.0 and not get_bool(cfg, "bottom_view_prior_tau_feature", False):
        return None
    raise NotImplementedError("This exporter only covers runs with bottom-view prior disabled.")


def predict_next(
    cfg: dict[str, Any],
    model: torch.nn.Module,
    device: torch.device,
    history: list[np.ndarray],
    static: np.ndarray,
    source_ordinal: int,
) -> np.ndarray:
    history_k = get_int(cfg, "history_k")
    features = torch.from_numpy(trainer.make_features_for_history(history, static, history_k=history_k)[None]).to(device)
    cycle_offset = get_int(cfg, "cycle_phase_ordinal_offset", 0) if cfg.get("cycle_phase_ordinal_offset") is not None else 0
    ordinals = torch.tensor([cycle_offset + int(source_ordinal)], dtype=torch.long, device=device)
    features = trainer.append_cycle_phase_features(
        features,
        ordinals,
        get_int(cfg, "cycle_phase_period", 0),
        get_int(cfg, "cycle_phase_harmonics", 1),
    )
    features = trainer.append_bottom_view_age_features(
        features,
        history_k,
        get_bool(cfg, "bottom_view_age_features", False),
    )
    features = trainer.append_bottom_view_source_memory_features(
        features,
        history_k,
        get_bool(cfg, "bottom_view_source_memory_features", False),
        get_float(cfg, "prob_sharpness", 10.0),
    )
    current_phi = torch.from_numpy(history[-1][None, None].astype(np.float32)).to(device)
    prior_tau = zero_prior(cfg, features)
    features = trainer.append_bottom_view_prior_tau_feature(
        features,
        prior_tau,
        get_bool(cfg, "bottom_view_prior_tau_feature", False),
    )
    pred, _ = trainer.case7_refined_step(
        current_phi,
        model(features),
        get_float(cfg, "alpha"),
        get_float(cfg, "beta"),
        refine_steps=get_int(cfg, "refine_steps", 0),
        refine_gamma=get_float(cfg, "refine_gamma", 0.25),
        anti_erasure_eta=get_float(cfg, "anti_erasure_eta", 0.0),
        anti_erasure_mode=str(cfg.get("anti_erasure_mode", "legacy")),
        prob_sharpness=get_float(cfg, "prob_sharpness", 10.0),
        prior_tau=prior_tau,
        prior_weight=get_float(cfg, "bottom_view_prior_weight", 0.0),
        bottom_view_tau_gate_strength=get_float(cfg, "bottom_view_tau_gate_strength", 0.0),
        bottom_view_tau_gate_eta=get_float(cfg, "bottom_view_tau_gate_eta", 0.8),
        tau_output_scale=get_float(cfg, "tau_output_scale", 1.0),
        tau_output_bias=get_float(cfg, "tau_output_bias", 0.0),
        bottom_view_signed_tau_components=get_bool(cfg, "bottom_view_signed_tau_components", False),
        resolvent_bc=str(cfg.get("resolvent_bc", "periodic")),
        resolvent_iters=get_int(cfg, "resolvent_iters", 32),
    )
    if get_float(cfg, "phase_saturation_tanh_scale", 0.0) > 0.0:
        pred = torch.tanh(get_float(cfg, "phase_saturation_tanh_scale") * pred)
    return pred.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)


def true_history(phi_stack: np.ndarray, start: int, history_k: int) -> list[np.ndarray]:
    if int(start) - int(history_k) < 0:
        raise ValueError(f"Start {start} does not have {history_k} previous frames.")
    return [phi_stack[int(start) - int(history_k) + idx].copy() for idx in range(int(history_k) + 1)]


def constant_history(shape: tuple[int, int], history_k: int, value: float) -> list[np.ndarray]:
    frame = np.full(shape, float(value), dtype=np.float32)
    return [frame.copy() for _ in range(int(history_k) + 1)]


def history_for_mode(mode: str, phi_stack: np.ndarray, start: int, history_k: int) -> list[np.ndarray]:
    if mode == "true_history":
        return true_history(phi_stack, start, history_k)
    if mode == "all_liquid_history":
        return constant_history(tuple(phi_stack.shape[1:]), history_k, 1.0)
    if mode == "all_vapor_history":
        return constant_history(tuple(phi_stack.shape[1:]), history_k, -1.0)
    raise ValueError(mode)


def rollout_from_history(
    cfg: dict[str, Any],
    model: torch.nn.Module,
    device: torch.device,
    history: list[np.ndarray],
    static: np.ndarray,
    start: int,
    rollout_steps: int,
) -> np.ndarray:
    history_k = get_int(cfg, "history_k")
    hist = [np.asarray(frame, dtype=np.float32).copy() for frame in history]
    preds: list[np.ndarray] = []
    with torch.inference_mode():
        for step in range(int(rollout_steps)):
            pred = predict_next(cfg, model, device, hist, static, int(start) + step)
            preds.append(pred)
            hist = hist[-history_k:] + [pred]
    return np.stack(preds, axis=0) if preds else np.empty((0,) + hist[-1].shape, dtype=np.float32)


def gt_series(phi_stack: np.ndarray, start: int, history_k: int, rollout_steps: int) -> tuple[np.ndarray, np.ndarray]:
    history_prefix = phi_stack[int(start) - int(history_k) : int(start)].astype(np.float32)
    stop = int(start) + int(rollout_steps) + 1
    if stop > len(phi_stack):
        raise ValueError(f"GT needs frames through ordinal {stop - 1}, but stack has {len(phi_stack)} frames")
    target = phi_stack[int(start) : stop].astype(np.float32)
    return history_prefix, target


def prediction_series(
    mode: str,
    cfg: dict[str, Any],
    phi_stack: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    static: np.ndarray,
    start: int,
    rollout_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    history_k = get_int(cfg, "history_k")
    history = history_for_mode(mode, phi_stack, start, history_k)
    preds = rollout_from_history(cfg, model, device, history, static, start, rollout_steps)
    history_prefix = np.stack(history[:-1], axis=0).astype(np.float32)
    target = np.concatenate([np.asarray(history[-1], dtype=np.float32)[None], preds], axis=0)
    return history_prefix, target.astype(np.float32)


def output_path(out_root: Path, mode: str, value: int, block: int, history_k: int, rollout_steps: int, fps: float) -> Path:
    if mode == "GT":
        subdir = out_root / "GT" / "ground_truth"
        kind_label = "GT"
    else:
        subdir = out_root / mode / "predictions"
        kind_label = mode
    return (
        subdir
        / f"h{int(value):02d}_H{int(value):02d}_block{int(block):02d}_{kind_label}"
        f"_{float(fps):g}fps_long{int(rollout_steps):04d}_timestamps_ms_with{int(history_k):02d}conditioning.gif"
    )


def write_timestep_gif(
    *,
    out_root: Path,
    mode: str,
    value: int,
    block: int,
    start: int,
    history_k: int,
    rollout_steps: int,
    fps: float,
    scale: int,
    font: ImageFont.ImageFont,
    history_prefix: np.ndarray,
    target: np.ndarray,
    checkpoint_path: Path | None = None,
    checkpoint_epoch: int | None = None,
) -> dict[str, Any]:
    expected_target = int(rollout_steps) + 1
    if len(history_prefix) != int(history_k):
        raise ValueError(f"h={value} {mode}: expected {history_k} history frames, got {len(history_prefix)}")
    if len(target) != expected_target:
        raise ValueError(f"h={value} {mode}: expected {expected_target} target frames, got {len(target)}")

    frames_np = np.concatenate([history_prefix, target], axis=0).astype(np.float32)
    times = list(range(-int(history_k), 0)) + list(range(expected_target))
    frames = [timestamp_frame(phi, time_ms, font, scale) for phi, time_ms in zip(frames_np, times)]
    gif_path = output_path(out_root, mode, value, block, history_k, rollout_steps, fps)
    save_gif(frames, gif_path, fps)

    vapor_fractions = [float(np.mean(frame < 0.0)) for frame in frames_np]
    row: dict[str, Any] = {
        "mode": mode,
        "conditioning": mode,
        "kind": "ground_truth" if mode == "GT" else "prediction",
        "h": int(value),
        "H": int(value),
        "model": f"h{int(value):02d}_H{int(value):02d}",
        "block": int(block),
        "start": int(start),
        "history_frames": int(history_k),
        "rollout_steps": int(rollout_steps),
        "target_frames": expected_target,
        "total_frames": len(frames_np),
        "first_time_ms": -int(history_k),
        "last_time_ms": int(rollout_steps),
        "fps": float(fps),
        "scale": int(scale),
        "relative_path": relative(gif_path),
        "notes": "Timestamped GIF with displayed conditioning history followed by t=0 seed and 1000 autoregressive/GT frames.",
        **vapor_fraction_summary(vapor_fractions),
        **raw_phi_summary(frames_np),
    }
    if checkpoint_path is not None:
        row["checkpoint"] = relative(checkpoint_path)
    if checkpoint_epoch is not None:
        row["checkpoint_epoch"] = int(checkpoint_epoch)
    return row


def verify_gif(path: Path) -> dict[str, Any]:
    im = Image.open(path)
    durations = []
    for frame in ImageSequence.Iterator(im):
        durations.append(int(frame.info.get("duration", 0)))
    total_sec = sum(durations) / 1000.0
    avg_fps = len(durations) / total_sec if total_sec > 0.0 else 0.0
    return {
        "frames": len(durations),
        "size": f"{im.size[0]}x{im.size[1]}",
        "duration_sec": total_sec,
        "avg_fps": avg_fps,
        "unique_durations_ms": ",".join(str(value) for value in sorted(set(durations))),
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_readme(out_root: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# GIFs By Conditioning",
        "",
        "This folder stores separate single-stream GIFs, not GT|prediction panel GIFs.",
        "",
        "`h=1,5,10,20,40,80` are model/history settings, not conditioning modes.",
        "",
        "Generated modes: `GT`, `true_history`, `all_liquid_history`, `all_vapor_history`.",
        "",
        "Each GIF follows the K12 timestamp style: displayed conditioning frames at negative times, then `t = 0000 ms` through `t = 1000 ms`.",
        "For each model, the number of displayed conditioning frames equals that checkpoint's `history_k`.",
        "`true_history` uses real GT input history; `all_liquid_history` and `all_vapor_history` use constant `phi=+1` and `phi=-1` input histories, including the current seed frame.",
        "The CSV index includes vapor-fraction summaries and NaN/Inf divergence flags.",
        "",
        "Layout:",
        "",
        "- `GT/ground_truth/`: timestamped ground-truth references, one per h=H history length.",
        "- `<mode>/predictions/`: timestamped prediction-only GIFs, one per h=H model.",
        "",
        "| mode | kind | h | history frames | total frames | verified frames | path |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("mode", "")),
                    str(row.get("kind", "")),
                    str(row.get("h", "")),
                    str(row.get("history_frames", "")),
                    str(row.get("total_frames", "")),
                    str(row.get("verified_frames", "")),
                    str(row.get("relative_path", "")),
                ]
            )
            + " |"
        )
    lines.append("")
    (out_root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create K12-style timestamped GIFs organized by conditioning mode.")
    parser.add_argument("--values", default=" ".join(str(value) for value in DEFAULT_VALUES))
    parser.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    parser.add_argument("--start", type=int, default=DEFAULT_BLOCK_START)
    parser.add_argument("--rollout-steps", type=int, default=DEFAULT_ROLLOUT_STEPS)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--scale", type=int, default=DEFAULT_SCALE)
    parser.add_argument("--modes", default=",".join(DEFAULT_MODES))
    parser.add_argument("--checkpoint", default="last.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root", type=Path, default=ARCHIVE_ROOT / "visuals/gifs_by_conditioning")
    args = parser.parse_args()

    values = parse_ints(str(args.values))
    modes = parse_modes(str(args.modes))
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(args.device))

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    font = load_badge_font()
    rows: list[dict[str, Any]] = []

    for value in values:
        cfg = load_model_config(value)
        history_k = get_int(cfg, "history_k")
        if int(history_k) != int(value):
            raise ValueError(f"Model h={value} has config history_k={history_k}; expected them to match.")
        phi_stack, _ = load_phi_stack(cfg)
        static = build_static(cfg)
        checkpoint_path = model_dir(value) / str(args.checkpoint)

        model: torch.nn.Module | None = None
        checkpoint: dict[str, Any] | None = None
        if any(mode != "GT" for mode in modes):
            if not checkpoint_path.exists():
                raise FileNotFoundError(checkpoint_path)
            model, checkpoint = build_model(cfg, checkpoint_path, device)

        for mode in modes:
            print(f"[conditioned-gif] model h=H={value} mode={mode}", flush=True)
            if mode == "GT":
                history_prefix, target = gt_series(phi_stack, int(args.start), history_k, int(args.rollout_steps))
                row = write_timestep_gif(
                    out_root=out_root,
                    mode=mode,
                    value=int(value),
                    block=int(args.block),
                    start=int(args.start),
                    history_k=history_k,
                    rollout_steps=int(args.rollout_steps),
                    fps=float(args.fps),
                    scale=int(args.scale),
                    font=font,
                    history_prefix=history_prefix,
                    target=target,
                )
            else:
                if model is None or checkpoint is None:
                    raise RuntimeError("Model was not loaded for prediction mode.")
                history_prefix, target = prediction_series(
                    mode,
                    cfg,
                    phi_stack,
                    model,
                    device,
                    static,
                    int(args.start),
                    int(args.rollout_steps),
                )
                row = write_timestep_gif(
                    out_root=out_root,
                    mode=mode,
                    value=int(value),
                    block=int(args.block),
                    start=int(args.start),
                    history_k=history_k,
                    rollout_steps=int(args.rollout_steps),
                    fps=float(args.fps),
                    scale=int(args.scale),
                    font=font,
                    history_prefix=history_prefix,
                    target=target,
                    checkpoint_path=checkpoint_path,
                    checkpoint_epoch=int(checkpoint.get("epoch", 0) or 0),
                )
            rows.append(row)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for row in rows:
        info = verify_gif(ARCHIVE_ROOT / str(row["relative_path"]))
        row["verified_frames"] = info["frames"]
        row["verified_size"] = info["size"]
        row["verified_duration_sec"] = round(float(info["duration_sec"]), 6)
        row["verified_avg_fps"] = round(float(info["avg_fps"]), 6)
        row["verified_unique_durations_ms"] = info["unique_durations_ms"]

    manifest = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "archive_root": str(ARCHIVE_ROOT),
        "block": int(args.block),
        "start": int(args.start),
        "rollout_steps": int(args.rollout_steps),
        "target_frames": int(args.rollout_steps) + 1,
        "fps": float(args.fps),
        "scale": int(args.scale),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "modes": modes,
        "model_values": values,
        "notes": "K12-style timestamped single-stream GIFs. h values are model/history settings; modes are the conditioning choices.",
        "rows": rows,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_csv(rows, out_root / "conditioned_gif_index.csv")
    write_readme(out_root, rows)
    print(
        json.dumps(
            {
                "output_root": str(out_root),
                "gifs": len(rows),
                "index": str(out_root / "conditioned_gif_index.csv"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
