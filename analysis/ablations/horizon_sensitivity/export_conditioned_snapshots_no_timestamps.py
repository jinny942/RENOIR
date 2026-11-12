#!/usr/bin/env python3
from __future__ import annotations

from defense_paths import repo_path

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


ARCHIVE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analysis.ablations.horizon_sensitivity.make_conditioned_separate_gifs as gif_exporter  # noqa: E402


DEFAULT_SNAPSHOT_TIMES = "-H,-1,0,1,20,50,100,200,500,1000"


def parse_snapshot_times(raw: str, history_k: int, rollout_steps: int) -> list[int]:
    times: list[int] = []
    for token in raw.replace(",", " ").split():
        cleaned = token.strip()
        if not cleaned:
            continue
        if cleaned in {"-H", "-h"}:
            value = -int(history_k)
        elif cleaned in {"H", "rollout"}:
            value = int(rollout_steps)
        else:
            value = int(cleaned)
        if -int(history_k) <= value <= int(rollout_steps) and value not in times:
            times.append(value)
    return times


def time_label(time_ms: int) -> str:
    if int(time_ms) < 0:
        return f"tm{abs(int(time_ms)):04d}ms"
    return f"t{int(time_ms):04d}ms"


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


def write_readme(output_root: Path, rows: list[dict[str, Any]]) -> None:
    mode_counts: dict[str, int] = {}
    for row in rows:
        mode_counts[str(row["mode"])] = mode_counts.get(str(row["mode"]), 0) + 1
    lines = [
        "# No-Timestamp Snapshots",
        "",
        "These PNGs are clean frame snapshots from the same h=H conditioning runs used for the timestamped GIFs.",
        "",
        "No timestamp badge or text is drawn inside the images. Time is encoded only in the filename and CSV index.",
        "",
        "Modes:",
        "",
        "- `GT`: ground-truth reference sequence.",
        "- `true_history`: prediction conditioned on real GT history.",
        "- `all_liquid_history`: prediction conditioned on constant `phi=+1` history.",
        "- `all_vapor_history`: prediction conditioned on constant `phi=-1` history.",
        "",
        f"Total PNG snapshots: `{len(rows)}`.",
        "",
        "| mode | PNG snapshots |",
        "|---|---:|",
    ]
    for mode in sorted(mode_counts):
        lines.append(f"| {mode} | {mode_counts[mode]} |")
    lines.extend(
        [
            "",
            "Index CSV: `snapshot_index.csv`.",
            "",
        ]
    )
    (output_root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def export_mode_snapshots(
    *,
    output_root: Path,
    mode: str,
    value: int,
    block: int,
    start: int,
    rollout_steps: int,
    scale: int,
    snapshot_time_spec: str,
    cfg: dict[str, Any],
    phi_stack: np.ndarray,
    static: np.ndarray,
    model: torch.nn.Module | None,
    device: torch.device,
    checkpoint_path: Path | None,
) -> list[dict[str, Any]]:
    history_k = gif_exporter.get_int(cfg, "history_k")
    if mode == "GT":
        history_prefix, target = gif_exporter.gt_series(phi_stack, start, history_k, rollout_steps)
        kind = "ground_truth"
    else:
        if model is None:
            raise RuntimeError(f"Model is required for mode={mode}")
        history_prefix, target = gif_exporter.prediction_series(
            mode,
            cfg,
            phi_stack,
            model,
            device,
            static,
            start,
            rollout_steps,
        )
        kind = "prediction"

    frames_np = np.concatenate([history_prefix, target], axis=0).astype(np.float32)
    times = list(range(-int(history_k), 0)) + list(range(int(rollout_steps) + 1))
    by_time = {int(time_ms): idx for idx, time_ms in enumerate(times)}
    selected_times = parse_snapshot_times(snapshot_time_spec, history_k, rollout_steps)

    rows: list[dict[str, Any]] = []
    subdir_name = "ground_truth" if kind == "ground_truth" else "predictions"
    subdir = output_root / mode / subdir_name / f"h{int(value):02d}_H{int(value):02d}"
    subdir.mkdir(parents=True, exist_ok=True)
    for time_ms in selected_times:
        frame_index = by_time[int(time_ms)]
        phi = frames_np[frame_index]
        image = gif_exporter.phi_to_image(phi, scale)
        out_path = (
            subdir
            / f"h{int(value):02d}_H{int(value):02d}_block{int(block):02d}_{mode}_{time_label(time_ms)}_no_timestamp.png"
        )
        image.save(out_path)
        rows.append(
            {
                "mode": mode,
                "kind": kind,
                "h": int(value),
                "H": int(value),
                "model": f"h{int(value):02d}_H{int(value):02d}",
                "block": int(block),
                "start": int(start),
                "history_frames": int(history_k),
                "rollout_steps": int(rollout_steps),
                "time_ms": int(time_ms),
                "frame_index_in_timestamped_gif": int(frame_index),
                "total_frames_in_timestamped_gif": int(len(frames_np)),
                "scale": int(scale),
                "image_size": f"{image.size[0]}x{image.size[1]}",
                "vapor_fraction": float(np.mean(phi < 0.0)),
                "relative_path": str(out_path.relative_to(ARCHIVE_ROOT)),
                "checkpoint": "" if checkpoint_path is None else str(checkpoint_path.relative_to(ARCHIVE_ROOT)),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Export clean no-timestamp PNG snapshots from h=H conditioning runs.")
    parser.add_argument("--values", default=" ".join(str(value) for value in gif_exporter.DEFAULT_VALUES))
    parser.add_argument("--modes", default=",".join(gif_exporter.DEFAULT_MODES))
    parser.add_argument("--block", type=int, default=gif_exporter.DEFAULT_BLOCK)
    parser.add_argument("--start", type=int, default=gif_exporter.DEFAULT_BLOCK_START)
    parser.add_argument("--rollout-steps", type=int, default=gif_exporter.DEFAULT_ROLLOUT_STEPS)
    parser.add_argument("--scale", type=int, default=gif_exporter.DEFAULT_SCALE)
    parser.add_argument("--snapshot-times", default=DEFAULT_SNAPSHOT_TIMES)
    parser.add_argument("--checkpoint", default="last.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root", type=Path, default=ARCHIVE_ROOT / "visuals/gifs_by_conditioning/snapshots_no_timestamps")
    args = parser.parse_args()

    values = gif_exporter.parse_ints(str(args.values))
    modes = gif_exporter.parse_modes(str(args.modes))
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(args.device))

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for value in values:
        cfg = gif_exporter.load_model_config(value)
        history_k = gif_exporter.get_int(cfg, "history_k")
        if int(history_k) != int(value):
            raise ValueError(f"Model h={value} has config history_k={history_k}; expected them to match.")
        phi_stack, _ = gif_exporter.load_phi_stack(cfg)
        static = gif_exporter.build_static(cfg)
        checkpoint_path = gif_exporter.model_dir(value) / str(args.checkpoint)

        model: torch.nn.Module | None = None
        if any(mode != "GT" for mode in modes):
            if not checkpoint_path.exists():
                raise FileNotFoundError(checkpoint_path)
            model, _ = gif_exporter.build_model(cfg, checkpoint_path, device)

        for mode in modes:
            print(f"[snapshot] model h=H={value} mode={mode}", flush=True)
            rows.extend(
                export_mode_snapshots(
                    output_root=output_root,
                    mode=mode,
                    value=int(value),
                    block=int(args.block),
                    start=int(args.start),
                    rollout_steps=int(args.rollout_steps),
                    scale=int(args.scale),
                    snapshot_time_spec=str(args.snapshot_times),
                    cfg=cfg,
                    phi_stack=phi_stack,
                    static=static,
                    model=model,
                    device=device,
                    checkpoint_path=None if mode == "GT" else checkpoint_path,
                )
            )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    manifest = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "archive_root": str(ARCHIVE_ROOT),
        "output_root": str(output_root),
        "block": int(args.block),
        "start": int(args.start),
        "rollout_steps": int(args.rollout_steps),
        "scale": int(args.scale),
        "snapshot_time_spec": str(args.snapshot_times),
        "values": values,
        "modes": modes,
        "device": str(device),
        "notes": "Clean no-timestamp PNG snapshots; time is represented in filenames and CSV only.",
        "rows": rows,
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_csv(rows, output_root / "snapshot_index.csv")
    write_readme(output_root, rows)
    print(json.dumps({"output_root": str(output_root), "snapshots": len(rows), "index": str(output_root / "snapshot_index.csv")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
