from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


def numeric_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else -1, path.name)


def image_files(root: Path) -> list[Path]:
    return sorted(
        [p for p in root.iterdir() if p.suffix.lower() in {".png", ".gif", ".jpg", ".jpeg", ".tif", ".tiff"}],
        key=numeric_key,
    )


def otsu_threshold_uint8(arr: np.ndarray) -> int:
    hist = np.bincount(arr.reshape(-1), minlength=256).astype(np.float64)
    total = float(arr.size)
    sum_total = float(np.dot(np.arange(256), hist))
    weight_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    best_t = 127
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg <= 0.0:
            continue
        weight_fg = total - weight_bg
        if weight_fg <= 0.0:
            break
        sum_bg += float(t) * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if between > best_var:
            best_var = between
            best_t = t
    return int(best_t)


def threshold_frame(arr: np.ndarray, method: str, fixed_threshold: int, vapor_polarity: str) -> tuple[np.ndarray, int]:
    if method == "otsu":
        threshold = otsu_threshold_uint8(arr)
    elif method == "fixed":
        threshold = int(fixed_threshold)
    else:
        raise ValueError(f"Unknown threshold method {method!r}")
    if vapor_polarity == "bright":
        vapor = arr > threshold
    elif vapor_polarity == "dark":
        vapor = arr < threshold
    else:
        raise ValueError(f"Unknown vapor polarity {vapor_polarity!r}")
    return vapor, int(threshold)


def make_zero_mask(size_wh: tuple[int, int]) -> np.ndarray:
    width, height = size_wh
    return np.zeros((height, width), dtype=np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a generic image sequence as binary white-vapor masks.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold-method", choices=["otsu", "fixed"], default="otsu")
    parser.add_argument("--fixed-threshold", type=int, default=127)
    parser.add_argument("--vapor-polarity", choices=["bright", "dark"], default="bright")
    parser.add_argument("--output-subdir", default="binary_vapor_white")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--write-zero-heater-mask", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = image_files(args.input_dir)
    if args.max_frames > 0:
        files = files[: int(args.max_frames)]
    if not files:
        raise SystemExit(f"No image frames found in {args.input_dir}")

    out_dir = args.output_dir / args.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    thresholds: list[int] = []
    vapor_fracs: list[float] = []
    first_size: tuple[int, int] | None = None
    manifest: list[dict] = []
    for out_idx, src in enumerate(files):
        image = Image.open(src).convert("L")
        if first_size is None:
            first_size = image.size
        arr = np.asarray(image, dtype=np.uint8)
        vapor, threshold = threshold_frame(arr, args.threshold_method, args.fixed_threshold, args.vapor_polarity)
        thresholds.append(threshold)
        vapor_fracs.append(float(vapor.mean()))
        out_path = out_dir / f"{out_idx:05d}.png"
        Image.fromarray((vapor.astype(np.uint8) * 255), mode="L").save(out_path)
        manifest.append(
            {
                "ordinal": out_idx,
                "source_path": str(src),
                "source_name": src.name,
                "output_path": str(out_path),
                "threshold": int(threshold),
                "vapor_fraction": float(vapor.mean()),
            }
        )

    zero_mask_path = None
    if args.write_zero_heater_mask and first_size is not None:
        zero_mask_path = args.output_dir / "zero_heater_mask_native.png"
        Image.fromarray(make_zero_mask(first_size), mode="L").save(zero_mask_path)

    summary = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "phase_dir": str(out_dir),
        "zero_heater_mask_path": str(zero_mask_path) if zero_mask_path is not None else "",
        "num_frames": len(files),
        "image_size_wh": list(first_size) if first_size is not None else None,
        "threshold_method": args.threshold_method,
        "fixed_threshold": int(args.fixed_threshold),
        "vapor_polarity": args.vapor_polarity,
        "phase_png_convention": "white=vapor, black=liquid; trainer maps white to phi=-1",
        "threshold_min": int(min(thresholds)),
        "threshold_max": int(max(thresholds)),
        "threshold_mean": float(np.mean(thresholds)),
        "vapor_fraction_min": float(np.min(vapor_fracs)),
        "vapor_fraction_max": float(np.max(vapor_fracs)),
        "vapor_fraction_mean": float(np.mean(vapor_fracs)),
        "manifest": manifest,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(args.output_dir / "manifest.json")


if __name__ == "__main__":
    main()
