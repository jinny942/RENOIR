#!/usr/bin/env python3
from __future__ import annotations

from defense_paths import repo_path, data_path

from pathlib import Path
import csv
import os
import re

from PIL import Image, ImageDraw


ROOT = repo_path()
PRODUCT_ROOT = (
    ROOT
    / "bubble_spectral_results/multihf_k12_interpolation_analysis"
    / "interpolation_products"
    / "block01_1000ms_clean_expanded_interpolation"
)
SNAPSHOT_ROOT = PRODUCT_ROOT / "clean_snapshots_0100_1100_every50ms"
OUTDIR = PRODUCT_ROOT / "concatenated_strips"

SUBFOLDERS = [
    "experimental_ground_truth",
    "model_exp_conditioned",
    "model_liq_conditioned",
    "model_vap_conditioned",
]
SUBFOLDER_LABEL = {
    "experimental_ground_truth": "Experimental sequence",
    "model_exp_conditioned": "Model | exp-condition",
    "model_liq_conditioned": "Model | liq-condition",
    "model_vap_conditioned": "Model | vap-condition",
}

FRAME_TIMES = list(range(100, 1101, 50))
LINE_WIDTH = 2
PATTERN = re.compile(r"^frame_(\d{4})\.png$", re.IGNORECASE)


def extract_time(path: Path) -> int | None:
    match = PATTERN.search(path.name)
    if match is None:
        return None
    return int(match.group(1))


def ordered_frames(folder: Path) -> list[Path]:
    found: dict[int, Path] = {}
    for path in folder.glob("frame_????.png"):
        time_ms = extract_time(path)
        if time_ms in FRAME_TIMES:
            found[int(time_ms)] = path

    missing = [time_ms for time_ms in FRAME_TIMES if time_ms not in found]
    if missing:
        raise RuntimeError(
            f"Missing frames in {folder}\n"
            + ", ".join(f"{time_ms:04d}" for time_ms in missing)
        )
    return [found[time_ms] for time_ms in FRAME_TIMES]


def concatenate(frame_paths: list[Path], output_file: Path) -> Image.Image:
    images = [Image.open(path).convert("RGB") for path in frame_paths]
    width, height = images[0].size
    if any(image.size != (width, height) for image in images):
        raise RuntimeError(f"Images have different sizes in {output_file}")

    canvas = Image.new("RGB", (len(images) * width, height), "white")
    for index, image in enumerate(images):
        canvas.paste(image, (index * width, 0))

    draw = ImageDraw.Draw(canvas)
    for index in range(1, len(images)):
        x = index * width
        draw.line([(x, 0), (x, height - 1)], fill="black", width=LINE_WIDTH)
    draw.rectangle([0, 0, canvas.width - 1, canvas.height - 1], outline="black", width=LINE_WIDTH)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_file.with_name(f".{output_file.stem}.tmp{output_file.suffix}")
    canvas.save(tmp)
    os.replace(tmp, output_file)
    return canvas


def stack_rows(row_images: list[Image.Image], output_file: Path) -> Image.Image:
    width, height = row_images[0].size
    if any(image.size != (width, height) for image in row_images):
        raise RuntimeError(f"Row strip sizes differ in {output_file}")

    canvas = Image.new("RGB", (width, len(row_images) * height), "white")
    for index, image in enumerate(row_images):
        canvas.paste(image, (0, index * height))

    draw = ImageDraw.Draw(canvas)
    for index in range(1, len(row_images)):
        y = index * height
        draw.line([(0, y), (width - 1, y)], fill="black", width=LINE_WIDTH)
    draw.rectangle([0, 0, canvas.width - 1, canvas.height - 1], outline="black", width=LINE_WIDTH)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_file.with_name(f".{output_file.stem}.tmp{output_file.suffix}")
    canvas.save(tmp)
    os.replace(tmp, output_file)
    return canvas


from analysis.interpolation.common.io import atomic_rows_csv as write_manifest


def main() -> None:
    if not SNAPSHOT_ROOT.exists():
        raise RuntimeError(f"Missing snapshot root: {SNAPSHOT_ROOT}")

    case_dirs = sorted(path for path in SNAPSHOT_ROOT.iterdir() if path.is_dir())
    individual_rows: list[dict[str, object]] = []
    combined_rows: list[dict[str, object]] = []

    for case_dir in case_dirs:
        case = case_dir.name
        row_images: list[Image.Image] = []
        row_paths: list[str] = []

        for subfolder in SUBFOLDERS:
            folder = case_dir / subfolder
            if not folder.exists():
                raise RuntimeError(f"Missing folder: {folder}")

            frames = ordered_frames(folder)
            output_file = OUTDIR / "individual" / case / f"{case}_{subfolder}_0100_1100_every50ms.png"
            strip = concatenate(frames, output_file)
            row_images.append(strip)
            row_paths.append(str(output_file))
            individual_rows.append(
                {
                    "case": case,
                    "condition_dir": subfolder,
                    "legend": SUBFOLDER_LABEL[subfolder],
                    "first_time_ms": FRAME_TIMES[0],
                    "last_time_ms": FRAME_TIMES[-1],
                    "step_ms": 50,
                    "n_frames": len(FRAME_TIMES),
                    "source_folder": str(folder),
                    "output_path": str(output_file),
                    "width": strip.width,
                    "height": strip.height,
                }
            )
            print(f"Saved {output_file.relative_to(PRODUCT_ROOT)}", flush=True)

        combined_file = OUTDIR / "by_case" / f"{case}_GT_exp_liq_vap_0100_1100_every50ms.png"
        combined = stack_rows(row_images, combined_file)
        combined_rows.append(
            {
                "case": case,
                "row_order": ";".join(SUBFOLDERS),
                "row_legends": ";".join(SUBFOLDER_LABEL[subfolder] for subfolder in SUBFOLDERS),
                "first_time_ms": FRAME_TIMES[0],
                "last_time_ms": FRAME_TIMES[-1],
                "step_ms": 50,
                "n_frames_per_row": len(FRAME_TIMES),
                "output_path": str(combined_file),
                "width": combined.width,
                "height": combined.height,
                "row_strip_paths": ";".join(row_paths),
            }
        )
        print(f"Saved {combined_file.relative_to(PRODUCT_ROOT)}", flush=True)

    write_manifest(OUTDIR / "individual_strip_manifest.csv", individual_rows)
    write_manifest(OUTDIR / "combined_case_strip_manifest.csv", combined_rows)
    print(f"\nDone. {len(individual_rows)} individual strips and {len(combined_rows)} combined case strips written to:")
    print(OUTDIR)


if __name__ == "__main__":
    main()
