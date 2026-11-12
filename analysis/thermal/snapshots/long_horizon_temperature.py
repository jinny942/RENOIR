#!/usr/bin/env python3
"""Collect and summarize block-01 long-horizon temperature-field outputs."""

from __future__ import annotations

from defense_paths import repo_path, data_path

import csv
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = repo_path()
SOURCE = ROOT / "bubble_spectral_results/k12_tr_to_ir_translation/block01_temperature_figures_1000postseed"
ALPHA_SOURCE = ROOT / "bubble_spectral_results/block01_conditioning_alpha_psd_figures_1000postseed"
OUT = ROOT / "bubble_spectral_results/block01_long_horizon_temperature_fetch_20260601"

TEMP_MIN_C = 105.0
TEMP_MAX_C = 135.0
TEMP_RANGE_C = TEMP_MAX_C - TEMP_MIN_C

MODEL_MODE_LABELS = {
    ("K12", "GT"): "Model | experiment-conditioned",
    ("K12", "all_liquid"): "Model | liquid-conditioned",
    ("K12", "all_vapor"): "Model | vapor-conditioned",
    ("FNO", "GT"): "Model | experiment-conditioned",
    ("FNO", "all_liquid"): "Model | liquid-conditioned",
    ("FNO", "all_vapor"): "Model | vapor-conditioned",
    ("DeepONet", "GT"): "Model | experiment-conditioned",
    ("DeepONet", "all_liquid"): "Model | liquid-conditioned",
    ("DeepONet", "all_vapor"): "Model | vapor-conditioned",
}


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def copy_tree(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copytree(src, dst)


def copy_file(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def read_gray_temperature(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return TEMP_MIN_C + TEMP_RANGE_C * arr / 255.0


def radial_template(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = shape
    fy = np.fft.fftfreq(h)
    fx = np.fft.fftfreq(w)
    ky, kx = np.meshgrid(fy, fx, indexing="ij")
    kr = np.sqrt(kx * kx + ky * ky)
    dk = 1.0 / max(h, w)
    bin_ids = np.rint(kr / dk).astype(np.int32)
    centers = np.arange(bin_ids.max() + 1, dtype=np.float64) * dk
    counts = np.bincount(bin_ids.ravel(), minlength=len(centers)).astype(np.float64)
    return bin_ids, centers, counts


def radial_power(temp_c: np.ndarray, bin_ids: np.ndarray, centers: np.ndarray) -> np.ndarray:
    anomaly = temp_c - float(temp_c.mean())
    n = anomaly.size
    power = (np.abs(np.fft.fft2(anomaly)) ** 2) / float(n * n)
    return np.bincount(bin_ids.ravel(), weights=power.ravel(), minlength=len(centers))


def load_gt_manifest() -> list[Path]:
    manifest = SOURCE / "csv/block01_original_ir_gt_manifest.csv"
    rows = list(csv.DictReader(manifest.open()))
    rows = [r for r in rows if 1 <= int(r["frame_postseed"]) <= 1000]
    rows.sort(key=lambda r: int(r["frame_postseed"]))
    return [Path(r["original_ir_path"]) for r in rows]


def load_prediction_paths(model: str, mode: str) -> list[Path]:
    folder = SOURCE / "ir_generated_from_prediction_TR" / model / mode
    paths = []
    for idx in range(1, 1001):
        path = folder / f"frame_{idx:06d}.png"
        if not path.exists():
            raise FileNotFoundError(path)
        paths.append(path)
    return paths


def summarize_sequence(
    model: str,
    mode: str,
    legend: str,
    paths: list[Path],
    gt_frames: list[np.ndarray] | None,
    bin_ids: np.ndarray,
    centers: np.ndarray,
) -> tuple[dict[str, float | str | int], np.ndarray]:
    radial_sum = np.zeros(len(centers), dtype=np.float64)
    t_means: list[float] = []
    spatial_vars: list[float] = []
    hot120: list[float] = []
    hot125: list[float] = []
    field_abs_dt: list[float] = []
    field_rms_dt: list[float] = []
    mae_vs_gt: list[float] = []
    rmse_vs_gt: list[float] = []
    bias_vs_gt: list[float] = []

    prev: np.ndarray | None = None
    for i, path in enumerate(paths):
        temp = read_gray_temperature(path)
        t_means.append(float(temp.mean()))
        spatial_vars.append(float(np.var(temp)))
        hot120.append(float((temp >= 120.0).mean()))
        hot125.append(float((temp >= 125.0).mean()))
        radial_sum += radial_power(temp, bin_ids, centers)

        if prev is not None:
            delta = temp - prev
            field_abs_dt.append(float(np.abs(delta).mean()))
            field_rms_dt.append(float(np.sqrt(np.mean(delta * delta))))
        prev = temp

        if gt_frames is not None:
            gt = gt_frames[i]
            if gt.shape != temp.shape:
                gt_img = Image.fromarray(((gt - TEMP_MIN_C) / TEMP_RANGE_C * 255.0).clip(0, 255).astype(np.uint8))
                gt = TEMP_MIN_C + TEMP_RANGE_C * np.asarray(
                    gt_img.resize((temp.shape[1], temp.shape[0]), Image.BILINEAR), dtype=np.float32
                ) / 255.0
            err = temp - gt
            mae_vs_gt.append(float(np.abs(err).mean()))
            rmse_vs_gt.append(float(np.sqrt(np.mean(err * err))))
            bias_vs_gt.append(float(err.mean()))

    t = np.asarray(t_means, dtype=np.float64)
    spatial_var = np.asarray(spatial_vars, dtype=np.float64)
    radial_mean = radial_sum / len(paths)
    total_spatial_energy = float(radial_mean[1:].sum())
    peak_idx = int(np.argmax(radial_mean[1:]) + 1) if len(radial_mean) > 1 else 0
    peak_k = float(centers[peak_idx])
    peak_length = float(1.0 / peak_k) if peak_k > 0 else math.inf

    nonzero_energy = total_spatial_energy if total_spatial_energy > 0 else np.nan
    eta_large = float(radial_mean[(centers > 0) & (centers < 0.04)].sum() / nonzero_energy)
    eta_medium = float(radial_mean[(centers >= 0.04) & (centers < 0.10)].sum() / nonzero_energy)
    eta_small = float(radial_mean[centers >= 0.10].sum() / nonzero_energy)

    summary = {
        "model": model,
        "mode": mode,
        "legend": legend,
        "frames": len(paths),
        "T_bar_field_C": float(t.mean()),
        "T_first_C": float(t[0]),
        "T_last_C": float(t[-1]),
        "net_delta_T_last_minus_first_C": float(t[-1] - t[0]),
        "mean_abs_dT_mean_signal_per_frame_C": float(np.abs(np.diff(t)).mean()),
        "rms_dT_mean_signal_per_frame_C": float(np.sqrt(np.mean(np.diff(t) ** 2))),
        "mean_spatial_std_C": float(np.sqrt(spatial_var).mean()),
        "mean_spatial_var_C2": float(spatial_var.mean()),
        "hot_fraction_ge_120C": float(np.mean(hot120)),
        "hot_fraction_ge_125C": float(np.mean(hot125)),
        "mean_abs_field_dT_per_frame_C": float(np.mean(field_abs_dt)),
        "rms_field_dT_per_frame_C": float(np.mean(field_rms_dt)),
        "spatial_PSD_energy_C2": total_spatial_energy,
        "spatial_k_peak_cycles_per_px": peak_k,
        "spatial_peak_length_px": peak_length,
        "eta_large_length_gt_25px": eta_large,
        "eta_medium_length_10_to_25px": eta_medium,
        "eta_small_length_lt_10px": eta_small,
        "mean_field_bias_vs_GT_C": float(np.mean(bias_vs_gt)) if bias_vs_gt else 0.0,
        "mean_field_MAE_vs_GT_C": float(np.mean(mae_vs_gt)) if mae_vs_gt else 0.0,
        "mean_field_RMSE_vs_GT_C": float(np.mean(rmse_vs_gt)) if rmse_vs_gt else 0.0,
    }
    return summary, radial_mean


def load_temporal_summary() -> pd.DataFrame:
    frames = []
    for model in ["K12", "FNO", "DeepONet"]:
        frames.append(pd.read_csv(SOURCE / f"csv/{model}/block01_{model}_temperature_summary.csv"))
    df = pd.concat(frames, ignore_index=True)
    df["T_bar_bias_vs_original_IR_C"] = df.groupby("model")["T_bar_C"].transform(lambda s: s - s.iloc[0])
    return df


def copy_fetch_assets() -> None:
    copy_file(SOURCE / "README.md", OUT / "source_README.md")
    copy_tree(SOURCE / "csv", OUT / "source_csv")
    copy_tree(SOURCE / "temporal", OUT / "source_temporal_figures")
    copy_tree(SOURCE / "spectral", OUT / "source_temporal_psd_figures")
    copy_tree(SOURCE / "summary", OUT / "source_summary_figures")
    copy_tree(
        SOURCE / "ir_generated_from_prediction_TR",
        OUT / "source_generated_ir_gray_from_prediction_TR_all_models",
    )
    copy_file(SOURCE / "temperature.zip", OUT / "field_archives/temperature.zip")
    copy_file(SOURCE / "frame_exports.zip", OUT / "field_archives/frame_exports.zip")
    copy_file(SOURCE / "block01_K12_temperature_mean_time_ms.png", OUT / "source_figures/block01_K12_temperature_mean_time_ms.png")
    if ALPHA_SOURCE.exists():
        copy_tree(ALPHA_SOURCE, OUT / "related_alpha_psd_1000postseed")


def plot_temporal_psd() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, model in zip(axes, ["K12", "FNO", "DeepONet"]):
        df = pd.read_csv(SOURCE / f"csv/{model}/block01_{model}_temperature_mean_psd.csv")
        for legend, g in df.groupby("legend"):
            ax.semilogy(g["f_Hz"], g["S_T_mean_C2_per_Hz"], label=legend)
        ax.set_title(model)
        ax.set_xlabel("f [Hz]")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("PSD of mean T [C2/Hz]")
    axes[-1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "computed/fig_block01_temporal_psd_all_models.png", dpi=200)
    plt.close(fig)


def plot_spatial_psd(radial_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, model in zip(axes, ["K12", "FNO", "DeepONet"]):
        model_df = radial_df[radial_df["model"].isin(["GT", model])]
        for _, g in model_df.groupby(["model", "mode", "legend"], sort=False):
            label = g["legend"].iloc[0] if g["model"].iloc[0] != "GT" else "Experimental ground truth"
            ax.loglog(g["k_cycles_per_px"], g["E_T_k_C2"], label=label)
        ax.set_title(model)
        ax.set_xlabel("spatial k [cycles/pixel]")
        ax.grid(True, alpha=0.25, which="both")
    axes[0].set_ylabel("radial spatial PSD energy [C2]")
    axes[-1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "computed/fig_block01_spatial_psd_all_models.png", dpi=200)
    plt.close(fig)


def plot_k12_temperature_change(field_df: pd.DataFrame) -> None:
    source = SOURCE / "csv/K12/block01_K12_temperature_mean_time_signal.csv"
    df = pd.read_csv(source)
    fig, ax = plt.subplots(figsize=(9, 4))
    for legend, g in df.groupby("legend", sort=False):
        ax.plot(g["time_ms"], g["T_mean_C"], label=legend, lw=1.2)
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("mean temperature [C]")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "computed/fig_block01_k12_mean_temperature_long_horizon.png", dpi=200)
    plt.close(fig)

    k12 = field_df[field_df["model"].eq("K12")].copy()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(k12["mode"], k12["mean_field_MAE_vs_GT_C"])
    ax.set_ylabel("field MAE vs GT [C]")
    ax.set_xlabel("K12 conditioning")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "computed/fig_block01_k12_field_mae_vs_gt.png", dpi=200)
    plt.close(fig)


def write_readme(temporal_df: pd.DataFrame, field_df: pd.DataFrame) -> None:
    k12_rows = temporal_df[temporal_df["model"].eq("K12")]
    field_k12 = field_df[field_df["model"].isin(["GT", "K12"])]

    def md_table(df: pd.DataFrame, cols: list[str]) -> str:
        small = df[cols].copy()
        for col in small.columns:
            if pd.api.types.is_numeric_dtype(small[col]):
                small[col] = small[col].map(lambda x: f"{x:.4g}")
        return small.to_markdown(index=False)

    readme = f"""# Block 01 Long-Horizon Temperature Field Fetch

This folder is focused on the 1000 post-seed-frame block-01 long-horizon temperature-field prediction.

Source folder:

```text
{SOURCE}
```

Temperature conversion:

```text
T_C = 105 + 30 * IR_gray / 255
```

Frame convention: post-seed frames `1..1000` are used; seed frame `000000` is excluded from all computed summaries.

## Contents

- `source_csv/`: original long-horizon temporal temperature summaries and PSD CSVs for K12, FNO, and DeepONet.
- `source_temporal_figures/`: original mean-temperature time plots.
- `source_temporal_psd_figures/`: original temporal PSD plots.
- `source_summary_figures/`: original per-model summary PNG/PDF.
- `source_generated_ir_gray_from_prediction_TR_all_models/`: 1000-frame cGAN IR gray fields generated from K12/FNO/DeepONet TR predictions under each conditioning.
- `field_archives/`: existing zipped K12 temperature-field frame exports.
- `related_alpha_psd_1000postseed/`: matching block-01 alpha/void-fraction PSD summaries.
- `computed/`: new field-level summaries, radial spatial PSDs, and compact figures.

## K12 Mean Temperature And Temporal PSD

{md_table(k12_rows, ["legend", "T_bar_C", "T_bar_bias_vs_original_IR_C", "variance_T_mean_C2", "E_T_C2", "f_T_peak_Hz"])}

## K12 Field-Level Spatial Summary

{md_table(field_k12, ["model", "mode", "T_bar_field_C", "net_delta_T_last_minus_first_C", "mean_abs_dT_mean_signal_per_frame_C", "mean_abs_field_dT_per_frame_C", "mean_spatial_std_C", "spatial_PSD_energy_C2", "spatial_peak_length_px", "mean_field_MAE_vs_GT_C"])}

## Computed Files

- `computed/block01_temperature_temporal_summary_with_change.csv`
- `computed/block01_temperature_field_summary.csv`
- `computed/block01_temperature_spatial_psd_radial.csv`
- `computed/fig_block01_temporal_psd_all_models.png`
- `computed/fig_block01_spatial_psd_all_models.png`
- `computed/fig_block01_k12_mean_temperature_long_horizon.png`
- `computed/fig_block01_k12_field_mae_vs_gt.png`
"""
    (OUT / "README.md").write_text(readme)


def main() -> None:
    ensure_empty_dir(OUT)
    (OUT / "computed").mkdir(parents=True, exist_ok=True)
    copy_fetch_assets()

    gt_paths = load_gt_manifest()
    first_gt = read_gray_temperature(gt_paths[0])
    bin_ids, centers, _ = radial_template(first_gt.shape)
    gt_frames = [read_gray_temperature(path) for path in gt_paths]

    summaries = []
    radial_rows = []
    gt_summary, gt_radial = summarize_sequence(
        "GT",
        "original_ir",
        "Experimental ground truth",
        gt_paths,
        None,
        bin_ids,
        centers,
    )
    summaries.append(gt_summary)
    for k, e in zip(centers[1:], gt_radial[1:]):
        radial_rows.append(
            {
                "model": "GT",
                "mode": "original_ir",
                "legend": "Experimental ground truth",
                "k_cycles_per_px": float(k),
                "length_px": float(1.0 / k) if k > 0 else math.inf,
                "E_T_k_C2": float(e),
            }
        )

    for model in ["K12", "FNO", "DeepONet"]:
        for mode in ["GT", "all_liquid", "all_vapor"]:
            legend = MODEL_MODE_LABELS[(model, mode)]
            paths = load_prediction_paths(model, mode)
            summary, radial = summarize_sequence(model, mode, legend, paths, gt_frames, bin_ids, centers)
            summaries.append(summary)
            for k, e in zip(centers[1:], radial[1:]):
                radial_rows.append(
                    {
                        "model": model,
                        "mode": mode,
                        "legend": legend,
                        "k_cycles_per_px": float(k),
                        "length_px": float(1.0 / k) if k > 0 else math.inf,
                        "E_T_k_C2": float(e),
                    }
                )

    field_df = pd.DataFrame(summaries)
    radial_df = pd.DataFrame(radial_rows)
    radial_df["eta_T_k"] = radial_df.groupby(["model", "mode"])["E_T_k_C2"].transform(lambda s: s / s.sum())

    temporal_df = load_temporal_summary()
    time_change_rows = []
    for model in ["K12", "FNO", "DeepONet"]:
        ts = pd.read_csv(SOURCE / f"csv/{model}/block01_{model}_temperature_mean_time_signal.csv")
        for legend, g in ts.groupby("legend", sort=False):
            t = g["T_mean_C"].to_numpy(dtype=np.float64)
            time_change_rows.append(
                {
                    "model": model,
                    "legend": legend,
                    "frames": len(t),
                    "T_first_C": t[0],
                    "T_last_C": t[-1],
                    "net_delta_T_last_minus_first_C": t[-1] - t[0],
                    "mean_abs_dT_mean_signal_per_frame_C": np.abs(np.diff(t)).mean(),
                    "rms_dT_mean_signal_per_frame_C": np.sqrt(np.mean(np.diff(t) ** 2)),
                    "max_abs_dT_mean_signal_per_frame_C": np.abs(np.diff(t)).max(),
                }
            )

    temporal_change_df = pd.DataFrame(time_change_rows)
    temporal_summary = temporal_df.merge(temporal_change_df, on=["model", "legend"], how="left")

    temporal_summary.to_csv(OUT / "computed/block01_temperature_temporal_summary_with_change.csv", index=False)
    field_df.to_csv(OUT / "computed/block01_temperature_field_summary.csv", index=False)
    radial_df.to_csv(OUT / "computed/block01_temperature_spatial_psd_radial.csv", index=False)

    plot_temporal_psd()
    plot_spatial_psd(radial_df)
    plot_k12_temperature_change(field_df)
    write_readme(temporal_summary, field_df)

    print(f"wrote {OUT}")
    print(f"field rows: {len(field_df)}")
    print(f"spatial PSD rows: {len(radial_df)}")


if __name__ == "__main__":
    main()
