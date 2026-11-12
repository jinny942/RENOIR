#!/usr/bin/env python3
from __future__ import annotations

from defense_paths import repo_path, data_path

from pathlib import Path
import csv
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import signal


ROOT = repo_path()
GT_ROOT = ROOT / "bubble_spectral_results" / "k12_tr_to_ir_translation" / "TR_inputs"
OUT = ROOT / "bubble_spectral_results" / "experimental_gt_departure_frequency_sensitivity_block01"

BLOCK = 1
FPS = 1000.0
MAX_FRAMES = 1000
F_MIN_HZ = 1.0
F_MAX_HZ = 100.0
WINDOWS = list(range(50, MAX_FRAMES + 1, 50))
OVERLAY_WINDOWS = [100, 200, 400, 600, 800, 1000]
TRAIN_BLOCKS = {0, 1, 2, 5, 6, 7, 10, 11, 12, 15, 16, 17}
VALIDATION_BLOCKS = {3, 8, 13}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.labelsize": 17,
        "axes.linewidth": 1.0,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 11,
        "mathtext.fontset": "dejavusans",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def split_for_block(block: int) -> str:
    if block in TRAIN_BLOCKS:
        return "train"
    if block in VALIDATION_BLOCKS:
        return "validation"
    return "test"


def gt_path_for_global_frame(global_frame: int) -> Path:
    block = int(global_frame) // 100
    local = int(global_frame) % 100
    split = split_for_block(block)
    return GT_ROOT / f"{split}_block{block:02d}_start{block * 100:04d}" / "GT" / f"{local:03d}.png"


from analysis.spectra.temporal.alpha_signal import alpha_from_png




def load_block01_gt_alpha() -> pd.DataFrame:
    start_global = BLOCK * 100
    rows = []
    for rel_frame in range(1, MAX_FRAMES + 1):
        global_frame = start_global + rel_frame
        path = gt_path_for_global_frame(global_frame)
        rows.append(
            {
                "relative_frame": rel_frame,
                "global_frame": global_frame,
                "time_ms": float(rel_frame),
                "alpha": alpha_from_png(path),
                "path": str(path),
            }
        )
    return pd.DataFrame(rows)


def integrate_spectrum(f_hz: np.ndarray, s_alpha: np.ndarray) -> float:
    if len(f_hz) < 2:
        return 0.0
    return float(np.trapz(s_alpha, f_hz))


def peak_from_spectrum(f_hz: np.ndarray, s_alpha: np.ndarray) -> tuple[float, float]:
    mask = (f_hz >= F_MIN_HZ) & (f_hz <= F_MAX_HZ)
    if not np.any(mask):
        return math.nan, math.nan
    f_sub = f_hz[mask]
    s_sub = s_alpha[mask]
    idx = int(np.nanargmax(s_sub))
    return float(f_sub[idx]), float(s_sub[idx])


def parabolic_refined_peak(f_hz: np.ndarray, y: np.ndarray, peak_idx: int) -> float:
    if peak_idx <= 0 or peak_idx >= len(y) - 1 or len(f_hz) < 2:
        return float(f_hz[peak_idx])
    denom = y[peak_idx - 1] - 2.0 * y[peak_idx] + y[peak_idx + 1]
    if denom == 0 or not np.isfinite(denom):
        return float(f_hz[peak_idx])
    delta = 0.5 * (y[peak_idx - 1] - y[peak_idx + 1]) / denom
    delta = float(np.clip(delta, -1.0, 1.0))
    return float(f_hz[peak_idx] + delta * float(np.mean(np.diff(f_hz))))


def smoothed_log_peak(f_hz: np.ndarray, s_alpha: np.ndarray) -> tuple[float, float]:
    mask = (f_hz >= F_MIN_HZ) & (f_hz <= F_MAX_HZ)
    if not np.any(mask):
        return math.nan, math.nan
    f_sub = f_hz[mask]
    s_sub = np.maximum(s_alpha[mask], 1e-30)
    y = np.log10(s_sub)
    if len(y) >= 9:
        window = min(11, len(y) if len(y) % 2 == 1 else len(y) - 1)
        y_smooth = signal.savgol_filter(y, window_length=window, polyorder=2)
    elif len(y) >= 5:
        window = len(y) if len(y) % 2 == 1 else len(y) - 1
        y_smooth = signal.savgol_filter(y, window_length=window, polyorder=2)
    else:
        y_smooth = y
    idx = int(np.nanargmax(y_smooth))
    refined = parabolic_refined_peak(f_sub, y_smooth, idx)
    return refined, float(10.0 ** y_smooth[idx])


def full_periodogram(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return signal.periodogram(
        alpha,
        fs=FPS,
        window="hann",
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )


def welch_psd(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    nperseg = min(256, len(alpha))
    f_hz, s_alpha = signal.welch(
        alpha,
        fs=FPS,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )
    return f_hz, s_alpha, nperseg


def style_axes(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color="#d8d5cc", linewidth=0.8, alpha=0.55)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.0)
    ax.tick_params(color="black", labelcolor="#25282a", width=0.9)


def save_frequency_sensitivity_plot(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    ax.plot(df["window_frames"], df["periodogram_peak_Hz"], color="#0072B2", linewidth=2.2, marker="o", markersize=4, label="raw periodogram peak")
    ax.plot(df["window_frames"], df["welch_peak_Hz"], color="#D55E00", linewidth=2.2, marker="s", markersize=4, label="Welch peak")
    ax.plot(df["window_frames"], df["smoothed_periodogram_peak_Hz"], color="#009E73", linewidth=2.8, marker="D", markersize=4, label="smoothed periodogram peak")
    ax.set_xlabel("window length [ms]")
    ax.set_ylabel("departure frequency [Hz]")
    ax.set_xlim(min(WINDOWS), max(WINDOWS))
    ax.set_ylim(0.0, F_MAX_HZ)
    style_axes(ax)
    legend = ax.legend(frameon=True, loc="upper right")
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#d8d5cc")
    legend.get_frame().set_alpha(0.92)
    path = OUT / "fig_departure_frequency_vs_window.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def save_psd_overlay(alpha: np.ndarray) -> tuple[Path, list[dict[str, object]]]:
    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    rows: list[dict[str, object]] = []
    colors = ["#202124", "#0072B2", "#D55E00", "#CC79A7", "#009E73", "#56B4E9"]
    for color, window in zip(colors, OVERLAY_WINDOWS):
        f_hz, s_alpha = full_periodogram(alpha[:window])
        f_peak, s_peak = smoothed_log_peak(f_hz, s_alpha)
        rows.extend(
            {
                "window_frames": int(window),
                "f_Hz": float(f),
                "S_alpha": float(s),
                "smoothed_periodogram_peak_Hz": float(f_peak),
                "smoothed_periodogram_peak_S_alpha": float(s_peak),
            }
            for f, s in zip(f_hz, s_alpha)
            if F_MIN_HZ <= f <= F_MAX_HZ
        )
        ax.plot(f_hz, np.maximum(s_alpha, 1e-30), color=color, linewidth=2.0, label=f"{window} ms")
    ax.set_xlim(0.0, F_MAX_HZ)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 1e-3)
    ax.set_xlabel(r"$f_k$ [Hz]")
    ax.set_ylabel(r"$S_\alpha(f_k)$")
    style_axes(ax)
    legend = ax.legend(frameon=True, loc="upper right", ncols=2)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#d8d5cc")
    legend.get_frame().set_alpha(0.92)
    path = OUT / "fig_gt_psd_window_overlay.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path, rows


def save_welch_overlay(alpha: np.ndarray) -> tuple[Path, list[dict[str, object]]]:
    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    rows: list[dict[str, object]] = []
    colors = ["#202124", "#0072B2", "#D55E00", "#CC79A7", "#009E73", "#56B4E9"]
    for color, window in zip(colors, OVERLAY_WINDOWS):
        f_hz, s_alpha, nperseg = welch_psd(alpha[:window])
        f_peak, s_peak = peak_from_spectrum(f_hz, s_alpha)
        rows.extend(
            {
                "window_frames": int(window),
                "welch_nperseg": int(nperseg),
                "f_Hz": float(f),
                "S_alpha": float(s),
                "welch_peak_Hz": float(f_peak),
                "welch_peak_S_alpha": float(s_peak),
            }
            for f, s in zip(f_hz, s_alpha)
            if F_MIN_HZ <= f <= F_MAX_HZ
        )
        ax.plot(f_hz, np.maximum(s_alpha, 1e-30), color=color, linewidth=2.0, label=f"{window} ms")
    ax.set_xlim(0.0, F_MAX_HZ)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 1e-3)
    ax.set_xlabel(r"$f_k$ [Hz]")
    ax.set_ylabel(r"$S_\alpha(f_k)$")
    style_axes(ax)
    legend = ax.legend(frameon=True, loc="upper right", ncols=2)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#d8d5cc")
    legend.get_frame().set_alpha(0.92)
    path = OUT / "fig_gt_psd_overlay_welch.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path, rows


def save_alpha_plot(alpha_df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 4.6), constrained_layout=True)
    ax.plot(alpha_df["time_ms"], alpha_df["alpha"], color="#202124", linewidth=2.2)
    ax.set_xlim(0.0, float(MAX_FRAMES))
    ax.set_ylim(0.0, max(0.12, float(alpha_df["alpha"].max()) * 1.12))
    ax.set_xlabel("time [ms]")
    ax.set_ylabel(r"$\alpha[n]$")
    style_axes(ax)
    path = OUT / "fig_experimental_gt_alpha_1000ms.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    alpha_df = load_block01_gt_alpha()
    alpha_df.to_csv(OUT / "experimental_gt_alpha_time_signal.csv", index=False)
    alpha = alpha_df["alpha"].to_numpy(dtype=float)

    rows: list[dict[str, object]] = []
    for window in WINDOWS:
        x = alpha[:window]
        f_p, s_p = full_periodogram(x)
        raw_peak_hz, raw_peak_power = peak_from_spectrum(f_p, s_p)
        smooth_peak_hz, smooth_peak_power = smoothed_log_peak(f_p, s_p)
        f_w, s_w, nperseg = welch_psd(x)
        welch_peak_hz, welch_peak_power = peak_from_spectrum(f_w, s_w)
        rows.append(
            {
                "window_frames": int(window),
                "duration_ms": float(window),
                "alpha_bar": float(np.mean(x)),
                "alpha_variance": float(np.mean((x - np.mean(x)) ** 2)),
                "periodogram_df_Hz": float(FPS / window),
                "periodogram_peak_Hz": raw_peak_hz,
                "periodogram_peak_S_alpha": raw_peak_power,
                "smoothed_periodogram_peak_Hz": smooth_peak_hz,
                "smoothed_periodogram_peak_S_alpha": smooth_peak_power,
                "welch_nperseg": int(nperseg),
                "welch_df_Hz": float(FPS / nperseg),
                "welch_peak_Hz": welch_peak_hz,
                "welch_peak_S_alpha": welch_peak_power,
                "E_alpha_periodogram": integrate_spectrum(f_p, s_p),
                "E_alpha_welch": integrate_spectrum(f_w, s_w),
            }
        )
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(OUT / "departure_frequency_sensitivity.csv", index=False)

    stable = sensitivity[sensitivity["window_frames"] >= 500]["smoothed_periodogram_peak_Hz"].to_numpy(dtype=float)
    recommended = {
        "recommended_estimator": "median smoothed_periodogram_peak_Hz over windows >= 500 ms",
        "departure_frequency_Hz": float(np.nanmedian(stable)),
        "q25_Hz": float(np.nanpercentile(stable, 25)),
        "q75_Hz": float(np.nanpercentile(stable, 75)),
        "min_Hz": float(np.nanmin(stable)),
        "max_Hz": float(np.nanmax(stable)),
        "windows_used": "500,550,...,1000 ms",
    }
    with (OUT / "recommended_departure_frequency.json").open("w", encoding="utf-8") as f:
        json.dump(recommended, f, indent=2)
    with (OUT / "recommended_departure_frequency.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(recommended.keys()))
        writer.writeheader()
        writer.writerow(recommended)

    alpha_plot = save_alpha_plot(alpha_df)
    sensitivity_plot = save_frequency_sensitivity_plot(sensitivity)
    psd_plot, psd_rows = save_psd_overlay(alpha)
    pd.DataFrame(psd_rows).to_csv(OUT / "periodogram_psd_by_window.csv", index=False)
    welch_plot, welch_rows = save_welch_overlay(alpha)
    pd.DataFrame(welch_rows).to_csv(OUT / "welch_psd_by_window.csv", index=False)

    manifest = pd.DataFrame(
        [
            {"kind": "alpha_time", "path": str(alpha_plot)},
            {"kind": "departure_frequency_sensitivity", "path": str(sensitivity_plot)},
            {"kind": "psd_window_overlay", "path": str(psd_plot)},
            {"kind": "overlay_welch", "path": str(welch_plot)},
            {"kind": "alpha_time_csv", "path": str(OUT / "experimental_gt_alpha_time_signal.csv")},
            {"kind": "sensitivity_csv", "path": str(OUT / "departure_frequency_sensitivity.csv")},
            {"kind": "welch_psd_csv", "path": str(OUT / "welch_psd_by_window.csv")},
            {"kind": "recommended_frequency_json", "path": str(OUT / "recommended_departure_frequency.json")},
        ]
    )
    manifest.to_csv(OUT / "manifest.csv", index=False)
    print(OUT)
    print(json.dumps(recommended, indent=2))


if __name__ == "__main__":
    main()
