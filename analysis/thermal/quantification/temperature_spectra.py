#!/usr/bin/env python3
from __future__ import annotations

from defense_paths import repo_path, data_path

from pathlib import Path
import math

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy import signal


ROOT = repo_path()
SOURCE_ROOT = ROOT / "bubble_spectral_results/k12_tr_to_ir_translation"
SOURCE_MANIFEST = SOURCE_ROOT / "k12_tr_to_ir_manifest.csv"
OUT = SOURCE_ROOT / "temperature_temporal_spatial_reduction"

FPS = 12.0
BLOCK_FRAMES = 100
N_K_BINS = 48
TEMP_LOW_C = 105.0
TEMP_HIGH_C = 135.0
TRAIN_BLOCKS = {0, 1, 2, 5, 6, 7, 10, 11, 12, 15, 16, 17}
VALIDATION_BLOCKS = {3, 8, 13}
MODES = ["GT", "true_history", "all_liquid_history", "all_vapor_history"]
PRED_MODES = ["true_history", "all_liquid_history", "all_vapor_history"]
MODE_STYLES = {
    "GT": ("GT", "#666666", "--", 1.8),
    "true_history": ("prediction, conditioned on GT", "#111111", "-", 1.45),
    "all_liquid_history": ("prediction, conditioned on 20 liquid", "#e41a1c", "-", 1.35),
    "all_vapor_history": ("prediction, conditioned on 20 vapor", "#377eb8", "-", 1.35),
}


def split_for_block(block: int) -> str:
    if block in TRAIN_BLOCKS:
        return "train"
    if block in VALIDATION_BLOCKS:
        return "validation"
    return "test"


def gray_to_temperature(gray: np.ndarray) -> np.ndarray:
    return TEMP_LOW_C + gray.astype(np.float32) * ((TEMP_HIGH_C - TEMP_LOW_C) / 255.0)


def load_temperature_stack(rows: pd.DataFrame) -> np.ndarray:
    frames = []
    for _, row in rows.sort_values("frame").iterrows():
        path = Path(row["ir_gray_path"])
        gray = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
        frames.append(gray_to_temperature(gray))
    return np.stack(frames, axis=0).astype(np.float32)


def make_k_grid(shape: tuple[int, int], n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ny, nx = shape
    kx = np.fft.fftfreq(nx, d=1.0)
    ky = np.fft.fftfreq(ny, d=1.0)
    kx_grid, ky_grid = np.meshgrid(kx, ky)
    k_radius = np.sqrt(kx_grid**2 + ky_grid**2)
    edges = np.linspace(0.0, float(k_radius.max()), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    flat_k = k_radius.ravel()
    bin_index = np.searchsorted(edges, flat_k, side="right") - 1
    valid = (bin_index >= 0) & (bin_index < n_bins)
    return centers, bin_index, valid


def radial_energy_for_temperature(frame_t: np.ndarray, k_centers: np.ndarray, bin_index: np.ndarray, valid: np.ndarray) -> np.ndarray:
    ny, nx = frame_t.shape
    q = frame_t.astype(float) - float(frame_t.mean())
    q_fft = np.fft.fft2(q)
    e_mode = np.abs(q_fft) ** 2 / float((nx * ny) ** 2)
    e_k = np.zeros(len(k_centers), dtype=float)
    np.add.at(e_k, bin_index[valid], e_mode.ravel()[valid])
    return e_k


def spatial_spectrum_metrics(e_k: np.ndarray, k_centers: np.ndarray) -> dict[str, float]:
    total = float(np.nansum(e_k))
    if total > 0:
        eta = e_k / total
        peak_idx = int(np.nanargmax(e_k))
        k_peak = float(k_centers[peak_idx])
        length_peak = float(1.0 / k_peak) if k_peak > 0 else math.inf
        p = eta[np.isfinite(eta) & (eta > 0)]
        entropy = -float(np.sum(p * np.log(p))) / math.log(len(eta)) if len(p) and len(eta) > 1 else np.nan
    else:
        eta = np.full_like(e_k, np.nan, dtype=float)
        k_peak = np.nan
        length_peak = np.nan
        entropy = np.nan

    k_min = float(k_centers.min())
    k_max = float(k_centers.max())
    k1 = k_min + (k_max - k_min) / 3.0
    k2 = k_min + 2.0 * (k_max - k_min) / 3.0
    large = (k_centers >= k_min) & (k_centers <= k1)
    medium = (k_centers > k1) & (k_centers <= k2)
    small = (k_centers > k2) & (k_centers <= k_max)
    return {
        "E_T_spatial_total_frame_C2": total,
        "k_peak_frame": k_peak,
        "length_peak_frame_px": length_peak,
        "eta_large_frame": float(np.nansum(eta[large])),
        "eta_medium_frame": float(np.nansum(eta[medium])),
        "eta_small_frame": float(np.nansum(eta[small])),
        "H_spatial_eta_frame": entropy,
    }


def spatial_distance(e_gt: np.ndarray, e_pred: np.ndarray) -> dict[str, float]:
    total_gt = float(np.nansum(e_gt))
    total_pred = float(np.nansum(e_pred))
    eta_gt = e_gt / total_gt if total_gt > 0 else np.full_like(e_gt, np.nan)
    eta_pred = e_pred / total_pred if total_pred > 0 else np.full_like(e_pred, np.nan)
    d_eta = math.sqrt(float(np.nansum((eta_pred - eta_gt) ** 2)))
    eps = max(float(np.nanmax([np.nanmax(e_gt), np.nanmax(e_pred)])) * 1e-12, 1e-30)
    d_loge = math.sqrt(float(np.nansum((np.log(e_pred + eps) - np.log(e_gt + eps)) ** 2)))
    c_gt = np.nancumsum(np.nan_to_num(eta_gt, nan=0.0))
    c_pred = np.nancumsum(np.nan_to_num(eta_pred, nan=0.0))
    d_cum = float(np.nansum(np.abs(c_pred - c_gt)))
    return {
        "D_k_eta_frame": d_eta,
        "D_k_logE_frame": d_loge,
        "D_k_cum_frame": d_cum,
    }


def integrate_spectrum(f: np.ndarray, s: np.ndarray) -> float:
    if len(f) < 2:
        return 0.0
    return float(np.trapz(s, f))


def welch_psd(x: np.ndarray, fps: float = FPS, nperseg: int = 64) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    nperseg = int(min(nperseg, len(x)))
    nperseg = max(nperseg, 2)
    return signal.welch(
        x,
        fs=fps,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )


def temporal_psd_metrics(x: np.ndarray, f: np.ndarray, s: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    x_bar = float(np.mean(x))
    x_prime = x - x_bar
    variance = float(np.mean(x_prime**2))
    total = integrate_spectrum(f, s)
    peak_idx = 1 + int(np.argmax(s[1:])) if len(f) > 1 else 0
    if total > 0:
        centroid = integrate_spectrum(f, f * s) / total
        bandwidth = math.sqrt(max(integrate_spectrum(f, (f - centroid) ** 2 * s) / total, 0.0))
        df = np.mean(np.diff(f)) if len(f) > 1 else 1.0
        p = np.maximum(s, 0.0) * df
        if p.sum() > 0:
            p = p / p.sum()
            p_nonzero = p[p > 0]
            entropy = -float(np.sum(p_nonzero * np.log(p_nonzero))) / math.log(len(p)) if len(p) > 1 else np.nan
        else:
            entropy = np.nan
    else:
        centroid = np.nan
        bandwidth = np.nan
        entropy = np.nan
    return {
        "T_mean_postseed_C": x_bar,
        "variance_T_mean_C2": variance,
        "E_T_temporal_C2": total,
        "E_T_minus_variance_C2": total - variance,
        "f_T_peak_Hz": float(f[peak_idx]) if len(f) else np.nan,
        "f_T_centroid_Hz": centroid,
        "f_T_bandwidth_Hz": bandwidth,
        "H_T_temporal_norm": entropy,
    }


def temporal_distance(f: np.ndarray, s_gt: np.ndarray, s_pred: np.ndarray) -> dict[str, float]:
    total_gt = integrate_spectrum(f, s_gt)
    total_pred = integrate_spectrum(f, s_pred)
    df = np.mean(np.diff(f)) if len(f) > 1 else 1.0
    p_gt = np.maximum(s_gt, 0.0) * df
    p_pred = np.maximum(s_pred, 0.0) * df
    p_gt = p_gt / p_gt.sum() if p_gt.sum() > 0 else np.full_like(p_gt, np.nan)
    p_pred = p_pred / p_pred.sum() if p_pred.sum() > 0 else np.full_like(p_pred, np.nan)
    d_shape = math.sqrt(float(np.nansum((p_pred - p_gt) ** 2)))
    eps = max(float(np.nanmax([np.nanmax(s_gt), np.nanmax(s_pred)])) * 1e-12, 1e-30)
    d_log = math.sqrt(float(np.nansum((np.log(s_pred + eps) - np.log(s_gt + eps)) ** 2)))
    return {
        "D_f_shape": d_shape,
        "D_f_logPSD": d_log,
        "delta_E_T_temporal_C2": total_pred - total_gt,
        "ratio_E_T_temporal": total_pred / total_gt if total_gt > 0 else np.nan,
    }


def load_all_stacks(manifest: pd.DataFrame) -> dict[tuple[int, str], np.ndarray]:
    stacks: dict[tuple[int, str], np.ndarray] = {}
    for block in range(18):
        for mode in MODES:
            rows = manifest[(manifest["block"] == block) & (manifest["mode"] == mode)]
            if len(rows) != BLOCK_FRAMES:
                raise ValueError(f"Expected {BLOCK_FRAMES} frames for block {block} mode {mode}, found {len(rows)}")
            stacks[(block, mode)] = load_temperature_stack(rows)
        print(f"[load] block {block:02d}", flush=True)
    return stacks


def analyze(stacks: dict[tuple[int, str], np.ndarray]) -> dict[str, pd.DataFrame]:
    shape = tuple(next(iter(stacks.values())).shape[1:])
    k_centers, bin_index, valid = make_k_grid(shape, N_K_BINS)
    frame_rows: list[dict[str, object]] = []
    frame_spectrum_rows: list[dict[str, object]] = []
    distance_rows: list[dict[str, object]] = []
    temporal_metric_rows: list[dict[str, object]] = []
    temporal_spectrum_rows: list[dict[str, object]] = []
    temporal_distance_rows: list[dict[str, object]] = []
    spatial_sequence_metric_rows: list[dict[str, object]] = []
    spatial_sequence_spectrum_rows: list[dict[str, object]] = []
    spatial_sequence_distance_rows: list[dict[str, object]] = []
    spectra_by_key: dict[tuple[int, str], list[np.ndarray]] = {}
    temporal_psd_by_key: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}

    for block in range(18):
        for mode in MODES:
            stack = stacks[(block, mode)]
            mean_t = stack.mean(axis=(1, 2))
            bar_t = float(mean_t.mean())
            std_t = stack.std(axis=(1, 2))
            min_t = stack.min(axis=(1, 2))
            max_t = stack.max(axis=(1, 2))
            spectra: list[np.ndarray] = []
            for frame in range(BLOCK_FRAMES):
                e_k = radial_energy_for_temperature(stack[frame], k_centers, bin_index, valid)
                spectra.append(e_k)
                spatial_metrics = spatial_spectrum_metrics(e_k, k_centers)
                frame_rows.append(
                    {
                        "split": split_for_block(block),
                        "block": int(block),
                        "is_k12_train_block": bool(block in TRAIN_BLOCKS),
                        "k": 12,
                        "mode": mode,
                        "role": "gt" if mode == "GT" else "pred",
                        "frame": int(frame),
                        "time_s": frame / FPS,
                        "concat_frame": int(block * BLOCK_FRAMES + frame),
                        "T_mean_C": float(mean_t[frame]),
                        "T_bar_block_C": bar_t,
                        "T_prime_C": float(mean_t[frame] - bar_t),
                        "T_min_C": float(min_t[frame]),
                        "T_max_C": float(max_t[frame]),
                        "T_std_spatial_C": float(std_t[frame]),
                        "hot_fraction_ge_120C": float(np.mean(stack[frame] >= 120.0)),
                        "hot_fraction_ge_125C": float(np.mean(stack[frame] >= 125.0)),
                        **spatial_metrics,
                    }
                )
                for k_value, energy in zip(k_centers, e_k):
                    frame_spectrum_rows.append(
                        {
                            "split": split_for_block(block),
                            "block": int(block),
                            "k": 12,
                            "mode": mode,
                            "role": "gt" if mode == "GT" else "pred",
                            "frame": int(frame),
                            "k_spatial": float(k_value),
                            "E_T_k_frame_C2": float(energy),
                            "eta_T_k_frame": float(energy / e_k.sum()) if e_k.sum() > 0 else np.nan,
                        }
                    )
            spectra_by_key[(block, mode)] = spectra

            postseed_mean_t = mean_t[1:]
            f, s = welch_psd(postseed_mean_t)
            temporal_psd_by_key[(block, mode)] = (f, s)
            temporal_metrics = temporal_psd_metrics(postseed_mean_t, f, s)
            temporal_metric_rows.append(
                {
                    "split": split_for_block(block),
                    "block": int(block),
                    "is_k12_train_block": bool(block in TRAIN_BLOCKS),
                    "k": 12,
                    "mode": mode,
                    "role": "gt" if mode == "GT" else "pred",
                    "frames_used": int(len(postseed_mean_t)),
                    "seed_frame_excluded": True,
                    **temporal_metrics,
                }
            )
            for freq, power in zip(f, s):
                temporal_spectrum_rows.append(
                    {
                        "split": split_for_block(block),
                        "block": int(block),
                        "k": 12,
                        "mode": mode,
                        "role": "gt" if mode == "GT" else "pred",
                        "f_Hz": float(freq),
                        "S_T_mean_C2_per_Hz": float(power),
                    }
                )

            e_mean = np.mean(np.stack(spectra[1:], axis=0), axis=0)
            spatial_metrics = spatial_spectrum_metrics(e_mean, k_centers)
            spatial_sequence_metric_rows.append(
                {
                    "split": split_for_block(block),
                    "block": int(block),
                    "is_k12_train_block": bool(block in TRAIN_BLOCKS),
                    "k": 12,
                    "mode": mode,
                    "role": "gt" if mode == "GT" else "pred",
                    "frames_used": BLOCK_FRAMES - 1,
                    "seed_frame_excluded": True,
                    **{key.replace("_frame", "_sequence"): value for key, value in spatial_metrics.items()},
                }
            )
            eta = e_mean / e_mean.sum() if e_mean.sum() > 0 else np.full_like(e_mean, np.nan)
            for k_value, energy, eta_value in zip(k_centers, e_mean, eta):
                spatial_sequence_spectrum_rows.append(
                    {
                        "split": split_for_block(block),
                        "block": int(block),
                        "k": 12,
                        "mode": mode,
                        "role": "gt" if mode == "GT" else "pred",
                        "k_spatial": float(k_value),
                        "E_T_k_sequence_C2": float(energy),
                        "eta_T_k_sequence": float(eta_value),
                    }
                )
        print(f"[analyze] block {block:02d}", flush=True)

    frame_metrics = pd.DataFrame(frame_rows)
    frame_spectra = pd.DataFrame(frame_spectrum_rows)
    temporal_metrics = pd.DataFrame(temporal_metric_rows)
    temporal_spectra = pd.DataFrame(temporal_spectrum_rows)
    spatial_sequence_metrics = pd.DataFrame(spatial_sequence_metric_rows)
    spatial_sequence_spectra = pd.DataFrame(spatial_sequence_spectrum_rows)

    frame_index = frame_metrics.set_index(["block", "mode", "frame"])
    for block in range(18):
        gt_stack = stacks[(block, "GT")]
        gt_spectra = spectra_by_key[(block, "GT")]
        for mode in PRED_MODES:
            pred_stack = stacks[(block, mode)]
            pred_spectra = spectra_by_key[(block, mode)]
            for frame in range(BLOCK_FRAMES):
                diff = pred_stack[frame] - gt_stack[frame]
                comp = spatial_distance(gt_spectra[frame], pred_spectra[frame])
                gt_metric = frame_index.loc[(block, "GT", frame)]
                pred_metric = frame_index.loc[(block, mode, frame)]
                distance_rows.append(
                    {
                        "split": split_for_block(block),
                        "block": int(block),
                        "is_k12_train_block": bool(block in TRAIN_BLOCKS),
                        "k": 12,
                        "mode": mode,
                        "role": "pred",
                        "frame": int(frame),
                        "time_s": frame / FPS,
                        "concat_frame": int(block * BLOCK_FRAMES + frame),
                        "T_mean_bias_C": float(np.mean(diff)),
                        "T_mae_C": float(np.mean(np.abs(diff))),
                        "T_rmse_C": float(np.sqrt(np.mean(diff**2))),
                        **comp,
                        "delta_k_peak_frame": float(pred_metric["k_peak_frame"] - gt_metric["k_peak_frame"]),
                        "delta_E_T_spatial_total_frame_C2": float(
                            pred_metric["E_T_spatial_total_frame_C2"] - gt_metric["E_T_spatial_total_frame_C2"]
                        ),
                        "delta_eta_large_frame": float(pred_metric["eta_large_frame"] - gt_metric["eta_large_frame"]),
                        "delta_eta_small_frame": float(pred_metric["eta_small_frame"] - gt_metric["eta_small_frame"]),
                    }
                )

            f_gt, s_gt = temporal_psd_by_key[(block, "GT")]
            f_pred, s_pred = temporal_psd_by_key[(block, mode)]
            if len(f_gt) != len(f_pred) or not np.allclose(f_gt, f_pred):
                raise ValueError("Temporal frequency grids do not match.")
            temporal_distance_rows.append(
                {
                    "split": split_for_block(block),
                    "block": int(block),
                    "is_k12_train_block": bool(block in TRAIN_BLOCKS),
                    "k": 12,
                    "mode": mode,
                    "role": "pred",
                    **temporal_distance(f_gt, s_gt, s_pred),
                }
            )

            gt_e = np.mean(np.stack(spectra_by_key[(block, "GT")][1:], axis=0), axis=0)
            pred_e = np.mean(np.stack(spectra_by_key[(block, mode)][1:], axis=0), axis=0)
            spatial_sequence_distance_rows.append(
                {
                    "split": split_for_block(block),
                    "block": int(block),
                    "is_k12_train_block": bool(block in TRAIN_BLOCKS),
                    "k": 12,
                    "mode": mode,
                    "role": "pred",
                    **{key.replace("_frame", "_sequence"): value for key, value in spatial_distance(gt_e, pred_e).items()},
                }
            )

    return {
        "frame_metrics": frame_metrics,
        "frame_spectra": frame_spectra,
        "frame_distances": pd.DataFrame(distance_rows),
        "temporal_metrics": temporal_metrics,
        "temporal_spectra": temporal_spectra,
        "temporal_distances": pd.DataFrame(temporal_distance_rows),
        "spatial_sequence_metrics": spatial_sequence_metrics,
        "spatial_sequence_spectra": spatial_sequence_spectra,
        "spatial_sequence_distances": pd.DataFrame(spatial_sequence_distance_rows),
    }


def plot_train_block_spans(ax, ymin: float | None = None, ymax: float | None = None) -> None:
    for block in range(18):
        x0 = block * BLOCK_FRAMES
        if block in TRAIN_BLOCKS:
            rect = Rectangle(
                (x0, 0),
                BLOCK_FRAMES,
                1,
                transform=ax.get_xaxis_transform(),
                facecolor="#eeeeee",
                edgecolor="#888888",
                linewidth=0.7,
                linestyle=(0, (4, 3)),
                zorder=0,
            )
            ax.add_patch(rect)
        ax.axvline(x0, color="#dddddd", linewidth=0.6, zorder=0)
        ax.text(
            x0 + BLOCK_FRAMES / 2,
            0.985,
            f"B{block:02d}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7,
            color="#555555",
        )
    ax.set_xlim(0, 18 * BLOCK_FRAMES)
    if ymin is not None and ymax is not None:
        ax.set_ylim(ymin, ymax)


def line_modes(ax, df: pd.DataFrame, metric: str, modes: list[str]) -> None:
    for mode in modes:
        label, color, linestyle, linewidth = MODE_STYLES[mode]
        sub = df[df["mode"] == mode].sort_values(["block", "frame"])
        if sub.empty:
            continue
        ax.plot(sub["concat_frame"], sub[metric], color=color, linestyle=linestyle, linewidth=linewidth, label=label, alpha=0.95)


def block_metric_lines(ax, df: pd.DataFrame, metric: str, modes: list[str]) -> None:
    for mode in modes:
        label, color, linestyle, linewidth = MODE_STYLES[mode]
        sub = df[df["mode"] == mode].sort_values("block")
        if sub.empty:
            continue
        ax.plot(sub["block"], sub[metric], marker="o", color=color, linestyle=linestyle, linewidth=linewidth, label=label)
    for block in TRAIN_BLOCKS:
        ax.axvspan(block - 0.45, block + 0.45, facecolor="#eeeeee", edgecolor="#888888", linewidth=0.5, linestyle=(0, (4, 3)), zorder=0)
    ax.set_xlim(-0.7, 17.7)
    ax.set_xticks(range(18))
    ax.set_xticklabels([f"B{b:02d}" for b in range(18)], rotation=90)
    ax.grid(True, axis="y", alpha=0.28)


def write_temporal_all_blocks(frame_metrics: pd.DataFrame, frame_distances: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(6, 1, figsize=(16.8, 11.0), sharex=True)
    tprime_lim = max(0.6, float(np.nanpercentile(np.abs(frame_metrics["T_prime_C"]), 99)) * 1.1)
    specs = [
        ("T_mean_C", r"$\langle T\rangle_{xy}[n]$ [$^\circ$C]", (TEMP_LOW_C, TEMP_HIGH_C), frame_metrics, MODES),
        ("T_bar_block_C", r"block $\overline{T}$ [$^\circ$C]", (TEMP_LOW_C, TEMP_HIGH_C), frame_metrics, MODES),
        ("T_prime_C", r"$\langle T\rangle_{xy}'[n]$ [$^\circ$C]", (-tprime_lim, tprime_lim), frame_metrics, MODES),
        ("T_std_spatial_C", r"spatial std$(T)$ [$^\circ$C]", None, frame_metrics, MODES),
        ("hot_fraction_ge_120C", r"area fraction $T\geq120^\circ$C", (0.0, 1.0), frame_metrics, MODES),
        ("T_rmse_C", r"pixel RMSE vs GT [$^\circ$C]", None, frame_distances, PRED_MODES),
    ]
    for ax, (metric, ylabel, ylim, source, modes) in zip(axes, specs):
        plot_train_block_spans(ax, *(ylim or (None, None)))
        line_modes(ax, source, metric, modes)
        if "RMSE" in ylabel:
            ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.28)
    axes[-1].set_xlabel("concatenated frame index, 100 frames per target block")
    handles, _ = axes[0].get_legend_handles_labels()
    handles.append(Patch(facecolor="#eeeeee", edgecolor="#888888", linestyle="--", label="k12 training block"))
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.012))
    fig.suptitle("k12 TR->IR temperature temporal reduction: GT and three conditioning modes", y=1.038, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    path = OUT / "fig_temperature_temporal_all_blocks.png"
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return path


def write_temporal_block_metrics(temporal_metrics: pd.DataFrame, temporal_distances: pd.DataFrame) -> Path:
    merged = temporal_metrics.copy()
    fig, axes = plt.subplots(5, 1, figsize=(15.5, 10.5), sharex=True)
    specs = [
        (merged, "T_mean_postseed_C", r"post-seed mean $\langle T\rangle_{xy}$ [$^\circ$C]", MODES),
        (merged, "E_T_temporal_C2", r"$E_T=\int S_{\langle T\rangle}(f)df$ [$^\circ$C$^2$]", MODES),
        (merged, "f_T_peak_Hz", r"$f_T^{peak}$ [Hz]", MODES),
        (merged, "H_T_temporal_norm", "temporal PSD entropy", MODES),
        (temporal_distances, "D_f_shape", r"temporal PSD shape distance vs GT", PRED_MODES),
    ]
    for ax, (source, metric, ylabel, modes) in zip(axes, specs):
        block_metric_lines(ax, source, metric, modes)
        if metric.startswith("D_"):
            ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9)
        ax.set_ylabel(ylabel)
    handles, _ = axes[0].get_legend_handles_labels()
    handles.append(Patch(facecolor="#eeeeee", edgecolor="#888888", linestyle="--", label="k12 training block"))
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.012))
    fig.suptitle("k12 TR->IR temperature temporal PSD reductions by block, seed frame excluded", y=1.04, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    path = OUT / "fig_temperature_temporal_psd_block_metrics.png"
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return path


def write_spatial_all_blocks(frame_metrics: pd.DataFrame, frame_distances: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(6, 1, figsize=(16.8, 11.0), sharex=True)
    specs = [
        ("E_T_spatial_total_frame_C2", r"$\sum_k E_T(k,n)$ [$^\circ$C$^2$]", None, frame_metrics, MODES),
        ("k_peak_frame", r"$k_T^{peak}(n)$ [cycles/pixel]", None, frame_metrics, MODES),
        ("eta_large_frame", r"$\eta_T^{large}(n)$", (0.0, 1.03), frame_metrics, MODES),
        ("eta_small_frame", r"$\eta_T^{small}(n)$", (0.0, 1.03), frame_metrics, MODES),
        ("D_k_eta_frame", r"spatial $D_k^{\eta}(n)$ vs GT", None, frame_distances, PRED_MODES),
        ("D_k_logE_frame", r"spatial $D_k^{\log E}(n)$ vs GT", None, frame_distances, PRED_MODES),
    ]
    for ax, (metric, ylabel, ylim, source, modes) in zip(axes, specs):
        plot_train_block_spans(ax, *(ylim or (None, None)))
        line_modes(ax, source, metric, modes)
        if metric.startswith("D_"):
            ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.28)
    axes[-1].set_xlabel("concatenated frame index, 100 frames per target block")
    handles, _ = axes[0].get_legend_handles_labels()
    handles.append(Patch(facecolor="#eeeeee", edgecolor="#888888", linestyle="--", label="k12 training block"))
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.012))
    fig.suptitle("k12 TR->IR temperature spatial reductions: frame-wise spectra and distances", y=1.038, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    path = OUT / "fig_temperature_spatial_all_blocks.png"
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return path


def write_block_panels(frame_metrics: pd.DataFrame, frame_distances: pd.DataFrame) -> list[Path]:
    paths: list[Path] = []
    panel_dir = OUT / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    for block in range(18):
        fig, axes = plt.subplots(3, 2, figsize=(12.5, 8.2), sharex=True)
        axes = axes.ravel()
        specs = [
            ("T_mean_C", r"$\langle T\rangle_{xy}$ [$^\circ$C]", frame_metrics, MODES, (TEMP_LOW_C, TEMP_HIGH_C)),
            ("T_prime_C", r"$\langle T\rangle_{xy}'$ [$^\circ$C]", frame_metrics, MODES, None),
            ("T_std_spatial_C", r"spatial std$(T)$ [$^\circ$C]", frame_metrics, MODES, None),
            ("E_T_spatial_total_frame_C2", r"$\sum_k E_T(k,n)$ [$^\circ$C$^2$]", frame_metrics, MODES, None),
            ("k_peak_frame", r"$k_T^{peak}(n)$", frame_metrics, MODES, None),
            ("T_rmse_C", r"pixel RMSE vs GT [$^\circ$C]", frame_distances, PRED_MODES, None),
        ]
        for ax, (metric, ylabel, source, modes, ylim) in zip(axes, specs):
            sub_source = source[source["block"] == block]
            for mode in modes:
                label, color, linestyle, linewidth = MODE_STYLES[mode]
                sub = sub_source[sub_source["mode"] == mode].sort_values("frame")
                if sub.empty:
                    continue
                ax.plot(sub["frame"], sub[metric], color=color, linestyle=linestyle, linewidth=linewidth, label=label)
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.25)
        for ax in axes[-2:]:
            ax.set_xlabel("frame within block")
        handles, _ = axes[0].get_legend_handles_labels()
        train_note = "training block" if block in TRAIN_BLOCKS else split_for_block(block)
        fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.015))
        fig.suptitle(f"k12 TR->IR temperature reductions, block {block:02d} ({train_note})", y=1.045)
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        path = panel_dir / f"fig_temperature_block{block:02d}_{split_for_block(block)}.png"
        fig.savefig(path, dpi=190, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def write_spectra_panels(temporal_spectra: pd.DataFrame, spatial_sequence_spectra: pd.DataFrame) -> list[Path]:
    paths: list[Path] = []
    panel_dir = OUT / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    for block in range(18):
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
        for mode in MODES:
            label, color, linestyle, linewidth = MODE_STYLES[mode]
            tsub = temporal_spectra[(temporal_spectra["block"] == block) & (temporal_spectra["mode"] == mode)].sort_values("f_Hz")
            if not tsub.empty:
                s = tsub["S_T_mean_C2_per_Hz"].to_numpy(float)
                eps = max(float(np.nanmax(s)) * 1e-12, 1e-30)
                axes[0, 0].semilogy(tsub["f_Hz"], np.maximum(s, eps), color=color, linestyle=linestyle, linewidth=linewidth, label=label)
                df = np.mean(np.diff(tsub["f_Hz"])) if len(tsub) > 1 else 1.0
                p = np.maximum(s, 0.0) * df
                p = p / p.sum() if p.sum() > 0 else p
                axes[0, 1].plot(tsub["f_Hz"], p, color=color, linestyle=linestyle, linewidth=linewidth, label=label)

            ssub = spatial_sequence_spectra[
                (spatial_sequence_spectra["block"] == block) & (spatial_sequence_spectra["mode"] == mode)
            ].sort_values("k_spatial")
            if not ssub.empty:
                e = ssub["E_T_k_sequence_C2"].to_numpy(float)
                eps = max(float(np.nanmax(e)) * 1e-12, 1e-30)
                axes[1, 0].semilogy(ssub["k_spatial"], np.maximum(e, eps), color=color, linestyle=linestyle, linewidth=linewidth, label=label)
                axes[1, 1].plot(ssub["k_spatial"], ssub["eta_T_k_sequence"], color=color, linestyle=linestyle, linewidth=linewidth, label=label)

        axes[0, 0].set_title(r"temporal PSD $S_{\langle T\rangle}(f)$")
        axes[0, 0].set_xlabel("frequency [Hz]")
        axes[0, 0].set_ylabel(r"$^\circ$C$^2$/Hz")
        axes[0, 1].set_title(r"temporal normalized PSD")
        axes[0, 1].set_xlabel("frequency [Hz]")
        axes[0, 1].set_ylabel(r"$p_T(f)$")
        axes[1, 0].set_title(r"spatial spectrum $E_T(k)$")
        axes[1, 0].set_xlabel("spatial frequency [cycles/pixel]")
        axes[1, 0].set_ylabel(r"$^\circ$C$^2$")
        axes[1, 1].set_title(r"spatial normalized spectrum $\eta_T(k)$")
        axes[1, 1].set_xlabel("spatial frequency [cycles/pixel]")
        axes[1, 1].set_ylabel(r"$\eta_T(k)$")
        for ax in axes.ravel():
            ax.grid(True, alpha=0.25)
        handles, _ = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.015))
        fig.suptitle(f"k12 TR->IR temperature spectra, block {block:02d} ({split_for_block(block)}), seed frame excluded", y=1.045)
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        path = panel_dir / f"fig_temperature_spectra_block{block:02d}_{split_for_block(block)}.png"
        fig.savefig(path, dpi=190, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def write_pdf(paths: list[Path]) -> Path:
    pdf_path = OUT / "temperature_temporal_spatial_reduction_report.pdf"
    with PdfPages(pdf_path) as pdf:
        for path in paths:
            image = plt.imread(path)
            height, width = image.shape[:2]
            fig_w = 11.0
            fig_h = max(5.0, fig_w * height / width)
            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            ax.imshow(image)
            ax.axis("off")
            fig.tight_layout(pad=0)
            pdf.savefig(fig)
            plt.close(fig)
    return pdf_path


def write_readme(outputs: dict[str, pd.DataFrame], figure_paths: list[Path], pdf_path: Path) -> None:
    summary = outputs["frame_metrics"].groupby("mode", as_index=False).agg(
        T_mean_C=("T_mean_C", "mean"),
        T_std_spatial_C=("T_std_spatial_C", "mean"),
        E_T_spatial_total_frame_C2=("E_T_spatial_total_frame_C2", "mean"),
        hot_fraction_ge_120C=("hot_fraction_ge_120C", "mean"),
    )
    lines = ["| mode | mean T [C] | mean spatial std [C] | mean spatial energy [C^2] | mean hot fraction >=120C |", "|---|---:|---:|---:|---:|"]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['mode']} | {row['T_mean_C']:.4f} | {row['T_std_spatial_C']:.4f} | "
            f"{row['E_T_spatial_total_frame_C2']:.6f} | {row['hot_fraction_ge_120C']:.4f} |"
        )
    fig_lines = "\n".join(f"- `{path.relative_to(OUT)}`" for path in figure_paths[:8])
    text = f"""# k12 TR->IR Temperature Temporal and Spatial Reduction

Temperature mapping:

```text
T_C(y,x,n) = {TEMP_LOW_C:g} + ({TEMP_HIGH_C:g} - {TEMP_LOW_C:g}) * I(y,x,n) / 255
```

where `I` is the grayscale IR output. Jet images are not used for metrics.

Temporal reduction:

```text
<T>[n] = mean_xy T(y,x,n)
<T>'[n] = <T>[n] - mean_n <T>[n]
S_<T>(f) = Welch PSD of <T>'[n]
E_T = integral S_<T>(f) df
```

Temporal PSD block metrics exclude frame 0 so that artificial all-liquid/all-vapor seed frames do not dominate the spectra. The frame-wise time plots still show frame 0.

Spatial reduction:

```text
q_T(y,x,n) = T(y,x,n) - mean_xy T(y,x,n)
E_T(k,n) = radial_sum_k |FFT2(q_T)|^2 / (N_x N_y)^2
eta_T(k,n) = E_T(k,n) / sum_k E_T(k,n)
```

Summary:

{chr(10).join(lines)}

Main report:

- `{pdf_path.relative_to(OUT)}`

Representative figures:

{fig_lines}
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not SOURCE_MANIFEST.exists():
        raise FileNotFoundError(f"Missing source manifest: {SOURCE_MANIFEST}")
    manifest = pd.read_csv(SOURCE_MANIFEST)
    stacks = load_all_stacks(manifest)
    outputs = analyze(stacks)

    csv_names = {
        "frame_metrics": "temperature_frame_metrics.csv",
        "frame_spectra": "temperature_spatial_frame_spectra.csv",
        "frame_distances": "temperature_frame_distances_vs_gt.csv",
        "temporal_metrics": "temperature_temporal_block_metrics_postseed.csv",
        "temporal_spectra": "temperature_temporal_spectra_postseed.csv",
        "temporal_distances": "temperature_temporal_distances_vs_gt_postseed.csv",
        "spatial_sequence_metrics": "temperature_spatial_sequence_metrics_postseed.csv",
        "spatial_sequence_spectra": "temperature_spatial_sequence_spectra_postseed.csv",
        "spatial_sequence_distances": "temperature_spatial_sequence_distances_vs_gt_postseed.csv",
    }
    for key, filename in csv_names.items():
        outputs[key].to_csv(OUT / filename, index=False)
        print(OUT / filename, flush=True)

    figure_paths = [
        write_temporal_all_blocks(outputs["frame_metrics"], outputs["frame_distances"]),
        write_temporal_block_metrics(outputs["temporal_metrics"], outputs["temporal_distances"]),
        write_spatial_all_blocks(outputs["frame_metrics"], outputs["frame_distances"]),
    ]
    figure_paths.extend(write_block_panels(outputs["frame_metrics"], outputs["frame_distances"]))
    figure_paths.extend(write_spectra_panels(outputs["temporal_spectra"], outputs["spatial_sequence_spectra"]))
    pdf_path = write_pdf(figure_paths)
    write_readme(outputs, figure_paths, pdf_path)
    print(pdf_path, flush=True)
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
