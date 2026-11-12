#!/usr/bin/env python3
from __future__ import annotations

from defense_paths import repo_path, data_path

from pathlib import Path
import csv
import math

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter
import numpy as np
from PIL import Image
from scipy import signal


ROOT = repo_path()
MATCHED_SEQ_ROOT = ROOT / "bubble_spectral_results" / "conditioning_mode_inference_png_sequences_matched_deeponet"
MATCHED_MANIFEST = MATCHED_SEQ_ROOT / "manifest.csv"
GT_ALPHA_CSV = (
    ROOT
    / "bubble_spectral_results"
    / "experimental_gt_departure_frequency_sensitivity_block01"
    / "experimental_gt_alpha_time_signal.csv"
)
OUT = ROOT / "ABLATION_STUDIES" / "fair_deeponet_alpha_psd_figures_1000postseed"

MODEL = "DeepONetMatched"
OUTPUT_MODEL_LABEL = "DeepONetMatched"
MODE_LABELS = {
    "GT": "Model | experiment-conditioned",
    "all_liquid": "Model | liquid-conditioned",
    "all_vapor": "Model | vapor-conditioned",
}
CURVE_ORDER = [
    "Experimental ground truth",
    "Model | experiment-conditioned",
    "Model | liquid-conditioned",
    "Model | vapor-conditioned",
]
COLORS = {
    "Experimental ground truth": "#000000",
    "Model | experiment-conditioned": "#0072B2",
    "Model | liquid-conditioned": "#009E73",
    "Model | vapor-conditioned": "#D55E00",
}
LINESTYLES = {
    "Experimental ground truth": "-",
    "Model | experiment-conditioned": (0, (5.5, 2.0)),
    "Model | liquid-conditioned": (0, (3.0, 1.4, 1.0, 1.4)),
    "Model | vapor-conditioned": (0, (1.0, 1.9)),
}
LINEWIDTHS = {
    "Experimental ground truth": 1.9,
    "Model | experiment-conditioned": 1.45,
    "Model | liquid-conditioned": 1.45,
    "Model | vapor-conditioned": 1.65,
}
MODES = ["GT", "all_liquid", "all_vapor"]
FPS = 1000.0
TIME_PLOT_FRAMES = 1000
PSD_FRAMES = 1000
LAST800_START_FRAME = 201
TIME_MS = np.arange(1, TIME_PLOT_FRAMES + 1, dtype=float)
TRAIN_BLOCKS = {0, 1, 2, 5, 6, 7, 10, 11, 12, 15, 16, 17}
VALIDATION_BLOCKS = {3, 8, 13}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12.5,
        "axes.labelsize": 16,
        "axes.linewidth": 1.0,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 10,
        "mathtext.fontset": "dejavusans",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
    }
)


from analysis.spectra.temporal.alpha_signal import alpha_from_png, full_window_hann_psd, integrate_psd




def load_gt_alpha_block01_postseed(count: int) -> np.ndarray:
    rows: list[float] = []
    with GT_ALPHA_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if 1 <= int(row["relative_frame"]) <= int(count):
                rows.append(float(row["alpha"]))
    if len(rows) != int(count):
        raise ValueError(f"Expected {count} GT alpha rows from {GT_ALPHA_CSV}, found {len(rows)}")
    return np.asarray(rows, dtype=float)


def load_prediction_alpha(mode: str, count: int) -> np.ndarray:
    values_by_frame: dict[int, float] = {}
    with MATCHED_MANIFEST.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["model"] != MODEL or row["mode"] != mode or row["frame_role"] != "inference":
                continue
            frame = int(row["relative_frame"])
            if 1 <= frame <= int(count):
                values_by_frame[frame] = float(row["alpha"])
    missing = [frame for frame in range(1, int(count) + 1) if frame not in values_by_frame]
    if missing:
        raise ValueError(f"Missing {len(missing)} alpha rows for {MODEL}/{mode}; first missing={missing[0]}")
    return np.asarray([values_by_frame[frame] for frame in range(1, int(count) + 1)], dtype=float)


def welch_alpha_psd(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return full_window_hann_psd(alpha, fs=FPS)





def top_n_peaks(
    f_hz: np.ndarray,
    s_alpha: np.ndarray,
    *,
    n: int = 3,
    f_min_exclusive: float = 0.0,
    f_max_inclusive: float = 100.0,
) -> list[tuple[float, float]]:
    mask = (f_hz > float(f_min_exclusive)) & (f_hz <= float(f_max_inclusive))
    f = np.asarray(f_hz[mask], dtype=float)
    s = np.asarray(s_alpha[mask], dtype=float)
    if len(f) == 0:
        return [(math.nan, math.nan)] * n
    order = np.argsort(s)[::-1]
    peaks = [(float(f[idx]), float(s[idx])) for idx in order[:n]]
    while len(peaks) < n:
        peaks.append((math.nan, math.nan))
    return peaks


def save_alpha_plot(curves: dict[str, np.ndarray]) -> Path:
    fig, (ax_top, ax) = plt.subplots(
        2,
        1,
        figsize=(7.6, 4.6),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1, 5], "hspace": 0.04},
    )
    for label in CURVE_ORDER:
        kwargs = {
            "label": label,
            "color": COLORS[label],
            "linestyle": LINESTYLES[label],
            "linewidth": LINEWIDTHS[label],
            "solid_capstyle": "round",
            "dash_capstyle": "round",
        }
        ax.plot(TIME_MS, curves[label], **kwargs)
        ax_top.plot(TIME_MS, curves[label], **kwargs)
    ax.set_xlim(0, TIME_PLOT_FRAMES)
    ax.set_ylim(0.0, 0.35)
    ax_top.set_ylim(0.95, 1.0)
    ax_top.spines["bottom"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax_top.tick_params(labeltop=False, bottom=False)
    ax.tick_params(top=False)

    d = 0.012
    kwargs = dict(transform=ax_top.transAxes, color="#2f3437", clip_on=False, linewidth=1.2)
    ax_top.plot((-d, +d), (-d, +d), **kwargs)
    ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs)
    kwargs.update(transform=ax.transAxes)
    ax.plot((-d, +d), (1 - d, 1 + d), **kwargs)
    ax.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)

    ax.set_xlabel(r"Time ($t$) [ms]")
    fig.supylabel(r"Void fraction ($\alpha[n]$) [-]")
    for axis in (ax, ax_top):
        axis.set_facecolor("white")
        axis.grid(True, which="major", color="#e5e5e5", linewidth=0.45, alpha=0.85)
        axis.grid(False, which="minor")
        axis.xaxis.set_minor_locator(AutoMinorLocator(2))
        axis.yaxis.set_minor_locator(AutoMinorLocator(2))
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(0.95)
        axis.tick_params(which="major", color="black", labelcolor="black", width=0.85, length=4.5, top=True, right=True)
        axis.tick_params(which="minor", color="black", width=0.65, length=2.5, top=True, right=True)
    ax_top.spines["bottom"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False)
    ax.tick_params(axis="x", which="both", top=False)
    ax_top.legend(
        frameon=False,
        ncols=2,
        loc="upper right",
        borderpad=0.45,
        handlelength=2.3,
        columnspacing=1.2,
    )
    path = OUT / f"block01_{OUTPUT_MODEL_LABEL}_alpha_time_ms.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def save_psd_plot(spectra: dict[str, tuple[np.ndarray, np.ndarray]]) -> Path:
    fig, ax = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    for label in CURVE_ORDER:
        f_hz, s_alpha = spectra[label]
        ax.plot(
            f_hz,
            s_alpha,
            label=label,
            color=COLORS[label],
            linestyle=LINESTYLES[label],
            linewidth=LINEWIDTHS[label],
            solid_capstyle="round",
            dash_capstyle="round",
        )
    ax.set_xlim(0.0, 100.0)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 1e-3)
    ax.set_xlabel(r"Frequency ($f_k$) [Hz]")
    ax.set_ylabel(r"Spectral density ($S_\alpha(f_k)$) [Hz$^{-1}$]")
    ax.set_facecolor("white")
    ax.grid(True, which="major", color="#e5e5e5", linewidth=0.45, alpha=0.85)
    ax.grid(False, which="minor")
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.95)
    ax.tick_params(which="major", color="black", labelcolor="black", width=0.85, length=4.5, top=True, right=True)
    ax.tick_params(which="minor", color="black", width=0.65, length=2.5, top=True, right=True)
    ax.legend(
        frameon=False,
        ncols=2,
        loc="upper right",
        borderpad=0.45,
        handlelength=2.3,
        columnspacing=1.2,
    )
    path = OUT / f"block01_{OUTPUT_MODEL_LABEL}_S_alpha_psd.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gt_alpha_time = load_gt_alpha_block01_postseed(TIME_PLOT_FRAMES)
    gt_alpha_psd = load_gt_alpha_block01_postseed(PSD_FRAMES)

    time_curves = {"Experimental ground truth": gt_alpha_time}
    psd_curves = {"Experimental ground truth": gt_alpha_psd}
    for mode in MODES:
        time_curves[MODE_LABELS[mode]] = load_prediction_alpha(mode, TIME_PLOT_FRAMES)
        psd_curves[MODE_LABELS[mode]] = load_prediction_alpha(mode, PSD_FRAMES)

    spectra: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    summary_rows: list[dict[str, object]] = []
    peak_rows: list[dict[str, object]] = []
    peak_gt15_rows: list[dict[str, object]] = []
    last800_rows: list[dict[str, object]] = []
    peak_gt15_last800_rows: list[dict[str, object]] = []

    for label, alpha in psd_curves.items():
        f_hz, s_alpha = welch_alpha_psd(alpha)
        spectra[label] = (f_hz, s_alpha)
        summary_rows.append(
            {
                "model": OUTPUT_MODEL_LABEL,
                "curve": label,
                "block": 1,
                "frames_used": len(alpha),
                "first_included_frame": 1,
                "last_included_frame": PSD_FRAMES,
                "time_start_ms": 1,
                "time_end_ms": PSD_FRAMES,
                "frame_0_excluded": True,
                "alpha_bar": float(np.mean(alpha)),
                "alpha_variance": float(np.mean((alpha - np.mean(alpha)) ** 2)),
                "E_alpha": integrate_psd(f_hz, s_alpha),
                "f_alpha_peak_Hz": float(f_hz[1 + int(np.argmax(s_alpha[1:]))]) if len(f_hz) > 1 else math.nan,
            }
        )
        for rank, (f_peak, s_peak) in enumerate(top_n_peaks(f_hz, s_alpha), start=1):
            peak_rows.append(
                {
                    "model": OUTPUT_MODEL_LABEL,
                    "legend": label,
                    "rank": rank,
                    "f_Hz": f_peak,
                    "S_alpha": s_peak,
                    "frames_used": len(alpha),
                    "frame_0_excluded": True,
                    "frequency_range_Hz": "0-100",
                    "dc_excluded_from_peak_pick": True,
                }
            )
        for rank, (f_peak, s_peak) in enumerate(top_n_peaks(f_hz, s_alpha, f_min_exclusive=15.0), start=1):
            peak_gt15_rows.append(
                {
                    "model": OUTPUT_MODEL_LABEL,
                    "legend": label,
                    "rank": rank,
                    "f_Hz": f_peak,
                    "S_alpha": s_peak,
                    "frames_used": len(alpha),
                    "frame_0_excluded": True,
                    "frequency_min_exclusive_Hz": 15.0,
                    "frequency_max_inclusive_Hz": 100.0,
                }
            )

        alpha_last800 = np.asarray(alpha[LAST800_START_FRAME - 1 : PSD_FRAMES], dtype=float)
        last800_rows.append(
            {
                "model": OUTPUT_MODEL_LABEL,
                "curve": label,
                "relative_frame_start": LAST800_START_FRAME,
                "relative_frame_end": PSD_FRAMES,
                "frames_used": len(alpha_last800),
                "frame_0_excluded": True,
                "alpha_mean_last800": float(np.mean(alpha_last800)),
                "alpha_std_last800": float(np.std(alpha_last800)),
                "alpha_min_last800": float(np.min(alpha_last800)),
                "alpha_max_last800": float(np.max(alpha_last800)),
            }
        )
        f_last800, s_last800 = welch_alpha_psd(alpha_last800)
        for rank, (f_peak, s_peak) in enumerate(top_n_peaks(f_last800, s_last800, f_min_exclusive=15.0), start=1):
            peak_gt15_last800_rows.append(
                {
                    "model": OUTPUT_MODEL_LABEL,
                    "legend": label,
                    "rank": rank,
                    "f_Hz": f_peak,
                    "S_alpha": s_peak,
                    "relative_frame_start": LAST800_START_FRAME,
                    "relative_frame_end": PSD_FRAMES,
                    "frames_used": len(alpha_last800),
                    "frame_0_excluded": True,
                    "frequency_min_exclusive_Hz": 15.0,
                    "frequency_max_inclusive_Hz": 100.0,
                }
            )

    alpha_path = save_alpha_plot(time_curves)
    psd_path = save_psd_plot(spectra)

    figure_rows = [
        {"model": OUTPUT_MODEL_LABEL, "figure": "alpha_time", "path": str(alpha_path)},
        {"model": OUTPUT_MODEL_LABEL, "figure": "S_alpha_psd", "path": str(psd_path)},
    ]
    write_csv(OUT / "block01_alpha_bar_E_alpha_summary.csv", summary_rows)
    write_csv(OUT / "alpha_average_last800_frames.csv", last800_rows)
    write_csv(OUT / "top3_psd_peaks_by_model_legend.csv", peak_rows)
    write_csv(OUT / "top3_psd_peaks_gt15Hz_by_model_legend.csv", peak_gt15_rows)
    write_csv(OUT / "top3_psd_peaks_gt15Hz_last800_by_model_legend.csv", peak_gt15_last800_rows)
    write_csv(OUT / "figure_manifest.csv", figure_rows)
    (OUT / "README.md").write_text(
        "\n".join(
            [
                "# Fair DeepONet Block-01 Alpha/PSD Figures",
                "",
                "Regenerated for the parameter-matched DeepONet final sequence.",
                "Style, axes, sampling rate, and post-seed frame rule match the prior block01_conditioning_alpha_psd_figures_1000postseed artifacts.",
                "",
                "- Alpha time axis: frames 1..1000, interpreted as 1..1000 ms.",
                "- PSD: Welch Hann over 1000 post-seed frames, fs = 1000 Hz.",
                "- PSD plot axes: 0..100 Hz, 1e-9..1e-3.",
                "- Peak CSVs exclude DC and report frequencies in Hz.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    for path in [
        alpha_path,
        psd_path,
        OUT / "block01_alpha_bar_E_alpha_summary.csv",
        OUT / "top3_psd_peaks_by_model_legend.csv",
        OUT / "top3_psd_peaks_gt15Hz_by_model_legend.csv",
        OUT / "top3_psd_peaks_gt15Hz_last800_by_model_legend.csv",
    ]:
        print(path)


if __name__ == "__main__":
    main()
