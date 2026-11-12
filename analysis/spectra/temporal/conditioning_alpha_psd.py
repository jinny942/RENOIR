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
SEQ_ROOT = ROOT / "bubble_spectral_results" / "conditioning_mode_inference_png_sequences"
GT_ROOT = ROOT / "bubble_spectral_results" / "k12_tr_to_ir_translation" / "TR_inputs"
OUT = ROOT / "bubble_spectral_results" / "block01_conditioning_alpha_psd_figures_1000postseed"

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
MODELS = ["K12", "FNO", "DeepONet"]
MODES = ["GT", "all_liquid", "all_vapor"]
FPS = 1000.0
TIME_PLOT_FRAMES = 1000
PSD_FRAMES = 1000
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


def load_gt_alpha_block01_postseed(count: int) -> np.ndarray:
    return np.asarray(
        [alpha_from_png(gt_path_for_global_frame(global_frame)) for global_frame in range(101, 101 + int(count))],
        dtype=float,
    )


def load_prediction_alpha(model: str, mode: str, count: int) -> np.ndarray:
    return np.asarray(
        [alpha_from_png(SEQ_ROOT / model / mode / f"frame_{idx:06d}.png") for idx in range(1, int(count) + 1)],
        dtype=float,
    )


def welch_alpha_psd(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return full_window_hann_psd(alpha, fs=FPS)





def save_alpha_plot(model: str, curves: dict[str, np.ndarray]) -> Path:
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
    legend = ax_top.legend(
        frameon=False,
        ncols=2,
        loc="upper right",
        borderpad=0.45,
        handlelength=2.3,
        columnspacing=1.2,
    )
    path = OUT / f"block01_{model}_alpha_time_ms.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def save_psd_plot(model: str, spectra: dict[str, tuple[np.ndarray, np.ndarray]]) -> Path:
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
    legend = ax.legend(
        frameon=False,
        ncols=2,
        loc="upper right",
        borderpad=0.45,
        handlelength=2.3,
        columnspacing=1.2,
    )
    path = OUT / f"block01_{model}_S_alpha_psd.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gt_alpha_time = load_gt_alpha_block01_postseed(TIME_PLOT_FRAMES)
    gt_alpha_psd = load_gt_alpha_block01_postseed(PSD_FRAMES)
    rows: list[dict[str, object]] = []
    figure_rows: list[dict[str, object]] = []

    for model in MODELS:
        time_curves = {"Experimental ground truth": gt_alpha_time}
        psd_curves = {"Experimental ground truth": gt_alpha_psd}
        for mode in MODES:
            time_curves[MODE_LABELS[mode]] = load_prediction_alpha(model, mode, TIME_PLOT_FRAMES)
            psd_curves[MODE_LABELS[mode]] = load_prediction_alpha(model, mode, PSD_FRAMES)

        spectra: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for label, alpha in psd_curves.items():
            f_hz, s_alpha = welch_alpha_psd(alpha)
            spectra[label] = (f_hz, s_alpha)
            rows.append(
                {
                    "model": model,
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

        alpha_path = save_alpha_plot(model, time_curves)
        psd_path = save_psd_plot(model, spectra)
        figure_rows.append({"model": model, "figure": "alpha_time", "path": str(alpha_path)})
        figure_rows.append({"model": model, "figure": "S_alpha_psd", "path": str(psd_path)})

    summary_path = OUT / "block01_alpha_bar_E_alpha_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    figure_manifest = OUT / "figure_manifest.csv"
    with figure_manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "figure", "path"])
        writer.writeheader()
        writer.writerows(figure_rows)

    print(summary_path)
    print(figure_manifest)


if __name__ == "__main__":
    main()
