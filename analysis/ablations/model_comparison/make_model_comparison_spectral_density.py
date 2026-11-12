#!/usr/bin/env python3
"""Regenerate reference model-comparison alpha spectral-density figures."""

from __future__ import annotations

from defense_paths import repo_path, data_path

import csv
import json
import math
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter
from PIL import Image
from scipy import signal


ROOT = repo_path()
OUT = ROOT / 'analysis/ablations/model_comparison'
RAW_SEQUENCE_ROOTS = {
    "K12": ROOT / "bubble_spectral_results/conditioning_mode_inference_png_sequences/K12",
    "FNO": ROOT / "bubble_spectral_results/conditioning_mode_inference_png_sequences/FNO",
    "DeepONetMatched": (
        ROOT
        / "bubble_spectral_results/conditioning_mode_inference_png_sequences_matched_deeponet/DeepONetMatched"
    ),
}
SOURCE_GT_ROOT = (
    ROOT
    / 'src/renoir/runs/bubblefinder/canonical_exact_tau_sweep_20260504/prepared_decontaminated_fixed127/case_input/binary_vapor_white'
)

START_ORDINAL = 100
PSD_START_AFTER_MS = 200
PSD_END_MS = 1000
LAST800_TIMES_MS = list(range(PSD_START_AFTER_MS + 1, PSD_END_MS + 1))
FULL_1HZ_TIMES_MS = list(range(1, PSD_END_MS + 1))
FS_HZ = 1000.0
PSD_XMAX_HZ = 100.0
PSD_WIDE_XMAX_HZ = FS_HZ / 2.0
PSD_DISPLAY_FLOOR = 1e-9
MODELS = ["K12", "FNO", "DeepONetMatched"]
CONDITIONS = {
    "GT": "exp-condition",
    "all_vapor": "vap-condition",
    "all_liquid": "liq-condition",
}

SERIES_STYLE = {
    "Experimental sequence": {
        "color": "#4A4A4A",
        "linestyle": (0, (5.0, 2.2)),
        "linewidth": 4.0,
    },
    "Model | exp-condition": {
        "color": "#00B050",
        "linestyle": "-",
        "linewidth": 3.8,
    },
    "Model | vap-condition": {
        "color": "#FF9D00",
        "linestyle": "-",
        "linewidth": 3.8,
    },
    "Model | liq-condition": {
        "color": "#238BFF",
        "linestyle": "-",
        "linewidth": 3.8,
    },
}
LEGEND_ORDER = [
    "Experimental sequence",
    "Model | exp-condition",
    "Model | vap-condition",
    "Model | liq-condition",
]


@lru_cache(maxsize=None)
def vapor_fraction_from_model_png(path: Path) -> float:
    """Model sequences render vapor/bubbles black on white background."""
    arr = np.asarray(Image.open(path).convert("L"))
    return float(np.mean(arr < 128))


@lru_cache(maxsize=None)
def vapor_fraction_from_source_gt(path: Path) -> float:
    """Prepared reference source masks are named binary_vapor_white."""
    arr = np.asarray(Image.open(path).convert("L"))
    return float(np.mean(arr > 128))


def source_gt_path(time_ms: int) -> Path:
    return SOURCE_GT_ROOT / f"{START_ORDINAL + time_ms:05d}.png"


def raw_model_frame_path(model: str, mode: str, time_ms: int) -> Path:
    return RAW_SEQUENCE_ROOTS[model] / mode / f"frame_{time_ms:06d}.png"


def load_experimental_alpha(times_ms: list[int]) -> np.ndarray:
    return np.asarray(
        [vapor_fraction_from_source_gt(source_gt_path(time_ms)) for time_ms in times_ms],
        dtype=np.float64,
    )


def load_model_alpha(model: str, mode: str, times_ms: list[int]) -> np.ndarray:
    return np.asarray(
        [vapor_fraction_from_model_png(raw_model_frame_path(model, mode, time_ms)) for time_ms in times_ms],
        dtype=np.float64,
    )


def welch_alpha_psd(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nperseg = len(alpha)
    return signal.welch(
        np.asarray(alpha, dtype=np.float64),
        fs=FS_HZ,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )


def integrate_psd(f_hz: np.ndarray, s_alpha: np.ndarray) -> float:
    if len(f_hz) < 2:
        return 0.0
    return float(np.trapz(s_alpha, f_hz))


def top_n_peaks(
    f_hz: np.ndarray,
    s_alpha: np.ndarray,
    *,
    n: int = 3,
    f_min_exclusive: float = 15.0,
    f_max_inclusive: float = PSD_XMAX_HZ,
) -> list[tuple[float, float]]:
    mask = (f_hz > float(f_min_exclusive)) & (f_hz <= float(f_max_inclusive))
    f = np.asarray(f_hz[mask], dtype=np.float64)
    s = np.asarray(s_alpha[mask], dtype=np.float64)
    if len(f) == 0 or np.all(s <= 0):
        return [(math.nan, math.nan)] * n
    order = np.argsort(s)[::-1]
    peaks = [(float(f[idx]), float(s[idx])) for idx in order[:n]]
    while len(peaks) < n:
        peaks.append((math.nan, math.nan))
    return peaks


def collect_alpha_curves(times_ms: list[int]) -> dict[str, dict[str, np.ndarray]]:
    experimental_alpha = load_experimental_alpha(times_ms)
    curves: dict[str, dict[str, np.ndarray]] = {}
    for model in MODELS:
        model_curves = {"Experimental sequence": experimental_alpha}
        for mode, condition_label in CONDITIONS.items():
            model_curves[f"Model | {condition_label}"] = load_model_alpha(model, mode, times_ms)
        curves[model] = model_curves
    return curves


def collect_spectra(
    alpha_curves: dict[str, dict[str, np.ndarray]]
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    spectra: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for model, curves in alpha_curves.items():
        spectra[model] = {}
        for label, alpha in curves.items():
            spectra[model][label] = welch_alpha_psd(alpha)
    return spectra


def style_axes(ax: plt.Axes, *, x_max_hz: float) -> None:
    ax.set_xlim(0.0, x_max_hz)
    ax.set_yscale("log")
    ax.set_ylim(8e-10, 1e-3)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="#E6E6E6", linewidth=1.0, alpha=0.82, zorder=0)
    ax.grid(False, which="minor")
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        top=True,
        right=True,
        labeltop=False,
        labelright=False,
        length=8,
        width=1.7,
        labelsize=22,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        top=True,
        right=True,
        length=4.5,
        width=1.25,
    )
    for spine in ax.spines.values():
        spine.set_linewidth(1.9)


def make_model_figure(
    model: str,
    spectra: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    *,
    x_max_hz: float = PSD_XMAX_HZ,
    figsize: tuple[float, float] = (11.4, 8.8),
    left_margin: float = 0.18,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.default": "it",
            "axes.unicode_minus": False,
        }
    )

    fig, ax = plt.subplots(figsize=figsize, dpi=260)
    fig.subplots_adjust(left=left_margin, right=0.985, bottom=0.15, top=0.92)

    handles_by_label: dict[str, object] = {}
    for label in LEGEND_ORDER:
        f_hz, s_alpha = spectra[label]
        style = SERIES_STYLE[label]
        (line,) = ax.plot(
            f_hz,
            np.maximum(s_alpha, PSD_DISPLAY_FLOOR),
            label=label,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            solid_capstyle="round",
            dash_capstyle="round",
            zorder=3,
        )
        handles_by_label[label] = line

    style_axes(ax, x_max_hz=x_max_hz)
    ax.set_xlabel(r"Frequency ($f$) [Hz]", fontsize=34, labelpad=12)
    ax.set_ylabel(r"Spectral Density ($S_\alpha$) [Hz$^{-1}$]", fontsize=34, labelpad=16)

    fig.legend(
        [handles_by_label[label] for label in LEGEND_ORDER],
        LEGEND_ORDER,
        loc="upper right",
        bbox_to_anchor=(0.982, 0.925),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CFCFCF",
        framealpha=0.95,
        fontsize=19,
        handlelength=1.9,
        columnspacing=0.95,
        handletextpad=0.5,
        borderpad=0.35,
        labelspacing=0.28,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_spectral_rows(
    spectra: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    *,
    times_ms: list[int],
    time_window_label: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model in MODELS:
        for label in LEGEND_ORDER:
            f_hz, s_alpha = spectra[model][label]
            for f_value, s_value in zip(f_hz, s_alpha):
                rows.append(
                    {
                        "model": model,
                        "series": label,
                        "time_window_label": time_window_label,
                        "first_included_time_ms": times_ms[0],
                        "last_included_time_ms": times_ms[-1],
                        "samples_used": len(times_ms),
                        "sampling_frequency_Hz": FS_HZ,
                        "welch_window": "hann",
                        "welch_nperseg": len(times_ms),
                        "welch_noverlap": len(times_ms) // 2,
                        "frequency_Hz": float(f_value),
                        "Spectral Density": float(s_value),
                        "spectral_density_column_units": "Hz^-1",
                    }
                )
    return rows


def build_summary_rows(
    alpha_curves: dict[str, dict[str, np.ndarray]],
    spectra: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    *,
    times_ms: list[int],
    time_window_label: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model in MODELS:
        for label in LEGEND_ORDER:
            alpha = alpha_curves[model][label]
            f_hz, s_alpha = spectra[model][label]
            if len(f_hz) > 1 and not np.all(s_alpha[1:] <= 0):
                peak_frequency = float(f_hz[1 + int(np.argmax(s_alpha[1:]))])
            else:
                peak_frequency = math.nan
            rows.append(
                {
                    "model": model,
                    "series": label,
                    "time_window_label": time_window_label,
                    "first_included_time_ms": times_ms[0],
                    "last_included_time_ms": times_ms[-1],
                    "samples_used": len(alpha),
                    "alpha_mean": float(np.mean(alpha)),
                    "alpha_std": float(np.std(alpha)),
                    "alpha_variance": float(np.mean((alpha - np.mean(alpha)) ** 2)),
                    "integrated_spectral_density_E_alpha": integrate_psd(f_hz, s_alpha),
                    "peak_frequency_Hz_excluding_DC": peak_frequency,
                }
            )
    return rows


def build_peak_rows(
    spectra: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    *,
    times_ms: list[int],
    time_window_label: str,
    frequency_max_inclusive_hz: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model in MODELS:
        for label in LEGEND_ORDER:
            f_hz, s_alpha = spectra[model][label]
            for rank, (f_peak, s_peak) in enumerate(
                top_n_peaks(f_hz, s_alpha, f_max_inclusive=frequency_max_inclusive_hz),
                start=1,
            ):
                rows.append(
                    {
                        "model": model,
                        "series": label,
                        "rank": rank,
                        "frequency_Hz": f_peak,
                        "Spectral Density": s_peak,
                        "frequency_min_exclusive_Hz": 15.0,
                        "frequency_max_inclusive_Hz": frequency_max_inclusive_hz,
                        "time_window_label": time_window_label,
                        "samples_used": len(times_ms),
                    }
                )
    return rows


def generate_window(
    *,
    times_ms: list[int],
    time_window_label: str,
    file_suffix: str,
    requested_window: str,
    exact_samples: str,
) -> dict[str, object]:
    alpha_curves = collect_alpha_curves(times_ms)
    spectra = collect_spectra(alpha_curves)

    figure_paths = {
        model: OUT / f"reference_{model}_spectral_density_{file_suffix}.png"
        for model in MODELS
    }
    for model, path in figure_paths.items():
        make_model_figure(model, spectra[model], path)

    wide_figure_paths = {
        model: OUT / f"reference_{model}_spectral_density_{file_suffix}_0to500Hz_wide.png"
        for model in MODELS
    }
    for model, path in wide_figure_paths.items():
        make_model_figure(
            model,
            spectra[model],
            path,
            x_max_hz=PSD_WIDE_XMAX_HZ,
            figsize=(18.0, 8.8),
            left_margin=0.115,
        )

    spectral_csv = OUT / f"reference_k12_fno_deeponet_spectral_density_{file_suffix}.csv"
    summary_csv = OUT / f"reference_k12_fno_deeponet_spectral_density_{file_suffix}_summary.csv"
    peaks_csv = OUT / f"reference_k12_fno_deeponet_spectral_density_{file_suffix}_top3_peaks_gt15Hz.csv"
    wide_peaks_csv = OUT / f"reference_k12_fno_deeponet_spectral_density_{file_suffix}_top3_peaks_gt15Hz_0to500Hz.csv"
    metadata_path = OUT / f"reference_k12_fno_deeponet_spectral_density_{file_suffix}_metadata.json"

    write_csv(
        build_spectral_rows(spectra, times_ms=times_ms, time_window_label=time_window_label),
        spectral_csv,
    )
    write_csv(
        build_summary_rows(
            alpha_curves,
            spectra,
            times_ms=times_ms,
            time_window_label=time_window_label,
        ),
        summary_csv,
    )
    write_csv(
        build_peak_rows(
            spectra,
            times_ms=times_ms,
            time_window_label=time_window_label,
            frequency_max_inclusive_hz=PSD_XMAX_HZ,
        ),
        peaks_csv,
    )
    write_csv(
        build_peak_rows(
            spectra,
            times_ms=times_ms,
            time_window_label=time_window_label,
            frequency_max_inclusive_hz=PSD_WIDE_XMAX_HZ,
        ),
        wide_peaks_csv,
    )

    metadata = {
        "figures": {model: str(path) for model, path in figure_paths.items()},
        "wide_0to500Hz_figures": {model: str(path) for model, path in wide_figure_paths.items()},
        "spectral_density_csv": str(spectral_csv),
        "summary_csv": str(summary_csv),
        "top3_peaks_gt15Hz_csv": str(peaks_csv),
        "top3_peaks_gt15Hz_0to500Hz_csv": str(wide_peaks_csv),
        "raw_sequence_roots": {model: str(path) for model, path in RAW_SEQUENCE_ROOTS.items()},
        "source_gt_root": str(SOURCE_GT_ROOT),
        "start_ordinal": START_ORDINAL,
        "sampling": {
            "frame_step_ms": 1,
            "sampling_frequency_Hz": FS_HZ,
            "requested_window": requested_window,
            "exact_samples": exact_samples,
            "samples_used": len(times_ms),
            "frequency_spacing_Hz": FS_HZ / len(times_ms),
        },
        "psd_method": {
            "quantity": "Spectral Density of void fraction alpha(t)",
            "estimator": "scipy.signal.welch",
            "window": "hann",
            "nperseg": len(times_ms),
            "noverlap": len(times_ms) // 2,
            "detrend": "constant",
            "scaling": "density",
            "onesided": True,
            "figure_frequency_range_Hz": [0.0, PSD_XMAX_HZ],
            "wide_figure_frequency_range_Hz": [0.0, PSD_WIDE_XMAX_HZ],
            "figure_y_range": [8e-10, 1e-3],
            "figure_display_floor_for_log_zero": PSD_DISPLAY_FLOOR,
            "display_floor_note": "Only the plotted PNG floors zero/near-zero spectra for log-axis visibility; CSV values preserve the computed Spectral Density.",
        },
        "void_fraction_definition": {
            "experimental_sequence": "alpha(t)=mean(source_gt_pixel > 128); source masks are binary_vapor_white",
            "model_outputs": "alpha(t)=mean(raw_model_frame_pixel < 128); rendered model frames use black vapor on white liquid",
        },
        "legend_order": LEGEND_ORDER,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    generated = {
        "post200ms_last800_1ms": generate_window(
            times_ms=LAST800_TIMES_MS,
            time_window_label="post-200ms_last800",
            file_suffix="post200ms_last800_1ms",
            requested_window="200-1000 ms post-transient / last 800 frames",
            exact_samples="201-1000 ms inclusive",
        ),
        "full_0to1000ms_1hz": generate_window(
            times_ms=FULL_1HZ_TIMES_MS,
            time_window_label="full_0to1000ms_1Hz",
            file_suffix="0to1000ms_1hz",
            requested_window="0-1000 ms full-window PSD with exact 1 Hz frequency bins",
            exact_samples="1-1000 ms inclusive; frame 0 is omitted so N=1000 and df=1 Hz",
        ),
    }
    print(json.dumps({"generated": generated}, indent=2))


if __name__ == "__main__":
    main()
