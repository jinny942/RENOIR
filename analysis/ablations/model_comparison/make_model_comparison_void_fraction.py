#!/usr/bin/env python3
"""Regenerate reference model-comparison void-fraction figure from canonical snapshots."""

from __future__ import annotations

from defense_paths import repo_path, data_path

import csv
import json
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = repo_path()
OUT = ROOT / 'analysis/ablations/model_comparison'
SNAPSHOT_ROOT = ROOT / "ABLATION_STUDIES/fair_conditioning_mode_clean_snapshots_0000_1000_every50ms"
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
TIMES_MS = list(range(0, 1001, 50))
RAW_TIMES_MS = list(range(0, 1001))
EXP_BAND_WINDOW_SAMPLES = 50
MODELS = ["K12", "FNO", "DeepONetMatched"]
CONDITIONS = {
    "GT": "exp-condition",
    "all_vapor": "vap-condition",
    "all_liquid": "liq-condition",
}
MODEL_LABELS = {
    "K12": "K12",
    "FNO": "FNO",
    "DeepONetMatched": "DeepONet matched",
}
EXP_MOVING_BAND_COLOR = "#00B050"
EXP_MOVING_BAND_ALPHA = 0.16
MODEL_SERIES_STYLE = {
    "Experimental sequence": {
        "color": "#4A4A4A",
        "marker": "o",
        "linestyle": (0, (5.0, 2.2)),
        "linewidth": 4.0,
        "markersize": 9.0,
    },
    "Model | exp-condition": {
        "color": "#00B050",
        "marker": "v",
        "linestyle": "-",
        "linewidth": 3.6,
        "markersize": 9.0,
    },
    "Model | vap-condition": {
        "color": "#FF9D00",
        "marker": "s",
        "linestyle": "-",
        "linewidth": 3.6,
        "markersize": 8.5,
    },
    "Model | liq-condition": {
        "color": "#238BFF",
        "marker": "d",
        "linestyle": "-",
        "linewidth": 3.6,
        "markersize": 11.5,
    },
    "K12": {
        "color": "#00B050",
        "marker": "v",
        "linestyle": "-",
        "linewidth": 3.6,
        "markersize": 9.0,
    },
    "FNO": {
        "color": "#FF9D00",
        "marker": "s",
        "linestyle": "-",
        "linewidth": 3.6,
        "markersize": 8.5,
    },
    "DeepONet matched": {
        "color": "#238BFF",
        "marker": "d",
        "linestyle": "-",
        "linewidth": 3.6,
        "markersize": 11.5,
    },
}


@lru_cache(maxsize=None)
def vapor_fraction_from_model_png(path: Path) -> float:
    """Model snapshots render vapor/bubbles black on white background."""
    arr = np.asarray(Image.open(path).convert("L"))
    return float(np.mean(arr < 128))


@lru_cache(maxsize=None)
def vapor_fraction_from_source_gt(path: Path) -> float:
    """Prepared reference source masks are named binary_vapor_white."""
    arr = np.asarray(Image.open(path).convert("L"))
    return float(np.mean(arr > 128))


def source_gt_path(time_ms: int) -> Path:
    return SOURCE_GT_ROOT / f"{START_ORDINAL + time_ms:05d}.png"


def model_snapshot_path(model: str, mode: str, time_ms: int) -> Path:
    return SNAPSHOT_ROOT / model / mode / f"{model}_{mode}_t{time_ms:04d}ms.png"


def raw_model_frame_path(model: str, mode: str, time_ms: int) -> Path:
    return RAW_SEQUENCE_ROOTS[model] / mode / f"frame_{time_ms:06d}.png"


def collect_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    for time_ms in TIMES_MS:
        path = source_gt_path(time_ms)
        rows.append(
            {
                "series_type": "experimental",
                "model": "Experimental sequence",
                "condition": "experimental",
                "condition_label": "Experimental sequence",
                "time_ms": time_ms,
                "source_frame": START_ORDINAL + time_ms,
                "void_fraction": vapor_fraction_from_source_gt(path),
                "source_png": str(path),
                "polarity": "source GT: vapor is white",
            }
        )

    for model in MODELS:
        for mode, condition_label in CONDITIONS.items():
            for time_ms in TIMES_MS:
                path = model_snapshot_path(model, mode, time_ms)
                rows.append(
                    {
                        "series_type": "model",
                        "model": model,
                        "condition": mode,
                        "condition_label": condition_label,
                        "time_ms": time_ms,
                        "source_frame": START_ORDINAL + time_ms,
                        "void_fraction": vapor_fraction_from_model_png(path),
                        "source_png": str(path),
                        "polarity": "model snapshot: vapor is black",
                    }
                )
    return rows


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def values_for(rows: list[dict[str, object]], label: str, condition: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    if label == "Experimental sequence":
        selected = [r for r in rows if r["series_type"] == "experimental"]
    else:
        selected = [
            r
            for r in rows
            if r["series_type"] == "model"
            and MODEL_LABELS[str(r["model"])] == label
            and r["condition_label"] == condition
        ]
    selected = sorted(selected, key=lambda r: int(r["time_ms"]))
    return (
        np.asarray([int(r["time_ms"]) for r in selected], dtype=np.float64),
        np.asarray([float(r["void_fraction"]) for r in selected], dtype=np.float64),
    )


def model_condition_values(
    rows: list[dict[str, object]], model: str, condition: str
) -> tuple[np.ndarray, np.ndarray]:
    selected = [
        r
        for r in rows
        if r["series_type"] == "model"
        and str(r["model"]) == model
        and str(r["condition_label"]) == condition
    ]
    selected = sorted(selected, key=lambda r: int(r["time_ms"]))
    return (
        np.asarray([int(r["time_ms"]) for r in selected], dtype=np.float64),
        np.asarray([float(r["void_fraction"]) for r in selected], dtype=np.float64),
    )


def centered_window_slice(index: int, count: int, window_size: int) -> tuple[int, int]:
    left = window_size // 2
    right = window_size - left
    return max(0, index - left), min(count, index + right)


def centered_window_minmax(values: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Local temporal envelope: min/max over a centered moving window."""
    lows = np.zeros_like(values, dtype=np.float64)
    highs = np.zeros_like(values, dtype=np.float64)
    for i in range(len(values)):
        lo, hi = centered_window_slice(i, len(values), window_size)
        lows[i] = float(np.min(values[lo:hi]))
        highs[i] = float(np.max(values[lo:hi]))
    return lows, highs


def exp_condition_moving_band_values(
    model: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs = np.asarray(RAW_TIMES_MS, dtype=np.float64)
    ys = np.asarray(
        [vapor_fraction_from_model_png(raw_model_frame_path(model, "GT", time_ms)) for time_ms in RAW_TIMES_MS],
        dtype=np.float64,
    )
    raw_lower, raw_upper = centered_window_minmax(ys, EXP_BAND_WINDOW_SAMPLES)

    # The plotted exp-condition curve is the straight line through 50 ms markers.
    # Include that interpolated curve in the bounds so the visible line is enclosed.
    marker_xs = np.asarray(TIMES_MS, dtype=np.float64)
    marker_ys = np.asarray(
        [vapor_fraction_from_model_png(raw_model_frame_path(model, "GT", time_ms)) for time_ms in TIMES_MS],
        dtype=np.float64,
    )
    plotted_line = np.interp(xs, marker_xs, marker_ys)
    lower = np.minimum(raw_lower, plotted_line)
    upper = np.maximum(raw_upper, plotted_line)
    return xs, ys, raw_lower, raw_upper, plotted_line, lower, upper


def collect_exp_condition_moving_band_rows() -> list[dict[str, object]]:
    band_rows: list[dict[str, object]] = []
    for model in MODELS:
        xs, ys, raw_lower, raw_upper, plotted_line, lower, upper = exp_condition_moving_band_values(model)
        for i, time_ms in enumerate(xs.astype(int).tolist()):
            lo, hi = centered_window_slice(i, len(ys), EXP_BAND_WINDOW_SAMPLES)
            window_times = ";".join(str(int(t)) for t in xs[lo:hi])
            band_rows.append(
                {
                    "model": model,
                    "time_ms": time_ms,
                    "condition": "exp-condition",
                    "window_samples": EXP_BAND_WINDOW_SAMPLES,
                    "void_fraction": float(ys[i]),
                    "moving_window_time_ms": window_times,
                    "moving_window_min": float(raw_lower[i]),
                    "moving_window_max": float(raw_upper[i]),
                    "plotted_50ms_line_interp": float(plotted_line[i]),
                    "enclosing_band_lower": float(lower[i]),
                    "enclosing_band_upper": float(upper[i]),
                    "enclosing_band_span": float(upper[i] - lower[i]),
                }
            )
    return band_rows


def style_axes(ax: plt.Axes, *, top: bool) -> None:
    ax.set_xlim(-20, 1020)
    ax.set_axisbelow(True)
    ax.grid(True, color="#E6E6E6", linewidth=1.0, alpha=0.82, zorder=0)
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
    ax.minorticks_on()
    for spine in ax.spines.values():
        spine.set_linewidth(1.9)
    if top:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(labelbottom=False, bottom=False)
    else:
        ax.spines["top"].set_visible(False)


def add_break_marks(ax_top: plt.Axes, ax_bottom: plt.Axes) -> None:
    kwargs_top = dict(transform=ax_top.transAxes, color="#303030", clip_on=False, linewidth=2.3)
    kwargs_bottom = dict(transform=ax_bottom.transAxes, color="#303030", clip_on=False, linewidth=2.3)
    d = 0.012
    for x in (-d, 1 - d):
        ax_top.plot((x, x + 2 * d), (-d, +d), **kwargs_top)
        ax_bottom.plot((x, x + 2 * d), (1 - d, 1 + d), **kwargs_bottom)


def plot_series(ax_top: plt.Axes, ax_bottom: plt.Axes, xs: np.ndarray, ys: np.ndarray, label: str) -> None:
    style = MODEL_SERIES_STYLE[label]
    for ax in (ax_top, ax_bottom):
        ax.plot(
            xs,
            ys,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            markersize=style["markersize"],
            markerfacecolor=style["color"],
            markeredgecolor="black",
            markeredgewidth=1.2,
            solid_capstyle="round",
            dash_capstyle="round",
            label=label,
            zorder=3,
        )


def plot_exp_condition_moving_band(
    ax_top: plt.Axes,
    ax_bottom: plt.Axes,
    xs: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> None:
    for ax in (ax_top, ax_bottom):
        ax.fill_between(
            xs,
            lower,
            upper,
            color=EXP_MOVING_BAND_COLOR,
            alpha=EXP_MOVING_BAND_ALPHA,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            xs,
            upper,
            color=EXP_MOVING_BAND_COLOR,
            alpha=0.24,
            linewidth=0.8,
            zorder=1.5,
        )
        ax.plot(
            xs,
            lower,
            color=EXP_MOVING_BAND_COLOR,
            alpha=0.24,
            linewidth=0.8,
            zorder=1.5,
        )


def make_figure(rows: list[dict[str, object]], out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.default": "it",
            "axes.unicode_minus": False,
        }
    )

    fig = plt.figure(figsize=(18.0, 9.8), dpi=260)
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.0, 4.4],
        hspace=0.055,
        wspace=0.115,
        left=0.086,
        right=0.988,
        bottom=0.135,
        top=0.80,
    )

    handles_by_label: dict[str, object] = {}
    for col, condition_label in enumerate(CONDITIONS.values()):
        ax_top = fig.add_subplot(gs[0, col])
        ax_bottom = fig.add_subplot(gs[1, col], sharex=ax_top)

        ax_top.set_ylim(0.95, 1.02)
        ax_bottom.set_ylim(-0.015, 0.35)
        ax_top.set_yticks([0.95, 1.00])
        ax_bottom.set_yticks([0.00, 0.10, 0.20, 0.30, 0.35])
        ax_bottom.set_xticks([0, 200, 400, 600, 800, 1000])

        if col > 0:
            ax_top.tick_params(labelleft=False)
            ax_bottom.tick_params(labelleft=False)

        exp_x, exp_y = values_for(rows, "Experimental sequence")
        plot_series(ax_top, ax_bottom, exp_x, exp_y, "Experimental sequence")

        for label in ("K12", "FNO", "DeepONet matched"):
            xs, ys = values_for(rows, label, condition_label)
            plot_series(ax_top, ax_bottom, xs, ys, label)

        style_axes(ax_top, top=True)
        style_axes(ax_bottom, top=False)
        add_break_marks(ax_top, ax_bottom)

        ax_top.text(
            0.5,
            0.60,
            condition_label,
            transform=ax_top.transAxes,
            ha="center",
            va="center",
            fontsize=24,
            fontweight="bold",
        )

        if col == 0:
            ax_bottom.set_ylabel(r"Void fraction ($\alpha$) [-]", fontsize=34, labelpad=16)
        ax_bottom.set_xlabel(r"Time ($t$) [ms]", fontsize=34, labelpad=12)

        handles, labels = ax_bottom.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            handles_by_label[label] = handle

    legend_order = ["Experimental sequence", "K12", "FNO", "DeepONet matched"]
    fig.legend(
        [handles_by_label[label] for label in legend_order],
        legend_order,
        loc="upper right",
        bbox_to_anchor=(0.982, 0.986),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CFCFCF",
        framealpha=0.95,
        fontsize=26,
        handlelength=2.5,
        columnspacing=1.5,
        handletextpad=0.6,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_per_model_figure(rows: list[dict[str, object]], model: str, out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.default": "it",
            "axes.unicode_minus": False,
        }
    )

    fig = plt.figure(figsize=(11.4, 8.8), dpi=260)
    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.0, 4.4],
        hspace=0.13,
        left=0.16,
        right=0.985,
        bottom=0.15,
        top=0.92,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bottom = fig.add_subplot(gs[1, 0], sharex=ax_top)

    ax_top.set_ylim(0.95, 1.02)
    ax_bottom.set_ylim(-0.015, 0.35)
    ax_top.set_yticks([0.95, 1.00])
    ax_bottom.set_yticks([0.00, 0.10, 0.20, 0.30, 0.35])
    ax_bottom.set_xticks([0, 200, 400, 600, 800, 1000])

    band_xs, _, _, _, _, band_lower, band_upper = exp_condition_moving_band_values(model)
    plot_exp_condition_moving_band(ax_top, ax_bottom, band_xs, band_lower, band_upper)

    exp_x, exp_y = values_for(rows, "Experimental sequence")
    plot_series(ax_top, ax_bottom, exp_x, exp_y, "Experimental sequence")

    for condition_label, legend_label in (
        ("exp-condition", "Model | exp-condition"),
        ("vap-condition", "Model | vap-condition"),
        ("liq-condition", "Model | liq-condition"),
    ):
        xs, ys = model_condition_values(rows, model, condition_label)
        plot_series(ax_top, ax_bottom, xs, ys, legend_label)

    style_axes(ax_top, top=True)
    style_axes(ax_bottom, top=False)
    add_break_marks(ax_top, ax_bottom)

    fig.text(
        0.055,
        0.535,
        r"Void fraction ($\alpha$) [-]",
        rotation=90,
        ha="center",
        va="center",
        fontsize=34,
    )
    ax_bottom.set_xlabel(r"Time ($t$) [ms]", fontsize=34, labelpad=12)

    handles, labels = ax_bottom.get_legend_handles_labels()
    handles_by_label = {label: handle for handle, label in zip(handles, labels)}
    legend_order = [
        "Experimental sequence",
        "Model | exp-condition",
        "Model | vap-condition",
        "Model | liq-condition",
    ]
    fig.legend(
        [handles_by_label[label] for label in legend_order],
        legend_order,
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


def main() -> None:
    rows = collect_rows()
    csv_path = OUT / "reference_k12_fno_deeponet_void_fraction_every50ms.csv"
    exp_moving_band_csv_path = OUT / "reference_k12_fno_deeponet_void_fraction_exp_condition_1ms_50window_minmax_band.csv"
    metadata_path = OUT / "reference_k12_fno_deeponet_void_fraction_every50ms_metadata.json"

    write_csv(rows, csv_path)
    write_csv(collect_exp_condition_moving_band_rows(), exp_moving_band_csv_path)
    figure_paths = {
        model: OUT / f"reference_{model}_void_fraction_every50ms.png"
        for model in MODELS
    }
    for model, path in figure_paths.items():
        make_per_model_figure(rows, model, path)

    metadata = {
        "figures": {model: str(path) for model, path in figure_paths.items()},
        "csv": str(csv_path),
        "exp_condition_1ms_50window_minmax_band_csv": str(exp_moving_band_csv_path),
        "snapshot_root": str(SNAPSHOT_ROOT),
        "raw_sequence_roots": {model: str(path) for model, path in RAW_SEQUENCE_ROOTS.items()},
        "source_gt_root": str(SOURCE_GT_ROOT),
        "start_ordinal": START_ORDINAL,
        "times_ms": TIMES_MS,
        "models": MODELS,
        "conditions": CONDITIONS,
        "void_fraction_definition": {
            "experimental_sequence": "alpha(t)=mean(source_gt_pixel > 128); source masks are binary_vapor_white",
            "model_outputs": "alpha(t)=mean(snapshot_pixel < 128); rendered snapshots use black vapor on white liquid",
        },
        "axis_break": {
            "lower_ylim": [-0.015, 0.35],
            "upper_ylim": [0.95, 1.02],
        },
        "sampling": "0..1000 ms inclusive, every 50 ms",
        "exp_condition_band_window_samples": EXP_BAND_WINDOW_SAMPLES,
        "exp_condition_temporal_band": (
            "For each model and each 1 ms raw frame from 0..1000 ms, the raw envelope spans "
            "the min/max of Model | exp-condition over a local centered 50-sample moving window "
            "on the 1 ms sequence, truncated at the endpoints. The final shaded band "
            "also includes the straight-line interpolation through the visible 50 ms markers, "
            "so the plotted Model | exp-condition curve is enclosed by the band."
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
