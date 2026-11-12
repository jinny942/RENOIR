"""Shared exact legacy implementations; caller-specific scientific policies stay local."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter, LogLocator, NullFormatter
from .io import atomic_visual_path


def save_png_pdf(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = atomic_visual_path(path)
    fig.savefig(tmp, dpi=300, bbox_inches="tight", pad_inches=0.035)
    os.replace(tmp, path)
    tmp_pdf = atomic_visual_path(path.with_suffix(".pdf"))
    fig.savefig(tmp_pdf, bbox_inches="tight", pad_inches=0.035)
    os.replace(tmp_pdf, path.with_suffix(".pdf"))


def style_axes(ax, *, log_y: bool = False) -> None:
    ax.set_facecolor("white")
    ax.grid(True, which="major", color="#e5e5e5", linewidth=0.45, alpha=0.85)
    ax.grid(False, which="minor")
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if log_y:
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.95)
    ax.tick_params(which="major", color="black", labelcolor="black", width=0.85, length=4.5, top=True, right=True)
    ax.tick_params(which="minor", color="black", width=0.65, length=2.5, top=True, right=True)


def style_layer_axes(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="#E6E6E6", linewidth=1.0, alpha=0.82, zorder=0)
    ax.grid(False, which="minor")
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2e"))
    ax.yaxis.offsetText.set_visible(False)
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
    ax.tick_params(axis="both", which="minor", direction="in", top=True, right=True, length=4.5, width=1.25)
    for spine in ax.spines.values():
        spine.set_linewidth(1.9)
