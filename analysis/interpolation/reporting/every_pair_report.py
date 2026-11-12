#!/usr/bin/env python3
from __future__ import annotations

from defense_paths import repo_path, data_path

from pathlib import Path
import os
import shutil
import subprocess

import numpy as np
import pandas as pd


ROOT = repo_path()
SCIENCE = ROOT / "bubble_spectral_results/multihf_k12_interpolation_analysis/interpolation_products/science"
TABLES = SCIENCE / "tables"
REPORT_TEX = SCIENCE / "latent_void_fraction_every_source_pair_report.tex"
REPORT_PDF = SCIENCE / "latent_void_fraction_every_source_pair_report.pdf"
REPORT_MD = SCIENCE / "latent_void_fraction_every_source_pair_report.md"


from analysis.interpolation.common.io import atomic_write_text, atomic_table_csv as atomic_to_csv


def latex_escape(value: object) -> str:
    text = str(value)
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def format_float(value: object) -> str:
    if isinstance(value, (float, np.floating)):
        if np.isfinite(value):
            return f"{float(value):.5g}"
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return latex_escape(value)


def table_tex(df: pd.DataFrame, columns: list[str], caption: str, label: str) -> str:
    if df.empty:
        return rf"\paragraph{{{latex_escape(caption)}}} No rows available." + "\n"
    d = df.copy()
    for col in columns:
        if col not in d.columns:
            d[col] = ""
    lines = [
        r"\begin{longtable}{" + "l" * len(columns) + "}",
        rf"\caption{{{latex_escape(caption)}}}\label{{{latex_escape(label)}}}\\",
        r"\toprule",
        " & ".join(latex_escape(c) for c in columns) + r" \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        " & ".join(latex_escape(c) for c in columns) + r" \\",
        r"\midrule",
        r"\endhead",
    ]
    for _, row in d[columns].iterrows():
        lines.append(" & ".join(format_float(value) for value in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{longtable}"])
    return "\n".join(lines) + "\n"


def build_every_source_pair_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidates = pd.read_csv(TABLES / "latent_void_fraction_all_pair_candidates.csv")
    ranking = pd.read_csv(TABLES / "latent_void_fraction_all_pair_pair_ranking_postseed.csv")
    ranking = ranking.sort_values(["target_heat_flux", "source_pair", "condition_label"]).copy()
    ranking["weight_low"] = 1.0 - ranking["weight_high"]
    rolled_cols = [
        "target_heat_flux",
        "source_pair",
        "condition_label",
        "weight_low",
        "weight_high",
        "combination_kind",
        "gt_alpha_mean",
        "latent_alpha_mean",
        "bias_latent_minus_gt",
        "mae_alpha",
        "rmse_alpha",
        "latent_to_gt_mean_ratio",
        "pearson_r_framewise",
    ]
    rolled = ranking[rolled_cols].copy()

    coverage_cols = [
        "target_heat_flux",
        "source_pair",
        "weight_low",
        "weight_high",
        "combination_kind",
        "should_run",
        "reason",
    ]
    coverage = candidates[coverage_cols].sort_values(["target_heat_flux", "source_pair"]).copy()

    interpolation_only = rolled[rolled["combination_kind"] == "interpolation"].copy()
    extrapolation_only = rolled[rolled["combination_kind"].str.startswith("extrapolation")].copy()
    return coverage, rolled, interpolation_only, extrapolation_only


def write_markdown(coverage: pd.DataFrame, rolled: pd.DataFrame, interpolation_only: pd.DataFrame, extrapolation_only: pd.DataFrame) -> None:
    lines = [
        "# Every Source Pair Void-Fraction Summary",
        "",
        "This report lists every source pair, not only the best source pair.",
        "",
        "Endpoint identity rows are included in the coverage table but are not rolled out because they are direct endpoint checkpoints.",
        "Rows labeled `interpolation` are the physically intended latent interpolation cases.",
        "Rows labeled `extrapolation_*` are stress tests.",
        "",
        "## Coverage: every candidate source pair",
        "",
        coverage.to_markdown(index=False),
        "",
        "## Post-seed alpha metrics: every rolled source pair",
        "",
        rolled.to_markdown(index=False),
        "",
        "## True interpolation rows only",
        "",
        interpolation_only.to_markdown(index=False),
        "",
        "## Extrapolation stress-test rows only",
        "",
        extrapolation_only.to_markdown(index=False),
        "",
        "## CSV outputs",
        "",
        f"- `{TABLES / 'latent_void_fraction_every_source_pair_coverage.csv'}`",
        f"- `{TABLES / 'latent_void_fraction_every_source_pair_postseed.csv'}`",
        f"- `{TABLES / 'latent_void_fraction_every_source_pair_interpolation_only_postseed.csv'}`",
        f"- `{TABLES / 'latent_void_fraction_every_source_pair_extrapolation_only_postseed.csv'}`",
    ]
    atomic_write_text(REPORT_MD, "\n".join(lines) + "\n")


def write_tex(coverage: pd.DataFrame, rolled: pd.DataFrame, interpolation_only: pd.DataFrame, extrapolation_only: pd.DataFrame) -> None:
    metric_cols = [
        "target_heat_flux",
        "source_pair",
        "condition_label",
        "weight_high",
        "combination_kind",
        "gt_alpha_mean",
        "latent_alpha_mean",
        "bias_latent_minus_gt",
        "mae_alpha",
        "rmse_alpha",
        "latent_to_gt_mean_ratio",
    ]
    lines = [
        r"\documentclass[9pt]{article}",
        r"\usepackage[margin=0.45in,landscape]{geometry}",
        r"\usepackage{booktabs}",
        r"\usepackage{longtable}",
        r"\usepackage{hyperref}",
        r"\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue}",
        r"\setlength{\parindent}{0pt}",
        r"\begin{document}",
        r"\title{Every Source Pair Latent Void-Fraction Summary}",
        r"\author{Generated analysis table supplement}",
        r"\date{\today}",
        r"\maketitle",
        (
            "This version lists every source pair. Endpoint identity candidates are shown in the coverage table "
            r"but do not have rollout metrics. Interpolation rows have \(0 < \texttt{weight\_high} < 1\); extrapolation rows "
            "are stress tests."
        ),
        r"\section{Coverage}",
        table_tex(
            coverage,
            ["target_heat_flux", "source_pair", "weight_low", "weight_high", "combination_kind", "should_run", "reason"],
            "Every candidate source pair and whether it was rolled out.",
            "tab:coverage",
        ),
        r"\section{Every Rolled Source Pair}",
        table_tex(
            rolled,
            metric_cols,
            "Post-seed alpha metrics for every rolled source pair and conditioning mode.",
            "tab:rolled",
        ),
        r"\section{Interpolation Only}",
        table_tex(
            interpolation_only,
            metric_cols,
            "True interpolation cases only.",
            "tab:interp-only",
        ),
        r"\section{Extrapolation Stress Tests}",
        table_tex(
            extrapolation_only,
            metric_cols,
            "Extrapolation stress-test cases only.",
            "tab:extrap-only",
        ),
        r"\end{document}",
    ]
    atomic_write_text(REPORT_TEX, "\n\n".join(lines))
    if shutil.which("pdflatex"):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", REPORT_TEX.name],
            cwd=SCIENCE,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )


def main() -> None:
    coverage, rolled, interpolation_only, extrapolation_only = build_every_source_pair_tables()
    atomic_to_csv(coverage, TABLES / "latent_void_fraction_every_source_pair_coverage.csv")
    atomic_to_csv(rolled, TABLES / "latent_void_fraction_every_source_pair_postseed.csv")
    atomic_to_csv(interpolation_only, TABLES / "latent_void_fraction_every_source_pair_interpolation_only_postseed.csv")
    atomic_to_csv(extrapolation_only, TABLES / "latent_void_fraction_every_source_pair_extrapolation_only_postseed.csv")
    write_markdown(coverage, rolled, interpolation_only, extrapolation_only)
    write_tex(coverage, rolled, interpolation_only, extrapolation_only)
    print(REPORT_PDF)
    print(REPORT_MD)
    print(TABLES / "latent_void_fraction_every_source_pair_postseed.csv")


if __name__ == "__main__":
    main()
