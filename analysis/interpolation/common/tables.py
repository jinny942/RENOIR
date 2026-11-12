"""Shared exact legacy implementations; caller-specific scientific policies stay local."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def latex_escape(value: object) -> str:
    s = str(value)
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
    return "".join(repl.get(ch, ch) for ch in s)


def format_float(value: object) -> str:
    if isinstance(value, (float, np.floating)):
        if np.isfinite(value):
            return f"{float(value):.5g}"
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return latex_escape(value)


def table_tex(df: pd.DataFrame, columns: list[str], caption: str, label: str, max_rows: int = 48) -> str:
    if df.empty:
        return rf"\paragraph{{{latex_escape(caption)}}} No rows available." + "\n"
    d = df.copy()
    for col in columns:
        if col not in d.columns:
            d[col] = ""
    if len(d) > max_rows:
        d = d.head(max_rows)
        caption = f"{caption} First {max_rows} rows shown; full CSV is written in the science tables folder."
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{" + "l" * len(columns) + "}",
        r"\toprule",
        " & ".join(latex_escape(c) for c in columns) + r" \\",
        r"\midrule",
    ]
    for _, row in d[columns].iterrows():
        lines.append(" & ".join(format_float(value) for value in row) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{latex_escape(caption)}}}",
            rf"\label{{{latex_escape(label)}}}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)
