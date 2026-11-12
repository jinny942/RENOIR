from __future__ import annotations

from defense_paths import repo_path, data_path

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


ROOT = repo_path()
SUITE_ROOT = ROOT / 'src/renoir_studies/scientific_benchmarks'
RESULTS = SUITE_ROOT / "results"
FIGURES = RESULTS / "figures"
DATA = SUITE_ROOT / "data"
LDC_DATASET = Path(str(data_path('ldc', '')))
LDC_RE = 3200
N = 128

TAU_COMMON = (
    ROOT
    / 'src/renoir'
    / "tasks"
    / "tau_exact_ldc_support"
    / "ldc_tau_only_exact_algebraic_head_n128_20260423"
    / "common_tau_only_exact_algebraic_head.py"
)

_LDC_MODULE = None
_HEAD_CACHE: dict[tuple[int, float, bool], Any] = {}
_POISEUILLE_CHANNEL_INV_CACHE: dict[tuple[int, float, bool], np.ndarray] = {}


def ensure_dirs() -> None:
    for path in [
        RESULTS,
        FIGURES,
        DATA / "ldc_exact_tau_128",
        DATA / "poiseuille_128",
        DATA / "stefan_128",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def load_module(path: Path, name: str):
    module_dir = str(path.parent)
    sys.path.insert(0, module_dir)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        if sys.path and sys.path[0] == module_dir:
            sys.path.pop(0)


def ldc_common():
    global _LDC_MODULE
    if _LDC_MODULE is not None:
        return _LDC_MODULE
    module = load_module(TAU_COMMON, "scientific_ldc_tau_common")
    module.DATASET_ROOT = LDC_DATASET
    _LDC_MODULE = module
    return _LDC_MODULE


def load_ldc_state() -> dict[str, Any]:
    module = ldc_common()
    return module.load_case_state(LDC_RE)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        seen: list[str] = []
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.append(key)
        fieldnames = seen
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(payload), indent=2), encoding="utf-8")


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    return value


def center_grad(field: np.ndarray, dx: float, dy: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    if dy is None:
        dy = dx
    padded = np.pad(field, ((1, 1), (1, 1)), mode="edge")
    gx = 0.5 * (padded[1:-1, 2:] - padded[1:-1, :-2]) / dx
    gy = 0.5 * (padded[2:, 1:-1] - padded[:-2, 1:-1]) / dy
    return gx, gy


def laplacian_np(field: np.ndarray, dx: float, dy: float | None = None, *, fixed_boundary: bool = True) -> np.ndarray:
    if dy is None:
        dy = dx
    padded = np.pad(field, ((1, 1), (1, 1)), mode="edge")
    lap = (padded[1:-1, 2:] - 2.0 * field + padded[1:-1, :-2]) / (dx * dx)
    lap += (padded[2:, 1:-1] - 2.0 * field + padded[:-2, 1:-1]) / (dy * dy)
    if fixed_boundary:
        lap[0, :] = 0.0
        lap[-1, :] = 0.0
        lap[:, 0] = 0.0
        lap[:, -1] = 0.0
    return lap


def apply_A(state: np.ndarray, alpha: float, *, dx_scaled: bool = True) -> np.ndarray:
    out = np.empty_like(state, dtype=np.float64)
    dx = 1.0 / float(state.shape[-1]) if dx_scaled else 1.0
    for ch in range(state.shape[-3]):
        out[ch] = state[ch] - alpha * laplacian_np(state[ch], dx, fixed_boundary=True)
    return out


def poiseuille_channel_matrix_inverse(n: int, alpha: float, *, dy_scaled: bool = True) -> np.ndarray:
    key = (int(n), round(float(alpha), 14), bool(dy_scaled))
    cached = _POISEUILLE_CHANNEL_INV_CACHE.get(key)
    if cached is not None:
        return cached
    dy = 1.0 / float(int(n) - 1) if dy_scaled else 1.0
    beta = float(alpha) / (dy * dy) if dy_scaled else float(alpha)
    matrix = np.zeros((int(n), int(n)), dtype=np.float64)
    matrix[0, 0] = 1.0
    matrix[-1, -1] = 1.0
    for j in range(1, int(n) - 1):
        matrix[j, j] = 1.0 + 2.0 * beta
        matrix[j, j - 1] = -beta
        matrix[j, j + 1] = -beta
    inv = np.linalg.inv(matrix)
    _POISEUILLE_CHANNEL_INV_CACHE[key] = inv
    return inv


def project_poiseuille_channel_state(state: np.ndarray) -> np.ndarray:
    arr = np.asarray(state, dtype=np.float32)
    out = np.zeros_like(arr, dtype=np.float32)
    if arr.shape[-3] >= 1:
        out[0] = np.mean(arr[0], axis=-1, keepdims=True)
        out[0, 0, :] = 0.0
        out[0, -1, :] = 0.0
    return out


def apply_A_poiseuille_channel(state: np.ndarray, alpha: float, *, dy_scaled: bool = True) -> np.ndarray:
    arr = project_poiseuille_channel_state(state).astype(np.float64)
    n = int(arr.shape[-2])
    width = int(arr.shape[-1])
    dy = 1.0 / float(n - 1) if dy_scaled else 1.0
    profile = np.mean(arr[0], axis=-1)
    out_profile = profile.copy()
    out_profile[1:-1] = profile[1:-1] - float(alpha) * (
        profile[:-2] - 2.0 * profile[1:-1] + profile[2:]
    ) / (dy * dy)
    out = np.zeros_like(arr, dtype=np.float64)
    out[0] = np.repeat(out_profile[:, None], width, axis=1)
    out[0, 0, :] = 0.0
    out[0, -1, :] = 0.0
    return out


def solve_poiseuille_channel_resolvent(rhs: np.ndarray, alpha: float, *, dy_scaled: bool = True) -> np.ndarray:
    arr = project_poiseuille_channel_state(rhs).astype(np.float64)
    n = int(arr.shape[-2])
    width = int(arr.shape[-1])
    profile_rhs = np.mean(arr[0], axis=-1)
    profile_rhs[0] = 0.0
    profile_rhs[-1] = 0.0
    profile = poiseuille_channel_matrix_inverse(n, float(alpha), dy_scaled=dy_scaled) @ profile_rhs
    out = np.zeros_like(arr, dtype=np.float64)
    out[0] = np.repeat(profile[:, None], width, axis=1)
    out[0, 0, :] = 0.0
    out[0, -1, :] = 0.0
    return out.astype(np.float32)


def solve_resolvent(rhs: np.ndarray, alpha: float, *, dx_scaled: bool = True) -> np.ndarray:
    module = ldc_common()
    key = (int(rhs.shape[-1]), round(float(alpha), 14), bool(dx_scaled))
    head = _HEAD_CACHE.get(key)
    if head is None:
        head = module.FullGridExactHead(LDC_RE, dt=alpha * LDC_RE, n=rhs.shape[-1], dx_scaled_operator=dx_scaled)
        _HEAD_CACHE[key] = head
    with torch.no_grad():
        x = torch.from_numpy(rhs[None].astype(np.float32))
        return head(x)[0].detach().cpu().numpy()


def solve_resolvent_channelwise(rhs: np.ndarray, alphas: list[float] | tuple[float, ...], *, dx_scaled: bool = True) -> np.ndarray:
    """Apply the existing LDC sparse resolvent path channel by channel when lambdas differ."""
    if len(alphas) != rhs.shape[0]:
        raise ValueError(f"expected {rhs.shape[0]} alphas, got {len(alphas)}")
    parts = []
    for ch, alpha in enumerate(alphas):
        parts.append(solve_resolvent(rhs[ch : ch + 1], float(alpha), dx_scaled=dx_scaled))
    return np.concatenate(parts, axis=0)


def apply_A_channelwise(state: np.ndarray, alphas: list[float] | tuple[float, ...], *, dx_scaled: bool = True) -> np.ndarray:
    if len(alphas) != state.shape[0]:
        raise ValueError(f"expected {state.shape[0]} alphas, got {len(alphas)}")
    out = np.empty_like(state, dtype=np.float64)
    dx = 1.0 / float(state.shape[-1]) if dx_scaled else 1.0
    for ch, alpha in enumerate(alphas):
        out[ch] = state[ch] - float(alpha) * laplacian_np(state[ch], dx, fixed_boundary=True)
    return out


def tau_exact_ldc(u_now: np.ndarray, u_next: np.ndarray, dt: float, *, operator_alpha_scale: float = 1.0, dx_scaled: bool = True) -> np.ndarray:
    module = ldc_common()
    with torch.no_grad():
        tau = module.tau_target(
            torch.from_numpy(u_now[None].astype(np.float32)),
            torch.from_numpy(u_next[None].astype(np.float32)),
            LDC_RE,
            float(dt),
            dx_scaled_operator=dx_scaled,
            operator_alpha_scale=operator_alpha_scale,
        )
    return tau[0].detach().cpu().numpy()


def velocity_diagnostics(u: np.ndarray) -> dict[str, float]:
    ux, uy = u[0], u[1]
    dx = 1.0 / float(ux.shape[-1])
    ux_x, ux_y = center_grad(ux, dx)
    uy_x, uy_y = center_grad(uy, dx)
    vort = uy_x - ux_y
    div = ux_x + uy_y
    speed = np.sqrt(ux * ux + uy * uy)
    interior = speed[3:-3, 3:-3]
    vi, vj = np.unravel_index(np.argmin(interior), interior.shape)
    wall = np.zeros_like(ux, dtype=bool)
    wall[0, :] = wall[-1, :] = True
    wall[:, 0] = wall[:, -1] = True
    high_k = high_k_fraction(u)
    return {
        "speed_max": float(speed.max()),
        "speed_mean": float(speed.mean()),
        "vorticity_min": float(vort.min()),
        "vorticity_max": float(vort.max()),
        "enstrophy": float(np.mean(vort * vort)),
        "kinetic_energy": float(0.5 * np.mean(ux * ux + uy * uy)),
        "divergence_l2": float(np.sqrt(np.mean(div * div))),
        "wall_rmse": float(np.sqrt(np.mean(u[:, wall] ** 2))),
        "vortex_i": int(vi + 3),
        "vortex_j": int(vj + 3),
        "high_k_fraction": high_k,
    }


def high_k_fraction(state: np.ndarray) -> float:
    arr = np.asarray(state, dtype=np.float64)
    ft = np.fft.rfftn(arr, axes=(-2, -1), norm="ortho")
    power = np.abs(ft) ** 2
    h = arr.shape[-2]
    wr = ft.shape[-1]
    ky = np.fft.fftfreq(h).reshape(h, 1)
    kx = np.fft.rfftfreq(arr.shape[-1]).reshape(1, wr)
    rad = np.sqrt(kx * kx + ky * ky)
    mask = rad >= 0.5 * rad.max()
    total = float(power.sum())
    return 0.0 if total <= 0 else float(power[..., mask].sum() / total)


def state_metrics(pred: np.ndarray, target: np.ndarray, prefix: str = "") -> dict[str, float]:
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    pre = f"{prefix}_" if prefix else ""
    out = {
        f"{pre}total_l1": float(np.mean(np.abs(diff))),
        f"{pre}l2": float(np.sqrt(np.mean(diff * diff))),
        f"{pre}linf": float(np.max(np.abs(diff))),
        f"{pre}max_abs": float(np.max(np.abs(pred))),
        f"{pre}nan_or_inf": float(not np.isfinite(pred).all()),
        f"{pre}high_k_delta": float(high_k_fraction(pred) - high_k_fraction(target)),
    }
    if pred.shape[0] >= 2:
        dp = velocity_diagnostics(pred[:2])
        dt = velocity_diagnostics(target[:2])
        out.update(
            {
                f"{pre}divergence_error": abs(dp["divergence_l2"] - dt["divergence_l2"]),
                f"{pre}wall_rmse": dp["wall_rmse"],
                f"{pre}kinetic_energy_error": abs(dp["kinetic_energy"] - dt["kinetic_energy"]),
                f"{pre}enstrophy_error": abs(dp["enstrophy"] - dt["enstrophy"]),
                f"{pre}vorticity_min_error": abs(dp["vorticity_min"] - dt["vorticity_min"]),
                f"{pre}vorticity_max_error": abs(dp["vorticity_max"] - dt["vorticity_max"]),
                f"{pre}vortex_center_error_px": float(np.hypot(dp["vortex_i"] - dt["vortex_i"], dp["vortex_j"] - dt["vortex_j"])),
                f"{pre}centerline_profile_l1": float(
                    0.5
                    * (
                        np.mean(np.abs(pred[0, :, pred.shape[-1] // 2] - target[0, :, target.shape[-1] // 2]))
                        + np.mean(np.abs(pred[1, pred.shape[-2] // 2, :] - target[1, target.shape[-2] // 2, :]))
                    )
                ),
            }
        )
    return out


def plot_field_grid(path: Path, fields: list[tuple[str, np.ndarray]], title: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = len(fields)
    fig, axes = plt.subplots(1, cols, figsize=(3.2 * cols, 3.0))
    if cols == 1:
        axes = [axes]
    for ax, (name, field) in zip(axes, fields, strict=True):
        im = ax.imshow(field, origin="lower", cmap="coolwarm")
        ax.set_title(name)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def simple_line_plot(path: Path, series: list[tuple[str, list[float]]], ylabel: str, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, values in series:
        ax.plot(range(len(values)), values, label=label)
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def compact_tex_table(rows: list[dict[str, Any]], cols: list[str], caption: str) -> str:
    def fmt(v: Any) -> str:
        if v is None or v == "":
            return "--"
        if isinstance(v, str):
            return (
                v.replace("\\", r"\textbackslash{}")
                .replace("&", r"\&")
                .replace("%", r"\%")
                .replace("$", r"\$")
                .replace("#", r"\#")
                .replace("_", r"\_")
                .replace("{", r"\{")
                .replace("}", r"\}")
                .replace("~", r"\textasciitilde{}")
                .replace("^", r"\textasciicircum{}")
            )
        try:
            x = float(v)
        except Exception:
            return str(v)
        if not math.isfinite(x):
            return "--"
        if x == 0:
            return "0"
        if abs(x) < 1e-3 or abs(x) >= 1e4:
            return f"{x:.3e}"
        return f"{x:.4g}"

    body = "\n".join(" & ".join(fmt(row.get(c)) for c in cols) + r" \\" for row in rows)
    header = " & ".join(c.replace("_", r"\_") for c in cols)
    return rf"""
\begin{{table}}[H]
\centering
\scriptsize
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{{'l' * len(cols)}}}
\toprule
{header} \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\caption{{{caption}}}
\end{{table}}
"""
