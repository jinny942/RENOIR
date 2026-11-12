from __future__ import annotations

from defense_paths import repo_path, data_path

import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import factorized


DATASET_ROOT = Path(
    str(data_path('ldc', ''))
)
OUTPUT_ROOT = Path(
    str(repo_path('0. SMOKE_ROLLOUT_U_GT_adding_latent/ldc_n128_operator_sequence_panels_20260423'))
)
RE_VALUES = (100, 400, 1000, 3200)
RESOLUTION = 128
DX = 1.0 / RESOLUTION
DT = 0.1
MAX_START_FRAME = 50
JACOBI_ITERS = 128


from analysis.flow.ldc.grid_ops import (
    center_v, center_w, gradients, discrete_laplacian,
    build_full_operator_solver, exact_resolvent_inverse,
)







def case_path(re_value: int) -> Path:
    return DATASET_ROOT / f"Re={re_value}" / f"N={RESOLUTION}" / f"lid_driven_cavity_Re{re_value}_N{RESOLUTION}.nc"














def transition_fields(
    vx_n: np.ndarray,
    vy_n: np.ndarray,
    vx_np1: np.ndarray,
    vy_np1: np.ndarray,
    re_value: int,
    *,
    reconstruction_solve,
) -> dict[str, np.ndarray]:
    vel_mag_n = np.sqrt(vx_n**2 + vy_n**2)
    vel_mag_np1 = np.sqrt(vx_np1**2 + vy_np1**2)

    dudx, dudy = gradients(vx_np1, DX)
    dvdx, dvdy = gradients(vy_np1, DX)
    lap_u = discrete_laplacian(vx_np1, DX)
    lap_v = discrete_laplacian(vy_np1, DX)

    del_vel_mag = np.sqrt((dudx + dudy) ** 2 + (dvdx + dvdy) ** 2)
    delta_vel_mag = np.sqrt((vx_np1 - vx_n) ** 2 + (vy_np1 - vy_n) ** 2)
    lap_vel_mag = np.sqrt(lap_u**2 + lap_v**2)

    alpha = DT / float(re_value)
    tau_u = vx_np1 - alpha * lap_u - vx_n
    tau_v = vy_np1 - alpha * lap_v - vy_n
    tau_mag = np.sqrt(tau_u**2 + tau_v**2)

    recon_u = exact_resolvent_inverse(vx_n + tau_u, reconstruction_solve)
    recon_v = exact_resolvent_inverse(vy_n + tau_v, reconstruction_solve)
    recon_velocity_mag = np.sqrt(recon_u**2 + recon_v**2)

    recon_error_mag = np.sqrt((recon_u - vx_np1) ** 2 + (recon_v - vy_np1) ** 2)

    return {
        "velocity_mag_n": vel_mag_n,
        "velocity_mag_np1": vel_mag_np1,
        "del_velocity_mag": del_vel_mag,
        "delta_velocity_mag": delta_vel_mag,
        "laplacian_velocity_mag": lap_vel_mag,
        "tau_mag": tau_mag,
        "reconstructed_velocity_mag": recon_velocity_mag,
        "reconstruction_error_mag": recon_error_mag,
    }


def fixed_axes(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(x=0.0, y=0.0)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def render_panel(
    fields: dict[str, np.ndarray],
    scales: dict[str, float],
    *,
    re_value: int,
    frame_idx: int,
    time_n: float,
    time_np1: float,
    output_path: Path,
) -> None:
    fig, axs = plt.subplots(2, 4, figsize=(20.0, 10.0), constrained_layout=True)
    entries = [
        ("velocity_mag_n", r"$|u^n|$"),
        ("velocity_mag_np1", r"$|u^{n+1}|$"),
        ("del_velocity_mag", r"$|((\partial_x+\partial_y)u,\,(\partial_x+\partial_y)v)|$"),
        ("delta_velocity_mag", r"$|u^{n+1}-u^n|$"),
        ("laplacian_velocity_mag", r"$|\Delta_h u^{n+1}|$"),
        ("tau_mag", r"$|\tau^n| = |(I-\frac{dt}{Re}\Delta_h)u^{n+1}-u^n|$"),
        ("reconstructed_velocity_mag", r"$|J(u^n+\tau^n)|$"),
        ("reconstruction_error_mag", r"$|J(u^n+\tau^n)-u^{n+1}|$"),
    ]
    free_scale_fields = {"delta_velocity_mag", "tau_mag", "reconstruction_error_mag"}

    for ax, (key, title) in zip(axs.flat, entries, strict=True):
        im = ax.imshow(
            fields[key],
            origin="lower",
            extent=(0.0, 1.0, 0.0, 1.0),
            cmap="magma",
            vmin=0.0,
            vmax=None if key in free_scale_fields else scales[key],
        )
        fixed_axes(ax)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    fig.suptitle(f"Re = {re_value} | n = {frame_idx:04d}", fontsize=16)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def compute_scales(vx: np.ndarray, vy: np.ndarray, re_value: int) -> dict[str, float]:
    max_start_idx = min(vx.shape[0] - 2, MAX_START_FRAME)
    reconstruction_solve = build_full_operator_solver(DT / float(re_value), vx.shape[-1], DX)
    scales = {
        "velocity_mag_n": 1.0,
        "velocity_mag_np1": 1.0,
        "del_velocity_mag": 0.0,
        "delta_velocity_mag": 0.0,
        "laplacian_velocity_mag": 0.0,
        "tau_mag": 0.0,
        "reconstructed_velocity_mag": 1.0,
        "reconstruction_error_mag": 0.0,
    }
    for idx in range(max_start_idx + 1):
        fields = transition_fields(
            vx[idx],
            vy[idx],
            vx[idx + 1],
            vy[idx + 1],
            re_value,
            reconstruction_solve=reconstruction_solve,
        )
        for key in scales:
            if key in {"velocity_mag_n", "velocity_mag_np1", "reconstructed_velocity_mag"}:
                continue
            scales[key] = max(scales[key], float(np.max(fields[key])))
        if idx % 10 == 0 or idx == max_start_idx:
            print(f"[Re={re_value}] scale pass {idx + 1}/{max_start_idx + 1}")
    for key, value in list(scales.items()):
        if value <= 0.0:
            scales[key] = 1.0
    return scales


def export_case(re_value: int) -> dict[str, object]:
    path = case_path(re_value)
    case_dir = OUTPUT_ROOT / f"Re{re_value}"
    case_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "r") as handle:
        time_values = np.asarray(handle["time"][:], dtype=np.float32)
        v = np.asarray(handle["v"][:], dtype=np.float32)
        w = np.asarray(handle["w"][:], dtype=np.float32)

    vx = center_v(v)
    vy = center_w(w)
    reconstruction_solve = build_full_operator_solver(DT / float(re_value), vx.shape[-1], DX)
    scales = compute_scales(vx, vy, re_value)
    max_start_idx = min(vx.shape[0] - 2, MAX_START_FRAME)

    exported = []
    for idx in range(max_start_idx + 1):
        fields = transition_fields(
            vx[idx],
            vy[idx],
            vx[idx + 1],
            vy[idx + 1],
            re_value,
            reconstruction_solve=reconstruction_solve,
        )
        output_path = case_dir / f"frame_{idx:04d}.png"
        render_panel(
            fields,
            scales,
            re_value=re_value,
            frame_idx=idx,
            time_n=float(time_values[idx]),
            time_np1=float(time_values[idx + 1]),
            output_path=output_path,
        )
        exported.append(
            {
                "frame_idx": idx,
                "time_n": float(time_values[idx]),
                "time_np1": float(time_values[idx + 1]),
                "path": str(output_path),
            }
        )
        if idx % 10 == 0 or idx == max_start_idx:
            print(f"[Re={re_value}] export {idx + 1}/{max_start_idx + 1}")

    metadata = {
        "re_value": re_value,
        "resolution": RESOLUTION,
        "nu": 1.0 / float(re_value),
        "dt_between_saved_frames": DT,
        "dx": DX,
        "reconstruction_inverse": "exact_full_grid_factorized_dx_scaled",
        "num_saved_frames": int(vx.shape[0]),
        "num_transition_panels": int(max_start_idx + 1),
        "start_frame_idx": 0,
        "end_frame_idx": int(max_start_idx),
        "dataset_path": str(path),
        "scales": scales,
        "definitions": {
            "velocity_mag_n": "|u^(n)|",
            "velocity_mag_np1": "|u^(n+1)|",
            "del_velocity_mag": "|((dxu + dyu), (dxv + dyv))| evaluated at n+1",
            "delta_velocity_mag": "|u^(n+1) - u^(n)|",
            "laplacian_velocity_mag": "|discrete_laplacian(u^(n+1))| with 1/dx^2 scaling",
            "tau_mag": "|tau^(n)| where tau^(n) = (I - 0.1/Re * discrete_laplacian_dx_scaled)u^(n+1) - u^(n)|",
            "reconstructed_velocity_mag": "|u_reconstructed^(n+1)| from exact full-grid solve of (I - 0.1/Re * discrete_laplacian_dx_scaled)u = u^(n) + tau^(n)|",
            "reconstruction_error_mag": "|u_reconstructed^(n+1) - u^(n+1)|",
        },
        "free_scale_fields": [
            "delta_velocity_mag",
            "tau_mag",
            "reconstruction_error_mag",
        ],
        "exported_panels": exported,
    }
    (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "resolution": RESOLUTION,
        "dt_between_saved_frames": DT,
        "dx": DX,
        "dataset_root": str(DATASET_ROOT),
        "cases": [],
    }
    for re_value in RE_VALUES:
        manifest["cases"].append(export_case(re_value))
    (OUTPUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
