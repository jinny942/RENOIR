from __future__ import annotations

from defense_paths import repo_path, data_path

import importlib.util
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import factorized


DATASET_ROOT = Path(
    str(data_path('ldc', ''))
)
OUTPUT_ROOT = Path(
    str(repo_path('0. SMOKE_ROLLOUT_U_GT_adding_latent/ldc_n128_operator_sequence_panels_re3200_case12_20260423'))
)
MODEL_ROOT = Path(
    str(repo_path('0. SMOKE_ROLLOUT_U_GT_adding_latent/ldc_tau_only_exact_algebraic_head_n128_20260423'))
)
MODEL_COMMON_PATH = MODEL_ROOT / "common_tau_only_exact_algebraic_head.py"
RE_VALUE = 3200
RESOLUTION = 128
DX = 1.0 / RESOLUTION
DT = 0.1
MAX_START_FRAME = 19
DEVICE = "cpu"

MODEL_VARIANTS = [
    {
        "slug": "tau_exact_dxscaled_uonly_l1_f0_19_shared",
        "row_label": "Trained on u",
        "title_prefix": "Trained on u",
        "prefix": "trained_on_u",
        "description": "dx-scaled stencil head, trained only through output velocity L1.",
    },
    {
        "slug": "tau_exact_dxscaled_uplus_taul1_f0_19_shared",
        "row_label": "Trained on u & tau",
        "title_prefix": "Trained on u & tau",
        "prefix": "trained_on_u_&_tau",
        "description": "dx-scaled stencil head, trained with output velocity L1 plus direct tau L1.",
    },
    {
        "slug": "tau_exact_dxscaled_uonly_l1_causalbeta100_lr1e3to1e5_e1000_f0_19_shared",
        "row_label": "Temporal weighting",
        "title_prefix": "Temporal weighting",
        "prefix": "temporal_weighting",
        "description": "dx-scaled stencil head, trained with causal-weighted output velocity L1, beta=100, lr 1e-3 to 1e-5, 1000 epochs.",
    },
    {
        "slug": "tau_exact_dxscaled_uonly_l1_causalbeta100_lr1e3to1e6_e10000_f0_19_shared",
        "row_label": "1e+4 epochs",
        "title_prefix": "1e+4 epochs",
        "prefix": "1e+4_epochs",
        "description": "dx-scaled stencil head, trained with causal-weighted output velocity L1, beta=100, lr 1e-3 to 1e-6, 10000 epochs.",
    },
]


def load_model_module():
    spec = importlib.util.spec_from_file_location("tau_exact_common", MODEL_COMMON_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load model module from {MODEL_COMMON_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODEL_COMMON = None  # Optional model support is loaded only by load_model().


from analysis.flow.ldc.grid_ops import (
    center_v, center_w, gradients, exact_resolvent_inverse,
    discrete_laplacian as discrete_laplacian_dx_scaled,
    build_full_operator_solver as build_full_operator_solver_dx_scaled,
)







def case_path(re_value: int) -> Path:
    return DATASET_ROOT / f"Re={re_value}" / f"N={RESOLUTION}" / f"lid_driven_cavity_Re{re_value}_N{RESOLUTION}.nc"


def load_case_state(re_value: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = case_path(re_value)
    with h5py.File(path, "r") as handle:
        time_values = np.asarray(handle["time"][:], dtype=np.float32)
        v = np.asarray(handle["v"][:], dtype=np.float32)
        w = np.asarray(handle["w"][:], dtype=np.float32)
    vx = center_v(v)
    vy = center_w(w)
    return vx, vy, time_values














def gt_transition_fields(
    vx_n: np.ndarray,
    vy_n: np.ndarray,
    vx_np1: np.ndarray,
    vy_np1: np.ndarray,
    re_value: int,
    *,
    reconstruction_solve,
) -> dict[str, np.ndarray]:
    vel_mag_n = np.sqrt(vx_n ** 2 + vy_n ** 2)
    vel_mag_np1 = np.sqrt(vx_np1 ** 2 + vy_np1 ** 2)

    dudx, dudy = gradients(vx_np1, DX)
    dvdx, dvdy = gradients(vy_np1, DX)
    lap_u = discrete_laplacian_dx_scaled(vx_np1, DX)
    lap_v = discrete_laplacian_dx_scaled(vy_np1, DX)

    del_vel_mag = np.sqrt((dudx + dudy) ** 2 + (dvdx + dvdy) ** 2)
    delta_vel_mag = np.sqrt((vx_np1 - vx_n) ** 2 + (vy_np1 - vy_n) ** 2)
    lap_vel_mag = np.sqrt(lap_u ** 2 + lap_v ** 2)

    alpha = DT / float(re_value)
    tau_u = vx_np1 - alpha * lap_u - vx_n
    tau_v = vy_np1 - alpha * lap_v - vy_n
    tau_mag = np.sqrt(tau_u ** 2 + tau_v ** 2)

    recon_u = exact_resolvent_inverse(vx_n + tau_u, reconstruction_solve)
    recon_v = exact_resolvent_inverse(vy_n + tau_v, reconstruction_solve)
    recon_velocity_mag = np.sqrt(recon_u ** 2 + recon_v ** 2)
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


def load_model(variant_slug: str):
    global MODEL_COMMON
    if MODEL_COMMON is None:
        MODEL_COMMON = load_model_module()
    run_dir = MODEL_ROOT / f"Re{RE_VALUE}" / variant_slug
    metrics = json.loads((run_dir / "metrics.json").read_text())
    model = MODEL_COMMON.TauOnlyAlgebraicHeadNet(
        metrics["re_value"],
        width=metrics["width"],
        depth=metrics["depth"],
        dt=metrics["dt"],
        algebraic_iters=metrics["algebraic_iters"],
        dx_scaled_operator=bool(metrics.get("dx_scaled_operator", False)),
    ).to(DEVICE)
    checkpoint = torch.load(run_dir / "best.pt", map_location=DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, metrics, run_dir


@torch.no_grad()
def model_transition_fields(
    model,
    current_velocity: np.ndarray,
    gt_next_velocity: np.ndarray,
    prefix: str,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    current_tensor = torch.from_numpy(current_velocity[None].astype(np.float32)).to(DEVICE)
    pred_tensor, aux = model.forward_raw(current_tensor)
    pred_velocity = pred_tensor[0].detach().cpu().numpy()
    tau_dt = aux["tau_dt"][0].detach().cpu().numpy()
    error = pred_velocity - gt_next_velocity
    fields = {
        f"{prefix}_current_velocity_mag": np.sqrt(current_velocity[0] ** 2 + current_velocity[1] ** 2),
        f"{prefix}_tau_mag": np.sqrt(tau_dt[0] ** 2 + tau_dt[1] ** 2),
        f"{prefix}_predicted_velocity_mag": np.sqrt(pred_velocity[0] ** 2 + pred_velocity[1] ** 2),
        f"{prefix}_error_mag": np.sqrt(error[0] ** 2 + error[1] ** 2),
    }
    return fields, pred_velocity.astype(np.float32)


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
    frame_idx: int,
    time_n: float,
    time_np1: float,
    output_path: Path,
) -> None:
    fig, axs = plt.subplots(6, 4, figsize=(20.0, 30.0), constrained_layout=True)
    entries = [
        ("velocity_mag_n", "velocity_mag", r"$|u^n|$"),
        ("velocity_mag_np1", "velocity_mag", r"$|u^{n+1}|$"),
        ("del_velocity_mag", "del_velocity_mag", r"$|((\partial_x+\partial_y)u,\,(\partial_x+\partial_y)v)|$"),
        ("delta_velocity_mag", "delta_velocity_mag", r"$|u^{n+1}-u^n|$"),
        ("laplacian_velocity_mag", "laplacian_velocity_mag", r"$|\Delta_h u^{n+1}|$"),
        ("tau_mag", "gt_tau_mag", r"$|\tau^n| = |(I-\frac{dt}{Re}\Delta_h)u^{n+1}-u^n|$"),
        ("reconstructed_velocity_mag", "velocity_mag", r"$|J(u^n+\tau^n)|$"),
        ("reconstruction_error_mag", "gt_error_mag", r"$|J(u^n+\tau^n)-u^{n+1}|$"),
        ("trained_on_u_current_velocity_mag", "model_velocity_mag", r"Trained on u $|u^n_{\mathrm{model}}|$"),
        ("trained_on_u_tau_mag", "model_tau_mag", r"Trained on u $|\tau^n_\theta|$"),
        ("trained_on_u_predicted_velocity_mag", "model_velocity_mag", r"Trained on u $|J(u^n_{\mathrm{model}}+\tau^n_\theta)|$"),
        ("trained_on_u_error_mag", "model_error_mag", r"Trained on u $|J(u^n_{\mathrm{model}}+\tau^n_\theta)-u^{n+1}|$"),
        ("trained_on_u_&_tau_current_velocity_mag", "model_velocity_mag", r"Trained on u \& tau $|u^n_{\mathrm{model}}|$"),
        ("trained_on_u_&_tau_tau_mag", "model_tau_mag", r"Trained on u \& tau $|\tau^n_\theta|$"),
        ("trained_on_u_&_tau_predicted_velocity_mag", "model_velocity_mag", r"Trained on u \& tau $|J(u^n_{\mathrm{model}}+\tau^n_\theta)|$"),
        ("trained_on_u_&_tau_error_mag", "model_error_mag", r"Trained on u \& tau $|J(u^n_{\mathrm{model}}+\tau^n_\theta)-u^{n+1}|$"),
        ("temporal_weighting_current_velocity_mag", "model_velocity_mag", r"Temporal weighting $|u^n_{\mathrm{model}}|$"),
        ("temporal_weighting_tau_mag", "model_tau_mag", r"Temporal weighting $|\tau^n_\theta|$"),
        ("temporal_weighting_predicted_velocity_mag", "model_velocity_mag", r"Temporal weighting $|J(u^n_{\mathrm{model}}+\tau^n_\theta)|$"),
        ("temporal_weighting_error_mag", "model_error_mag", r"Temporal weighting $|J(u^n_{\mathrm{model}}+\tau^n_\theta)-u^{n+1}|$"),
        ("1e+4_epochs_current_velocity_mag", "model_velocity_mag", r"1e+4 epochs $|u^n_{\mathrm{model}}|$"),
        ("1e+4_epochs_tau_mag", "model_tau_mag", r"1e+4 epochs $|\tau^n_\theta|$"),
        ("1e+4_epochs_predicted_velocity_mag", "model_velocity_mag", r"1e+4 epochs $|J(u^n_{\mathrm{model}}+\tau^n_\theta)|$"),
        ("1e+4_epochs_error_mag", "model_error_mag", r"1e+4 epochs $|J(u^n_{\mathrm{model}}+\tau^n_\theta)-u^{n+1}|$"),
    ]
    free_scale_keys = {"delta_velocity_mag", "gt_tau_mag", "gt_error_mag", "model_tau_mag", "model_error_mag"}
    row_labels = [
        "Ground Truth",
        "Ground Truth",
        "Trained on u",
        "Trained on u & tau",
        "Temporal weighting",
        "1e+4 epochs",
    ]

    for row_idx, label in enumerate(row_labels):
        y = 1.0 - (row_idx + 0.5) / 6.0
        fig.text(0.015, y, label, rotation=90, va="center", ha="center", fontsize=14, fontweight="bold")

    for ax, (field_key, scale_key, title) in zip(axs.flat, entries, strict=True):
        im = ax.imshow(
            fields[field_key],
            origin="lower",
            extent=(0.0, 1.0, 0.0, 1.0),
            cmap="magma",
            vmin=0.0,
            vmax=None if scale_key in free_scale_keys else scales[scale_key],
        )
        fixed_axes(ax)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    fig.suptitle(
        f"Re = {RE_VALUE} | n = {frame_idx:04d} | t_n = {time_n:.2f} | t_(n+1) = {time_np1:.2f}",
        fontsize=18,
    )
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def compute_scales(
    vx: np.ndarray,
    vy: np.ndarray,
    reconstruction_solve,
    loaded_models: list[dict[str, object]],
) -> dict[str, float]:
    max_start_idx = min(vx.shape[0] - 2, MAX_START_FRAME)
    scales = {
        "velocity_mag": 1.0,
        "del_velocity_mag": 0.0,
        "delta_velocity_mag": 0.0,
        "laplacian_velocity_mag": 0.0,
        "gt_tau_mag": 0.0,
        "gt_error_mag": 0.0,
        "model_velocity_mag": 1.0,
        "model_tau_mag": 0.0,
        "model_error_mag": 0.0,
    }
    current_velocities = {
        item["prefix"]: np.stack([vx[0], vy[0]], axis=0).astype(np.float32)
        for item in loaded_models
    }

    for idx in range(max_start_idx + 1):
        gt_fields = gt_transition_fields(
            vx[idx],
            vy[idx],
            vx[idx + 1],
            vy[idx + 1],
            RE_VALUE,
            reconstruction_solve=reconstruction_solve,
        )
        scales["del_velocity_mag"] = max(scales["del_velocity_mag"], float(np.max(gt_fields["del_velocity_mag"])))
        scales["delta_velocity_mag"] = max(scales["delta_velocity_mag"], float(np.max(gt_fields["delta_velocity_mag"])))
        scales["laplacian_velocity_mag"] = max(scales["laplacian_velocity_mag"], float(np.max(gt_fields["laplacian_velocity_mag"])))
        scales["gt_tau_mag"] = max(scales["gt_tau_mag"], float(np.max(gt_fields["tau_mag"])))
        scales["gt_error_mag"] = max(scales["gt_error_mag"], float(np.max(gt_fields["reconstruction_error_mag"])))

        gt_next = np.stack([vx[idx + 1], vy[idx + 1]], axis=0).astype(np.float32)
        for item in loaded_models:
            model_fields, pred_velocity = model_transition_fields(
                item["model"],
                current_velocities[item["prefix"]],
                gt_next,
                item["prefix"],
            )
            scales["model_tau_mag"] = max(scales["model_tau_mag"], float(np.max(model_fields[f"{item['prefix']}_tau_mag"])))
            scales["model_error_mag"] = max(scales["model_error_mag"], float(np.max(model_fields[f"{item['prefix']}_error_mag"])))
            current_velocities[item["prefix"]] = pred_velocity
        if idx % 5 == 0 or idx == max_start_idx:
            print(f"[Re={RE_VALUE}] scale pass {idx + 1}/{max_start_idx + 1}")

    for key, value in list(scales.items()):
        if value <= 0.0:
            scales[key] = 1.0
    return scales


def export_case() -> dict[str, object]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    case_dir = OUTPUT_ROOT / f"Re{RE_VALUE}"
    case_dir.mkdir(parents=True, exist_ok=True)

    vx, vy, time_values = load_case_state(RE_VALUE)
    reconstruction_solve = build_full_operator_solver_dx_scaled(DT / float(RE_VALUE), vx.shape[-1], DX)

    loaded_models = []
    for item in MODEL_VARIANTS:
        model, metrics, run_dir = load_model(item["slug"])
        loaded_models.append(
            {
                **item,
                "model": model,
                "metrics": metrics,
                "run_dir": run_dir,
                "prefix": item["prefix"],
            }
        )

    scales = compute_scales(vx, vy, reconstruction_solve, loaded_models)
    max_start_idx = min(vx.shape[0] - 2, MAX_START_FRAME)
    current_velocities = {
        item["prefix"]: np.stack([vx[0], vy[0]], axis=0).astype(np.float32)
        for item in loaded_models
    }

    exported = []
    for idx in range(max_start_idx + 1):
        gt_fields = gt_transition_fields(
            vx[idx],
            vy[idx],
            vx[idx + 1],
            vy[idx + 1],
            RE_VALUE,
            reconstruction_solve=reconstruction_solve,
        )
        gt_next = np.stack([vx[idx + 1], vy[idx + 1]], axis=0).astype(np.float32)

        all_fields = dict(gt_fields)
        model_sources = {}
        for item in loaded_models:
            model_fields, pred_velocity = model_transition_fields(
                item["model"],
                current_velocities[item["prefix"]],
                gt_next,
                item["prefix"],
            )
            all_fields.update(model_fields)
            model_sources[item["prefix"]] = "ground_truth" if idx == 0 else "autoregressive_prediction"
            current_velocities[item["prefix"]] = pred_velocity

        output_path = case_dir / f"frame_{idx:04d}.png"
        render_panel(
            all_fields,
            scales,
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
                "model_current_sources": model_sources,
            }
        )
        if idx % 5 == 0 or idx == max_start_idx:
            print(f"[Re={RE_VALUE}] export {idx + 1}/{max_start_idx + 1}")

    metadata = {
        "re_value": RE_VALUE,
        "resolution": RESOLUTION,
        "nu": 1.0 / float(RE_VALUE),
        "dt_between_saved_frames": DT,
        "dx": DX,
        "num_saved_frames": int(vx.shape[0]),
        "num_transition_panels": int(max_start_idx + 1),
        "start_frame_idx": 0,
        "end_frame_idx": int(max_start_idx),
        "dataset_path": str(case_path(RE_VALUE)),
        "reference_panel_folder": str(
            Path(str(repo_path('0. SMOKE_ROLLOUT_U_GT_adding_latent/ldc_n128_operator_sequence_panels_overfit_exact_tau_20260423/Re3200')))
        ),
        "scales": scales,
        "model_variants": [
            {
                "slug": item["slug"],
                "row_label": item["row_label"],
                "description": item["description"],
                "variant_name": item["metrics"]["variant_name"],
                "run_dir": str(item["run_dir"]),
            }
            for item in loaded_models
        ],
        "notes": [
            "Rows 1-2 match the ground-truth operator definitions.",
            "Row 3 is trained on u only.",
            "Row 4 is trained on u and tau.",
            "Row 5 uses temporal weighting.",
            "Row 6 is the 1e+4 epoch temporal-weighting rerun.",
        ],
        "exported_panels": exported,
    }
    (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    manifest = {
        "resolution": RESOLUTION,
        "dt_between_saved_frames": DT,
        "dx": DX,
        "dataset_root": str(DATASET_ROOT),
        "model_root": str(MODEL_ROOT),
        "re_value": RE_VALUE,
        "model_variants": [item["slug"] for item in MODEL_VARIANTS],
    }
    manifest["case"] = export_case()
    (OUTPUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
