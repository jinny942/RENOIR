from __future__ import annotations

import json

import numpy as np

from .common import DATA, apply_A_poiseuille_channel, ensure_dirs, write_csv, write_json


def poiseuille_exact_U(theta: float, y_plot: np.ndarray, n_terms: int = 1000) -> np.ndarray:
    y_plot = np.asarray(y_plot, dtype=np.float64)
    y_exact = 2.0 * y_plot - 1.0
    if float(theta) <= 0.0:
        return np.zeros_like(y_exact)
    steady = 1.5 * (1.0 - y_exact * y_exact)
    m = np.arange(int(n_terms), dtype=np.float64)[:, None]
    n = 2.0 * m + 1.0
    sign = np.where((m.astype(np.int64) % 2) == 0, 1.0, -1.0)
    terms = (
        sign
        / (n**3)
        * np.cos(n * np.pi * y_exact[None, :] / 2.0)
        * np.exp(-(n**2) * np.pi**2 * float(theta) / 4.0)
    )
    return steady - 48.0 / (np.pi**3) * np.sum(terms, axis=0)


def poiseuille_specs() -> list[dict[str, float | str]]:
    rho = 1000.0
    mu = 1.0e-3
    nu = mu / rho
    h = 0.10
    re_target = 200.0
    u_ref = re_target * nu / h
    return [
        {
            "case_name": "case_poiseuille_Re200_baseline",
            "rho": rho,
            "mu": mu,
            "nu": nu,
            "h": h,
            "Re_target": re_target,
            "U_ref": u_ref,
            "Re": u_ref * h / nu,
            "dpdx": -3.0 * mu * u_ref / (h * h),
            "theta_end": 1.0,
        }
    ]


def startup_poiseuille(spec: dict[str, float | str], steps: int, n_terms: int = 1000) -> tuple[np.ndarray, dict]:
    nx = ny = 128
    y = np.linspace(0.0, 1.0, ny)
    theta_end = float(spec["theta_end"])
    dtheta = theta_end / float(max(int(steps) - 1, 1))
    theta = dtheta * np.arange(0, int(steps), dtype=np.float64)
    state = np.zeros((steps, 2, ny, nx), dtype=np.float32)
    for t_idx, theta_now in enumerate(theta):
        profile = poiseuille_exact_U(float(theta_now), y, n_terms=int(n_terms))
        state[t_idx, 0] = profile[:, None]
    meta = {
        **spec,
        "dt": float(dtheta),
        "lambda_T": float(0.25 * dtheta),
        "dx": 1 / nx,
        "dy": 1 / (ny - 1),
        "n_terms": int(n_terms),
        "num_time_frames": int(steps),
        "frame_policy": "t_over_T=0.000_to_1.000_including_zero_frame_for_1001_frames",
        "velocity_units": "dimensionless_u_over_steady_mean_U_ref",
        "t_over_T_values": theta.tolist(),
        "theta_values": theta.tolist(),
        "data_source": "analytic unsteady plane Poiseuille startup Fourier solution",
    }
    return state, meta


def main() -> None:
    ensure_dirs()
    cases = poiseuille_specs()
    steps = 1001
    states = []
    metas = []
    tau_all = []
    rhs_all = []
    for case_id, spec in enumerate(cases):
        state, meta = startup_poiseuille(spec, steps)
        alpha = float(meta["lambda_T"])
        tau = []
        rhs = []
        for t in range(steps - 1):
            r = apply_A_poiseuille_channel(state[t + 1], alpha, dy_scaled=True)
            rhs.append(r)
            tau.append(r - state[t])
        states.append(state)
        tau_all.append(np.stack(tau).astype(np.float32))
        rhs_all.append(np.stack(rhs).astype(np.float32))
        metas.append(
            {
                "case_id": case_id,
                **meta,
                "operator": "poiseuille_channel_1d_dirichlet_y_resolvent",
                "T": steps,
                "split": "case/time deterministic",
            }
        )
    out_dir = DATA / "poiseuille_128"
    np.savez_compressed(
        out_dir / "poiseuille_128.npz",
        u=np.stack(states),
        exact_tau=np.stack(tau_all),
        exact_rhs=np.stack(rhs_all),
        params=np.asarray([[m["nu"], m["Re"], m["U_ref"], m["dt"], m["dx"], m["dy"], m["lambda_T"]] for m in metas], dtype=np.float64),
    )
    write_csv(out_dir / "metadata.csv", metas)
    write_json(out_dir / "metadata.json", metas)
    print(json.dumps({"cases": len(cases), "path": str(out_dir / "poiseuille_128.npz")}, indent=2))


if __name__ == "__main__":
    main()
