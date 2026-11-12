"""Replay the exact-reference LDC operator control in the reference figure.

This is not learned inference: the source tau uses the future reference state.
The default command only reads the compact input and prints a numerical report.
Optional PNG rendering requires a new output directory and never overwrites one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from defense_paths import repo_path
from analysis.flow.ldc.grid_ops import center_v, center_w, build_full_operator_solver
from analysis.flow.ldc.reference_operator_panels import transition_fields

EXPECTED_MAX_ERROR = 5.61802051834613e-8
FROZEN_INPUT_SHA256 = "2e84f26e7f1766e1406395c9e40845c92bd8d26dab45299a5281bb21ebbce129"
DEFAULT_INPUT = "data/paper_replay/flow/ldc/figure_2_6_reference_inputs.npz"
BOTTOM_FIELDS = (
    ("velocity_mag_n", r"$|u^n|$"),
    ("velocity_mag_np1", r"$|u^{n+1}|$"),
    ("delta_velocity_mag", r"$|u^{n+1}-u^n|$"),
    ("tau_mag", r"$|\tau^n|$ (exact target)"),
    ("reconstructed_velocity_mag", r"$|J(u^n+\tau^n)|$"),
    ("reconstruction_error_mag", r"$|J(u^n+\tau^n)-u^{n+1}|$"),
)


def load_inputs(path: Path) -> dict[str, np.ndarray]:
    """Load without pickle; require the original native grid and float32 fields."""
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in source.files}
    required = {
        "reynolds", "resolution", "frame_indices", "dt", "dx", "times",
        "v_faces", "w_faces", "y_aca", "y_afa", "z_aac", "z_aaf",
    }
    missing = required - arrays.keys()
    if missing:
        raise ValueError(f"Missing LDC replay inputs: {sorted(missing)}")
    for key in required:
        if not np.issubdtype(arrays[key].dtype, np.number) or not np.isfinite(arrays[key]).all():
            raise ValueError(f"{key} must contain finite numeric values")
    for key, expected in {"reynolds": 3200, "resolution": 128, "dt": 0.1, "dx": 1 / 128}.items():
        if arrays[key].shape != () or float(arrays[key]) != expected:
            raise ValueError(f"{key} must equal the archived value {expected}")
    if arrays["frame_indices"].shape != (2,) or not np.array_equal(arrays["frame_indices"], [19, 20]):
        raise ValueError("frame_indices must be [19, 20]")
    if arrays["times"].shape != (2,) or not np.allclose(arrays["times"], [1.9, 2.0], rtol=0, atol=1e-12):
        raise ValueError("times must be [1.9, 2.0], using dt=0.1")
    shapes = {"v_faces": (2, 128, 129), "w_faces": (2, 129, 128),
              "y_aca": (128,), "y_afa": (129,), "z_aac": (128,), "z_aaf": (129,)}
    for key, shape in shapes.items():
        if arrays[key].shape != shape:
            raise ValueError(f"{key} must have native shape {shape}, got {arrays[key].shape}")
    for key in ("v_faces", "w_faces"):
        if arrays[key].dtype != np.dtype("float32"):
            raise ValueError(f"{key} must preserve the original float32 arithmetic")
    return arrays


def reconstruct(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Use the shared historical centering, exact-target tau and sparse inverse."""
    vx, vy = center_v(arrays["v_faces"]), center_w(arrays["w_faces"])
    solve = build_full_operator_solver(0.1 / 3200, 128, 1 / 128)
    fields = transition_fields(vx[0], vy[0], vx[1], vy[1], 3200,
                               reconstruction_solve=solve)
    for key, field in fields.items():
        if field.shape != (128, 128) or not np.isfinite(field).all():
            raise ValueError(f"Invalid reconstruction field {key}: expected finite native 128x128")
    return fields


def _validate_top_inputs(arrays: dict[str, np.ndarray]) -> None:
    shapes = {"reference_u_Re1000_final_faces": (128, 129), "ghia_y": (17,)}
    for re in (100, 1000, 3200):
        shapes[f"ghia_u_Re{re}"] = (17,)
        for n in (128, 256):
            shapes[f"profile_y_Re{re}_N{n}"] = (n,)
            shapes[f"profile_u_Re{re}_N{n}"] = (n,)
    for key, shape in shapes.items():
        if key not in arrays or arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Rendering requires finite {key} with shape {shape}")


def render_pngs(arrays: dict[str, np.ndarray], fields: dict[str, np.ndarray],
                output_dir: Path) -> list[str]:
    """Render only PNGs, after validating data and reserving a fresh directory."""
    _validate_top_inputs(arrays)
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    import matplotlib.pyplot as plt

    paths = []
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, BOTTOM_FIELDS):
        vmax = 1.0 if key in {"velocity_mag_n", "velocity_mag_np1", "reconstructed_velocity_mag"} else None
        im = ax.imshow(fields[key], origin="lower", extent=(0, 1, 0, 1),
                       cmap="magma", vmin=0, vmax=vmax)
        ax.set(title=title, xlabel="x", ylabel="y", xlim=(0, 1), ylim=(0, 1))
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    path = output_dir / "ldc_exact_operator_reconstruction.png"
    try:
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)
    paths.append(str(path))

    fig, ax = plt.subplots(figsize=(4.5, 4), constrained_layout=True)
    im = ax.imshow(arrays["reference_u_Re1000_final_faces"], origin="lower",
                   extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-0.6, vmax=1.0)
    ax.set(title="Final reference u, Re = 1000", xlabel="x/L", ylabel="y/L")
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax)
    path = output_dir / "ldc_final_reference_u_Re1000.png"
    try:
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)
    paths.append(str(path))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, constrained_layout=True)
    for ax, re in zip(axes, (100, 1000, 3200)):
        ax.plot(arrays[f"ghia_u_Re{re}"], arrays["ghia_y"], "o", color="black",
                markersize=3, label="Ghia 1982")
        for n, color in ((128, "#1f77b4"), (256, "#d62728")):
            ax.plot(arrays[f"profile_u_Re{re}_N{n}"], arrays[f"profile_y_Re{re}_N{n}"],
                    color=color, linewidth=1.5, label=f"N={n}")
        ax.set(title=f"Re = {re}", xlabel="u(x/L = 0.5, y/L)", xlim=(-0.6, 1.05), ylim=(0, 1))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("y/L")
    axes[0].legend(fontsize=8)
    path = output_dir / "ldc_ghia_profiles.png"
    try:
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)
    paths.append(str(path))
    return paths


def replay(path: Path, *, output_dir: Path | None = None) -> dict:
    path = path.expanduser().resolve()
    arrays = load_inputs(path)
    fields = reconstruct(arrays)
    maximum = float(fields["reconstruction_error_mag"].max())
    matches = bool(np.isclose(maximum, EXPECTED_MAX_ERROR, rtol=1e-5, atol=1e-12))
    hash_matches = hashlib.sha256(path.read_bytes()).hexdigest() == FROZEN_INPUT_SHA256
    report = {
        "scope": "Exact-reference operator control for the reference figure; not learned inference",
        "inputs": str(path),
        "input_sha256_matches_frozen": hash_matches,
        "frozen_verified": hash_matches and matches,
        "trained_checkpoint_required": False,
        "uses_future_reference_state_to_define_tau": True,
        "learned_model_prediction": False,
        "reynolds": 3200, "native_shape": [128, 128], "frame_indices": [19, 20],
        "times": [float(t) for t in arrays["times"]], "dt": 0.1, "dx": 1 / 128,
        "fields_finite": True,
        "expected_max_vector_reconstruction_error": EXPECTED_MAX_ERROR,
        "max_vector_reconstruction_error": maximum,
        "verified_exact_operator_reconstruction": matches,
        "generated_pngs": [],
    }
    if output_dir is not None:
        report["generated_pngs"] = render_pngs(arrays, fields, output_dir)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=repo_path(DEFAULT_INPUT))
    parser.add_argument("--output-dir", type=Path, help="Optional new directory for PNGs; no overwrite")
    args = parser.parse_args(argv)
    try:
        report = replay(args.inputs, output_dir=args.output_dir)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"flow replay: {error}\n")
    print(json.dumps(report, indent=2))
    return 0 if report["frozen_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
