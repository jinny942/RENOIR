from __future__ import annotations

from defense_paths import repo_path, data_path

import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DATASET_ROOT = Path(
    str(data_path('ldc', ''))
)
OUTPUT_ROOT = Path(
    str(repo_path('0. SMOKE_ROLLOUT_U_GT_adding_latent/ldc_n128_velocity_pictures_20260423'))
)
RE_VALUES = (100, 400, 1000, 3200)
RESOLUTION = 128


from analysis.flow.ldc.grid_ops import center_v, center_w







def case_path(re_value: int) -> Path:
    return DATASET_ROOT / f"Re={re_value}" / f"N={RESOLUTION}" / f"lid_driven_cavity_Re{re_value}_N{RESOLUTION}.nc"


def select_frames(num_frames: int) -> list[int]:
    indices = sorted({0, num_frames // 2, num_frames - 1})
    return indices


def plot_velocity_snapshot(
    vx: np.ndarray,
    vy: np.ndarray,
    *,
    re_value: int,
    time_value: float,
    frame_idx: int,
    output_path: Path,
) -> None:
    speed = np.sqrt(vx**2 + vy**2)
    grid = np.linspace(0.0, 1.0, vx.shape[0], dtype=np.float32)

    fig, ax = plt.subplots(figsize=(7.5, 6.2), constrained_layout=True)
    im = ax.imshow(
        speed,
        origin="lower",
        cmap="magma",
        extent=(0.0, 1.0, 0.0, 1.0),
        vmin=0.0,
        vmax=1.0,
    )
    ax.streamplot(grid, grid, vx, vy, density=1.2, color="white", linewidth=0.55, arrowsize=0.7)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(x=0.0, y=0.0)
    ax.set_title(f"LDC velocity |u| with streamlines | Re={re_value} | frame={frame_idx} | t={time_value:.1f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, label="|u|")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def export_case(re_value: int) -> dict[str, object]:
    path = case_path(re_value)
    case_output_dir = OUTPUT_ROOT / f"Re{re_value}"
    case_output_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "r") as handle:
        time_values = np.asarray(handle["time"][:], dtype=np.float32)
        v = np.asarray(handle["v"][:], dtype=np.float32)
        w = np.asarray(handle["w"][:], dtype=np.float32)
        interval = float(np.asarray(handle.attrs["interval"]).reshape(-1)[0])

    vx_all = center_v(v)
    vy_all = center_w(w)
    frame_indices = select_frames(len(time_values))
    exported = []

    for frame_idx in frame_indices:
        time_value = float(time_values[frame_idx])
        filename = f"velocity_frame{frame_idx:04d}_t{time_value:05.1f}.png"
        output_path = case_output_dir / filename
        plot_velocity_snapshot(
            vx_all[frame_idx],
            vy_all[frame_idx],
            re_value=re_value,
            time_value=time_value,
            frame_idx=frame_idx,
            output_path=output_path,
        )
        exported.append(
            {
                "frame_idx": frame_idx,
                "time": time_value,
                "path": str(output_path),
            }
        )

    case_metadata = {
        "re_value": re_value,
        "resolution": RESOLUTION,
        "nu": 1.0 / float(re_value),
        "dt_between_saved_frames": float(time_values[1] - time_values[0]),
        "interval_attribute": interval,
        "num_frames": int(len(time_values)),
        "dataset_path": str(path),
        "exported_frames": exported,
    }
    (case_output_dir / "metadata.json").write_text(json.dumps(case_metadata, indent=2), encoding="utf-8")
    return case_metadata


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "resolution": RESOLUTION,
        "dataset_root": str(DATASET_ROOT),
        "cases": [export_case(re_value) for re_value in RE_VALUES],
    }
    (OUTPUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
