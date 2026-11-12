from __future__ import annotations

from pathlib import Path
import re

import h5py
import numpy as np

from .oceananigans import DEFAULT_OCEANANIGANS_DATASET_DIR


DEFAULT_DATASET_DIR = DEFAULT_OCEANANIGANS_DATASET_DIR
DEFAULT_GHIA_PATH = Path(__file__).resolve().parents[1] / "ghia.txt"
GHIA_RE_ORDER = (100, 400, 1000, 3200, 5000, 7500, 10000)
RE_FOLDER_PATTERN = re.compile(r"Re=(?P<re>\d+)$")
N_FOLDER_PATTERN = re.compile(r"N=(?P<n>\d+)$")


def parse_ghia_u_table(path: Path) -> dict[int, dict[str, np.ndarray]]:
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            pieces = stripped.split()
            if len(pieces) != 8:
                continue
            rows.append([float(value) for value in pieces])

    if not rows:
        raise ValueError(f"No numeric Ghia rows found in {path}")

    table = np.asarray(rows, dtype=np.float64)
    y = table[:, 0]
    data: dict[int, dict[str, np.ndarray]] = {}
    for column, reynolds in enumerate(GHIA_RE_ORDER, start=1):
        data[reynolds] = {
            "y": y.copy(),
            "u": table[:, column].copy(),
        }
    return data


def discover_case_files(dataset_dir: Path) -> dict[tuple[int, int], Path]:
    cases: dict[tuple[int, int], Path] = {}
    for path in sorted(dataset_dir.glob("Re=*/N=*/lid_driven_cavity_*.nc")):
        re_match = RE_FOLDER_PATTERN.fullmatch(path.parent.parent.name)
        n_match = N_FOLDER_PATTERN.fullmatch(path.parent.name)
        if re_match is None or n_match is None:
            continue
        cases[(int(re_match.group("re")), int(n_match.group("n")))] = path

    if not cases:
        raise FileNotFoundError(
            f"No lid_driven_cavity_Re*_N*.nc files found under {dataset_dir}"
        )

    return cases


def load_centerline(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as handle:
        z_center = np.asarray(handle["z_aac"][:], dtype=np.float64)
        y_faces = np.asarray(handle["y_afa"][:], dtype=np.float64)
        v = np.asarray(handle["v"][-1], dtype=np.float64)

    y_index = int(np.argmin(np.abs(y_faces - 0.5)))
    u_line = v[:, y_index]
    return z_center, u_line
