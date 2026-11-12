from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from .generic import TemporalPropertyDataset


def _default_validation_root() -> Path:
    env_value = os.environ.get("OCEANANIGANS_VALIDATION_DIR")
    if env_value:
        return Path(env_value).expanduser().resolve()

    repo_root = Path(__file__).resolve().parents[1]
    search_roots: list[Path] = []
    for ancestor in [repo_root.parent, repo_root.parent.parent, repo_root.parent.parent.parent]:
        resolved = ancestor.resolve()
        if resolved not in search_roots:
            search_roots.append(resolved)

    candidates: list[Path] = []
    for root in search_roots:
        candidates.extend(
            [
                root / "5_OCEANANIGANS" / "Oceananigans.jl" / "validation" / "lid_driven_cavity",
                root / "OCEANANIGANS" / "Oceananigans.jl" / "validation" / "lid_driven_cavity",
                root / "Desktop" / "5_OCEANANIGANS" / "Oceananigans.jl" / "validation" / "lid_driven_cavity",
                root / "Desktop" / "OCEANANIGANS" / "Oceananigans.jl" / "validation" / "lid_driven_cavity",
                root / "LDC_oceananigans" / "Oceananigans.jl" / "validation" / "lid_driven_cavity",
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


DEFAULT_OCEANANIGANS_VALIDATION_DIR = _default_validation_root()
DEFAULT_OCEANANIGANS_DATASET_DIR = DEFAULT_OCEANANIGANS_VALIDATION_DIR / "DATASET"
DEFAULT_DATASET_DIR = DEFAULT_OCEANANIGANS_DATASET_DIR
DEFAULT_LOADER_ROOT = Path(__file__).resolve().parents[1]
RE_FOLDER_PATTERN = re.compile(r"Re=(?P<re>\d+)$")
N_FOLDER_PATTERN = re.compile(r"N=(?P<n>\d+)$")
ZETA_DATASET = "ζ"
PRESSURE_DATASET_CANDIDATES = ("p_total", "pNHS")


def discover_oceananigans_dataset_cases(
    dataset_dir: Path | str = DEFAULT_OCEANANIGANS_DATASET_DIR,
) -> dict[int, dict[str, object]]:
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Oceananigans DATASET directory not found: {dataset_dir}")

    cases: dict[int, dict[str, object]] = {}
    for path in sorted(dataset_dir.glob("Re=*/N=*/lid_driven_cavity_*.nc")):
        re_match = RE_FOLDER_PATTERN.fullmatch(path.parent.parent.name)
        n_match = N_FOLDER_PATTERN.fullmatch(path.parent.name)
        if re_match is None or n_match is None:
            continue
        reynolds = int(re_match.group("re"))
        resolution = int(n_match.group("n"))
        with h5py.File(path, "r") as handle:
            timesteps = int(handle["time"].shape[0])
            grid_shape = (int(handle["z_aac"].shape[0]), int(handle["y_aca"].shape[0]))
            time_range = (float(handle["time"][0]), float(handle["time"][timesteps - 1]))
        case = cases.setdefault(reynolds, {"reynolds": reynolds, "resolutions": {}})
        case["resolutions"][resolution] = {
            "path": path,
            "resolution": resolution,
            "timesteps": timesteps,
            "grid_shape": grid_shape,
            "time_range": time_range,
        }

    if not cases:
        raise FileNotFoundError(f"No Oceananigans DATASET netCDF files found under {dataset_dir}")

    for case in cases.values():
        available_resolutions = tuple(sorted(case["resolutions"]))
        case["available_resolutions"] = available_resolutions
        case["default_resolution"] = available_resolutions[-1]
    return cases


def _resolve_resolution(case: dict[str, object], resolution: int | None) -> int:
    available = tuple(case["available_resolutions"])
    if resolution is None:
        return int(case["default_resolution"])
    resolution = int(resolution)
    if resolution not in case["resolutions"]:
        choices = ", ".join(str(value) for value in available)
        raise KeyError(
            f"Resolution N={resolution} is unavailable for Re={case['reynolds']}. Available resolutions: {choices}"
        )
    return resolution


def _center_v(v_face_y: np.ndarray) -> np.ndarray:
    return 0.5 * (v_face_y[:, 1:] + v_face_y[:, :-1])


def _center_w(w_face_z: np.ndarray) -> np.ndarray:
    return 0.5 * (w_face_z[1:, :] + w_face_z[:-1, :])


def _center_zeta(zeta_face_yz: np.ndarray) -> np.ndarray:
    return 0.25 * (
        zeta_face_yz[1:, 1:]
        + zeta_face_yz[1:, :-1]
        + zeta_face_yz[:-1, 1:]
        + zeta_face_yz[:-1, :-1]
    )


def _normalize_timestep(timestep: int, total_timesteps: int) -> int:
    if timestep < 0:
        timestep += total_timesteps
    if not 0 <= timestep < total_timesteps:
        raise IndexError(f"Timestep {timestep} is out of range for 0..{total_timesteps - 1}")
    return timestep


def load_oceananigans_dataset_snapshot(
    reynolds: int,
    timestep: int,
    resolution: int | None = None,
    dataset_dir: Path | str = DEFAULT_OCEANANIGANS_DATASET_DIR,
) -> dict[str, object]:
    cases = discover_oceananigans_dataset_cases(dataset_dir)
    reynolds = int(reynolds)
    case = cases[reynolds]
    resolution = _resolve_resolution(case, resolution)
    record = case["resolutions"][resolution]

    with h5py.File(record["path"], "r") as handle:
        times = np.asarray(handle["time"][:], dtype=np.float64)
        timestep = _normalize_timestep(int(timestep), times.size)
        x_coords = np.asarray(handle["y_aca"][:], dtype=np.float64)
        y_coords = np.asarray(handle["z_aac"][:], dtype=np.float64)
        u_centered = _center_v(np.asarray(handle["v"][timestep], dtype=np.float64))
        v_centered = _center_w(np.asarray(handle["w"][timestep], dtype=np.float64))
        zeta_centered = _center_zeta(np.asarray(handle[ZETA_DATASET][timestep], dtype=np.float64))
        pressure_name = None
        pressure_centered = None
        for candidate in PRESSURE_DATASET_CANDIDATES:
            if candidate in handle:
                pressure_name = candidate
                pressure_centered = np.asarray(handle[candidate][timestep], dtype=np.float64)
                break

    u = np.flipud(u_centered)
    v = np.flipud(v_centered)
    zeta = np.flipud(zeta_centered)
    p = None if pressure_centered is None else np.flipud(pressure_centered)
    x_grid = np.tile(x_coords, (y_coords.size, 1))
    y_grid = np.flipud(np.tile(y_coords[:, None], (1, x_coords.size)))
    return {
        "reynolds": reynolds,
        "resolution": resolution,
        "available_resolutions": case["available_resolutions"],
        "default_resolution": case["default_resolution"],
        "timestep": timestep,
        "time_value": float(times[timestep]),
        "timesteps": int(times.size),
        "grid_shape": u.shape,
        "x": x_grid,
        "y": y_grid,
        "u": u,
        "v": v,
        "p": p,
        "pressure_name": pressure_name,
        "zeta": zeta,
        "path": record["path"],
        "time_range": record["time_range"],
    }


@dataclass(frozen=True)
class Snapshot2D:
    reynolds: int
    timestep: int
    u: np.ndarray
    v: np.ndarray
    p: np.ndarray | None


class LidDrivenCavityDataLoader:
    """Minimal local loader for the Oceananigans DATASET cavity files."""

    def __init__(
        self,
        dataset: str = "oceananigans_dataset",
        dataset_dir: Path | str | None = None,
        resolution: int | None = None,
    ) -> None:
        dataset = dataset.lower()
        if dataset == "oceananigans":
            dataset = "oceananigans_dataset"
        if dataset != "oceananigans_dataset":
            raise ValueError("Local RENOIR loader only supports dataset='oceananigans_dataset'.")
        self.dataset = dataset
        self.dataset_dir = Path(DEFAULT_OCEANANIGANS_DATASET_DIR if dataset_dir is None else dataset_dir)
        self.resolution = None if resolution is None else int(resolution)
        self._case_index = discover_oceananigans_dataset_cases(self.dataset_dir)

    def available_reynolds(self) -> tuple[int, ...]:
        return tuple(sorted(self._case_index))

    def available_resolutions(self, reynolds: int) -> tuple[int, ...]:
        case = self._case_record(reynolds)
        return tuple(case["available_resolutions"])

    def _case_record(self, reynolds: int) -> dict[str, object]:
        reynolds = int(reynolds)
        try:
            return self._case_index[reynolds]
        except KeyError as exc:
            choices = ", ".join(str(value) for value in self.available_reynolds())
            raise KeyError(
                f"Oceananigans DATASET Re={reynolds} is unavailable. Available cases: {choices}"
            ) from exc

    def _resolve_resolution(self, reynolds: int, resolution: int | None) -> int:
        case = self._case_record(reynolds)
        available = tuple(case["available_resolutions"])
        if resolution is None:
            if self.resolution is not None and self.resolution in case["resolutions"]:
                return int(self.resolution)
            return int(case["default_resolution"])
        resolution = int(resolution)
        if resolution not in case["resolutions"]:
            choices = ", ".join(str(value) for value in available)
            raise KeyError(
                f"Resolution N={resolution} is unavailable for Re={reynolds}. Available resolutions: {choices}"
            )
        return resolution

    def _pressure_status(self, reynolds: int, resolution: int | None = None) -> tuple[bool, str | None]:
        case = self._case_record(reynolds)
        resolved_resolution = self._resolve_resolution(reynolds, resolution)
        record = case["resolutions"][resolved_resolution]
        with h5py.File(record["path"], "r") as handle:
            for candidate in PRESSURE_DATASET_CANDIDATES:
                if candidate in handle:
                    return True, candidate
        return False, None

    def case_metadata(self, reynolds: int, resolution: int | None = None) -> dict[str, object]:
        case = self._case_record(reynolds)
        resolved_resolution = self._resolve_resolution(reynolds, resolution)
        record = case["resolutions"][resolved_resolution]
        has_pressure, pressure_name = self._pressure_status(reynolds, resolved_resolution)
        return {
            "dataset": self.dataset,
            "reynolds": int(reynolds),
            "resolution": resolved_resolution,
            "default_resolution": case["default_resolution"],
            "available_resolutions": case["available_resolutions"],
            "path": record["path"],
            "timesteps": record["timesteps"],
            "grid_shape": record["grid_shape"],
            "stored_fields": ("u", "v", "p") if has_pressure else ("u", "v"),
            "pressure_available": has_pressure,
            "pressure_field": pressure_name,
            "time_range": record["time_range"],
            "mapped_from": {"u": "Oceananigans v", "v": "Oceananigans w", "p": pressure_name},
        }

    def case_path(self, reynolds: int, resolution: int | None = None) -> Path:
        case = self._case_record(reynolds)
        return Path(case["resolutions"][self._resolve_resolution(reynolds, resolution)]["path"])

    def load_snapshot(
        self,
        reynolds: int,
        timestep: int,
        require_pressure: bool = False,
        resolution: int | None = None,
    ) -> Snapshot2D:
        snapshot = load_oceananigans_dataset_snapshot(
            reynolds=reynolds,
            timestep=timestep,
            resolution=self._resolve_resolution(reynolds, resolution),
            dataset_dir=self.dataset_dir,
        )
        if require_pressure and snapshot["p"] is None:
            raise ValueError("Pressure is not stored in the Oceananigans DATASET files for this case.")
        return Snapshot2D(
            reynolds=int(reynolds),
            timestep=int(snapshot["timestep"]),
            u=snapshot["u"],
            v=snapshot["v"],
            p=snapshot["p"],
        )

    def load_uvp(
        self,
        reynolds: int,
        timestep: int,
        require_pressure: bool = False,
        resolution: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        snapshot = self.load_snapshot(reynolds, timestep, require_pressure=require_pressure, resolution=resolution)
        return snapshot.u, snapshot.v, snapshot.p


def load_uvp(
    reynolds: int,
    timestep: int,
    *,
    dataset: str = "oceananigans_dataset",
    dataset_dir: Path | str | None = None,
    resolution: int | None = None,
    require_pressure: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    loader = LidDrivenCavityDataLoader(dataset=dataset, dataset_dir=dataset_dir, resolution=resolution)
    return loader.load_uvp(reynolds, timestep, require_pressure=require_pressure, resolution=resolution)


def build_oceananigans_loader(loader_root: Path | str, dataset_dir: Path | str, resolution: int):
    del loader_root
    return LidDrivenCavityDataLoader(dataset="oceananigans_dataset", dataset_dir=Path(dataset_dir), resolution=resolution)


def load_oceananigans_case(
    loader,
    reynolds: int,
    resolution: int,
    *,
    include_dummy_pressure: bool = False,
    max_steps: int | None = None,
    demean_pressure: bool = False,
) -> Dict[str, Any]:
    metadata = loader.case_metadata(reynolds, resolution=resolution)
    path = Path(metadata["path"])
    with h5py.File(path, "r") as handle:
        times = np.asarray(handle["time"][:], dtype=np.float32)
        if max_steps is not None:
            times = times[:max_steps]
        num_steps = times.shape[0]
        v_face_y = np.asarray(handle["v"][:num_steps], dtype=np.float32)
        w_face_z = np.asarray(handle["w"][:num_steps], dtype=np.float32)
        pressure_name = None
        pressure = None
        for candidate in PRESSURE_DATASET_CANDIDATES:
            if candidate in handle:
                pressure_name = candidate
                pressure = np.asarray(handle[candidate][:num_steps], dtype=np.float32)
                break

    u_centered = 0.5 * (v_face_y[:, :, 1:] + v_face_y[:, :, :-1])
    v_centered = 0.5 * (w_face_z[:, 1:, :] + w_face_z[:, :-1, :])
    u = np.flip(u_centered, axis=1).copy()
    v = np.flip(v_centered, axis=1).copy()
    components = [u, v]
    component_names = ["ux", "uy"]
    if pressure is not None:
        pressure_centered = np.flip(pressure, axis=1).copy()
        if demean_pressure:
            pressure_centered = pressure_centered - pressure_centered.mean(axis=(1, 2), keepdims=True)
            if pressure_name is not None:
                pressure_name = f"{pressure_name}_demeaned"
        components.append(pressure_centered)
        component_names.append("p")
    elif include_dummy_pressure:
        components.append(np.zeros_like(u, dtype=np.float32))
        component_names.append("p_dummy")

    fields = torch.from_numpy(np.stack(components, axis=1)).float()
    times_t = torch.from_numpy(times).float()
    conditioning = torch.full(
        (fields.shape[0], 1, fields.shape[-2], fields.shape[-1]),
        1.0 / float(reynolds),
        dtype=torch.float32,
    )
    return {
        "reynolds": torch.tensor(float(reynolds)),
        "resolution": torch.tensor(float(resolution)),
        "fields": fields,
        "times": times_t,
        "conditioning": conditioning,
        "component_names": component_names,
        "pressure_available": pressure is not None,
        "pressure_name": pressure_name,
        "pressure_demeaned": bool(demean_pressure and pressure is not None),
        "time_range": metadata["time_range"],
        "path": path,
    }


def split_case_for_train_val(case: Dict[str, Any], train_fraction: float) -> tuple[Dict[str, Any], Dict[str, Any]]:
    fields = case["fields"]
    times = case["times"]
    conditioning = case["conditioning"]
    total_frames = int(fields.shape[0])
    total_transitions = total_frames - 1
    train_transitions = int(round(total_transitions * train_fraction))
    train_transitions = max(1, min(train_transitions, total_transitions - 1))
    split_frame = train_transitions
    train_case = {
        **case,
        "fields": fields[: split_frame + 1].clone(),
        "times": times[: split_frame + 1].clone(),
        "conditioning": conditioning[: split_frame + 1].clone(),
    }
    val_case = {
        **case,
        "fields": fields[split_frame:].clone(),
        "times": times[split_frame:].clone(),
        "conditioning": conditioning[split_frame:].clone(),
    }
    return train_case, val_case


def global_time_scale(cases: Sequence[Dict[str, Any]]) -> float:
    max_abs = 1.0
    for case in cases:
        max_abs = max(max_abs, float(case["times"].abs().max().item()))
    return max_abs


def build_temporal_dataset(
    cases: Sequence[Dict[str, Any]],
    *,
    time_normalize_by: float,
    rollout_horizon: int = 0,
) -> Dataset:
    datasets: List[Dataset] = []
    for case in cases:
        datasets.append(build_case_temporal_dataset(case, time_normalize_by=time_normalize_by, rollout_horizon=rollout_horizon))
    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)


def build_case_temporal_dataset(
    case: Dict[str, Any],
    *,
    time_normalize_by: float,
    rollout_horizon: int = 0,
) -> Dataset:
    time = case["times"].unsqueeze(0) if bool(case.get("use_time_conditioning", True)) else None
    conditioning = case.get("conditioning")
    conditioning = None if conditioning is None else conditioning.unsqueeze(0)
    output_conditioning = case.get("output_conditioning")
    output_conditioning = None if output_conditioning is None else output_conditioning.unsqueeze(0)
    return TemporalPropertyDataset(
        fields=case["fields"].unsqueeze(0),
        time=time,
        conditioning=conditioning,
        output_conditioning=output_conditioning,
        include_coords=bool(case.get("include_coords", True)),
        time_normalize_by=time_normalize_by,
        rollout_horizon=rollout_horizon,
    )


def dataset_sample(dataset: Dataset) -> Dict[str, torch.Tensor]:
    if isinstance(dataset, ConcatDataset):
        return dataset.datasets[0][0]
    return dataset[0]


def transition_count(case: Dict[str, Any]) -> int:
    return max(int(case["fields"].shape[0]) - 1, 0)


__all__ = [
    "DEFAULT_DATASET_DIR",
    "DEFAULT_LOADER_ROOT",
    "DEFAULT_OCEANANIGANS_DATASET_DIR",
    "DEFAULT_OCEANANIGANS_VALIDATION_DIR",
    "LidDrivenCavityDataLoader",
    "PRESSURE_DATASET_CANDIDATES",
    "Snapshot2D",
    "build_oceananigans_loader",
    "build_case_temporal_dataset",
    "build_temporal_dataset",
    "dataset_sample",
    "discover_oceananigans_dataset_cases",
    "global_time_scale",
    "load_oceananigans_case",
    "load_oceananigans_dataset_snapshot",
    "load_uvp",
    "split_case_for_train_val",
    "transition_count",
]
