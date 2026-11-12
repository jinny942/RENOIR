from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .oceananigans import DEFAULT_DATASET_DIR


def center_v(v: np.ndarray) -> np.ndarray:
    return 0.5 * (v[:, :, :-1] + v[:, :, 1:])


def center_w(w: np.ndarray) -> np.ndarray:
    return 0.5 * (w[:, :-1, :] + w[:, 1:, :])


def load_ldc_velocity_case(
    re_value: int,
    *,
    resolution: int,
    dataset_root: Path | None = None,
    frame_start: int = 0,
    frame_last: int | None = None,
    cache_root: Path | None = None,
) -> dict[str, np.ndarray | float | int | str]:
    root = DEFAULT_DATASET_DIR if dataset_root is None else Path(dataset_root)
    source_path = root / f"Re={re_value}" / f"N={resolution}" / f"lid_driven_cavity_Re{re_value}_N{resolution}.nc"
    if frame_last is None:
        cache_key = "all"
    else:
        cache_key = str(int(frame_last))
    cache_path = None if cache_root is None else Path(cache_root) / f"Re{re_value}_N{resolution}_frames{int(frame_start)}_{cache_key}.npz"
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            cached = np.load(cache_path)
            state = cached["state"].astype(np.float32)
            time_values = cached["time"].astype(np.float32)
            return {
                "path": str(cache_path),
                "source_path": str(cached["source_path"].item()),
                "state": state,
                "time": time_values,
                "dt": float(time_values[1] - time_values[0]),
                "num_frames": int(state.shape[0]),
                "frame_start": int(frame_start),
                "frame_last": int(frame_start + state.shape[0] - 1),
            }

    with h5py.File(source_path, "r") as handle:
        num_total_frames = int(handle["time"].shape[0])
        resolved_frame_last = num_total_frames - 1 if frame_last is None else min(int(frame_last), num_total_frames - 1)
        if int(frame_start) < 0 or int(frame_start) > resolved_frame_last:
            raise ValueError(f"invalid frame window: frame_start={frame_start}, frame_last={resolved_frame_last}")
        frame_slice = slice(int(frame_start), resolved_frame_last + 1)
        time_values = np.asarray(handle["time"][frame_slice], dtype=np.float32)
        v = np.asarray(handle["v"][frame_slice], dtype=np.float32)
        w = np.asarray(handle["w"][frame_slice], dtype=np.float32)

    vx = center_v(v)
    vy = center_w(w)
    state = np.stack([vx, vy], axis=1).astype(np.float32)

    if cache_path is not None:
        np.savez_compressed(
            cache_path,
            state=state,
            time=time_values,
            source_path=np.asarray(str(source_path)),
        )
        path_value = str(cache_path)
    else:
        path_value = str(source_path)

    return {
        "path": path_value,
        "source_path": str(source_path),
        "state": state,
        "time": time_values,
        "dt": float(time_values[1] - time_values[0]),
        "num_frames": int(state.shape[0]),
        "frame_start": int(frame_start),
        "frame_last": int(frame_start + state.shape[0] - 1),
    }


def build_window_start_indices(frame_start: int, frame_last: int) -> np.ndarray:
    if frame_last <= frame_start:
        raise ValueError("frame_last must be greater than frame_start")
    return np.arange(int(frame_start), int(frame_last), dtype=np.int64)


def shared_split_indices(start_indices: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "train": start_indices.copy(),
        "val": start_indices.copy(),
        "test": start_indices.copy(),
    }


def random_split_indices(num_starts: int, seed: int) -> dict[str, np.ndarray]:
    generator = np.random.default_rng(seed)
    perm = generator.permutation(num_starts)
    train_count = int(math.floor(0.8 * num_starts))
    val_count = int(math.floor(0.1 * num_starts))
    test_count = num_starts - train_count - val_count
    return {
        "train": np.sort(perm[:train_count]),
        "val": np.sort(perm[train_count:train_count + val_count]),
        "test": np.sort(perm[train_count + val_count:train_count + val_count + test_count]),
    }


def channel_stats(state: np.ndarray, train_indices: np.ndarray, *, include_next_state: bool = False) -> tuple[np.ndarray, np.ndarray]:
    train_states = state[train_indices]
    if include_next_state:
        train_states = np.concatenate([train_states, state[train_indices + 1]], axis=0)
    mean = train_states.mean(axis=(0, 2, 3), keepdims=True)
    std = train_states.std(axis=(0, 2, 3), keepdims=True)
    std = np.clip(std, 1.0e-6, None)
    return mean.astype(np.float32), std.astype(np.float32)


class RawNextFrameVelocityDataset(Dataset):
    def __init__(self, state: np.ndarray, start_indices: np.ndarray):
        self.inputs = torch.from_numpy(state[start_indices].astype(np.float32))
        self.targets = torch.from_numpy(state[start_indices + 1].astype(np.float32))
        self.time_indices = torch.from_numpy(start_indices.astype(np.int64))

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.targets[idx], self.time_indices[idx]


class NormalizedNextFrameVelocityDataset(Dataset):
    def __init__(self, state: np.ndarray, start_indices: np.ndarray, mean: np.ndarray, std: np.ndarray):
        self.inputs_norm = torch.from_numpy(((state[start_indices] - mean) / std).astype(np.float32))
        self.inputs_phys = torch.from_numpy(state[start_indices].astype(np.float32))
        self.targets_phys = torch.from_numpy(state[start_indices + 1].astype(np.float32))
        self.time_indices = torch.from_numpy(start_indices.astype(np.int64))

    def __len__(self) -> int:
        return self.inputs_norm.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.inputs_norm[idx],
            self.inputs_phys[idx],
            self.targets_phys[idx],
            self.time_indices[idx],
        )


def build_dataloaders(
    datasets: dict[str, Dataset],
    *,
    batch_size: int,
    pin_memory: bool,
) -> dict[str, DataLoader]:
    return {
        split_name: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=0,
            pin_memory=pin_memory,
        )
        for split_name, dataset in datasets.items()
    }
