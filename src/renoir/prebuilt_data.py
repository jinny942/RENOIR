from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from .models.renoir_core import (
        RenoirConfig,
        make_single_time_features,
        single_phase_direct_features,
        two_phase_direct_features,
    )
except ImportError:
    from renoir.models.renoir_core import (
        RenoirConfig,
        make_single_time_features,
        single_phase_direct_features,
        two_phase_direct_features,
    )


Tensor = torch.Tensor


def _load_payload(path: str | Path) -> Dict[str, Any]:
    src = Path(path)
    if src.suffix in {".pt", ".pth"}:
        payload = torch.load(src, map_location="cpu", weights_only=False)
    elif src.suffix == ".npz":
        with np.load(src, allow_pickle=True) as data:
            payload = {key: data[key] for key in data.files}
    else:
        raise ValueError(f"unsupported data file: {src}")
    if isinstance(payload, torch.Tensor):
        return {"state": payload}
    if not isinstance(payload, dict):
        raise TypeError(f"expected dict-like payload, got {type(payload)!r}")
    return payload


def _to_tensor(value: Any) -> Optional[Tensor]:
    if value is None:
        return None
    tensor = torch.as_tensor(value)
    if tensor.dtype.is_floating_point:
        return tensor.float()
    return tensor


def _pick(payload: Dict[str, Any], *keys: str) -> Optional[Any]:
    for key in keys:
        if key in payload:
            return payload[key]
    return None


def _ensure_sequence_tensor(tensor: Tensor, channels: int, name: str) -> Tensor:
    if tensor.dim() == 4:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 5:
        raise ValueError(f"{name} must have shape [B,T,C,H,W] or [T,C,H,W], got {tuple(tensor.shape)}")
    if tensor.shape[2] != channels:
        raise ValueError(
            f"{name} channel dimension must be {channels}, got {tensor.shape[2]}"
        )
    return tensor.float()


def _ensure_feature_tensor(tensor: Optional[Tensor]) -> Optional[Tensor]:
    if tensor is None:
        return None
    if tensor.dim() == 4:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 5:
        raise ValueError(
            f"features must have shape [B,T,F,H,W] or [T,F,H,W], got {tuple(tensor.shape)}"
        )
    return tensor.float()


def _ensure_time_tensor(times: Optional[Tensor], batch: int, steps: int, config: RenoirConfig) -> Tensor:
    if times is None:
        base = torch.arange(steps, dtype=torch.float32) * config.dt
        return base.unsqueeze(0).expand(batch, -1).clone()
    if times.dim() == 1:
        if times.shape[0] != steps:
            raise ValueError(f"time length must be {steps}, got {times.shape[0]}")
        times = times.unsqueeze(0).expand(batch, -1).clone()
    if times.dim() != 2:
        raise ValueError(f"time must have shape [B,T] or [T], got {tuple(times.shape)}")
    if times.shape == (1, steps) and batch > 1:
        times = times.expand(batch, -1).clone()
    if times.shape != (batch, steps):
        raise ValueError(f"time shape must be {(batch, steps)}, got {tuple(times.shape)}")
    return times.float()


class SinglePhaseTransitionDataset(Dataset):
    def __init__(
        self,
        states: Tensor,
        config: Optional[RenoirConfig] = None,
        features: Optional[Tensor] = None,
        times: Optional[Tensor] = None,
        step: int = 1,
        time_normalize_by: Optional[float] = None,
    ) -> None:
        self.config = config or RenoirConfig()
        self.states = _ensure_sequence_tensor(states, 2, "states")
        self.features = _ensure_feature_tensor(features)
        self.step = step
        self.num_sequences, self.num_steps = self.states.shape[:2]
        if self.num_steps <= step:
            raise ValueError("states must contain at least step + 1 frames")
        self.times = _ensure_time_tensor(
            _to_tensor(times),
            self.num_sequences,
            self.num_steps,
            self.config,
        )
        if self.features is not None:
            if self.features.shape[:2] != (self.num_sequences, self.num_steps) and self.features.shape[:2] != (
                self.num_sequences,
                self.num_steps - self.step,
            ):
                raise ValueError(
                    "features must align with state time axis or transition count"
                )
        if time_normalize_by is None:
            self.time_normalize_by = max(float(self.times.max().item()), self.config.dt, 1.0)
        else:
            self.time_normalize_by = float(time_normalize_by)

    def __len__(self) -> int:
        return self.num_sequences * (self.num_steps - self.step)

    def _feature_at(self, seq_idx: int, t_idx: int, u_t: Tensor) -> Tensor:
        if self.features is not None:
            return self.features[seq_idx, t_idx]
        time_feat = make_single_time_features(
            self.times[seq_idx, t_idx : t_idx + 1],
            self.config,
            normalize_by=self.time_normalize_by,
        )[0]
        return single_phase_direct_features(
            u_t.unsqueeze(0),
            time_feat.unsqueeze(0),
            self.config,
        )[0]

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        transitions_per_sequence = self.num_steps - self.step
        seq_idx = index // transitions_per_sequence
        t_idx = index % transitions_per_sequence
        u_t = self.states[seq_idx, t_idx]
        u_next = self.states[seq_idx, t_idx + self.step]
        features = self._feature_at(seq_idx, t_idx, u_t)
        return {
            "state_t": u_t,
            "features": features,
            "target_state": u_next,
            "sequence_index": torch.tensor(seq_idx, dtype=torch.long),
            "time_index": torch.tensor(t_idx, dtype=torch.long),
            "time_value": self.times[seq_idx, t_idx],
        }


class TwoPhaseTransitionDataset(Dataset):
    def __init__(
        self,
        states: Tensor,
        config: Optional[RenoirConfig] = None,
        features: Optional[Tensor] = None,
        step: int = 1,
    ) -> None:
        self.config = config or RenoirConfig()
        self.states = _ensure_sequence_tensor(states, 3, "states")
        self.features = _ensure_feature_tensor(features)
        self.step = step
        self.num_sequences, self.num_steps = self.states.shape[:2]
        if self.num_steps <= step:
            raise ValueError("states must contain at least step + 1 frames")
        if self.features is not None and self.features.shape[:2] != (self.num_sequences, self.num_steps) and self.features.shape[:2] != (
            self.num_sequences,
            self.num_steps - self.step,
        ):
            raise ValueError("features must align with state time axis or transition count")

    def __len__(self) -> int:
        return self.num_sequences * (self.num_steps - self.step)

    def _feature_at(self, seq_idx: int, t_idx: int, state_t: Tensor) -> Tensor:
        if self.features is not None:
            return self.features[seq_idx, t_idx]
        return two_phase_direct_features(
            state_t[:2].unsqueeze(0),
            state_t[2:3].unsqueeze(0),
            self.config,
        )[0]

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        transitions_per_sequence = self.num_steps - self.step
        seq_idx = index // transitions_per_sequence
        t_idx = index % transitions_per_sequence
        state_t = self.states[seq_idx, t_idx]
        target_state = self.states[seq_idx, t_idx + self.step]
        features = self._feature_at(seq_idx, t_idx, state_t)
        return {
            "state_t": state_t,
            "features": features,
            "target_state": target_state,
            "sequence_index": torch.tensor(seq_idx, dtype=torch.long),
            "time_index": torch.tensor(t_idx, dtype=torch.long),
        }


def load_prebuilt_dataset(
    path: str | Path,
    mode: str,
    config: Optional[RenoirConfig] = None,
    state_key: Optional[str] = None,
    features_key: str = "features",
    time_key: str = "time",
    u_key: str = "u",
    phi_key: str = "phi",
    step: int = 1,
    time_normalize_by: Optional[float] = None,
) -> Dataset:
    cfg = config or RenoirConfig()
    payload = _load_payload(path)
    features = _to_tensor(_pick(payload, features_key))
    if mode == "single":
        states = _to_tensor(
            _pick(payload, state_key or "state", "states", u_key)
        )
        if states is None:
            raise KeyError("single-phase payload must contain state/states/u")
        times = _to_tensor(_pick(payload, time_key))
        return SinglePhaseTransitionDataset(
            states=states,
            config=cfg,
            features=features,
            times=times,
            step=step,
            time_normalize_by=time_normalize_by,
        )
    if mode == "two_phase":
        state_value = _to_tensor(_pick(payload, state_key or "state", "states"))
        if state_value is None:
            u_value = _to_tensor(_pick(payload, u_key))
            phi_value = _to_tensor(_pick(payload, phi_key))
            if u_value is None or phi_value is None:
                raise KeyError("two-phase payload must contain state/states or both u and phi")
            state_value = torch.cat([u_value, phi_value], dim=-3)
        return TwoPhaseTransitionDataset(
            states=state_value,
            config=cfg,
            features=features,
            step=step,
        )
    raise ValueError("mode must be 'single' or 'two_phase'")


__all__ = [
    "SinglePhaseTransitionDataset",
    "TwoPhaseTransitionDataset",
    "load_prebuilt_dataset",
]
