from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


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
        return {"fields": payload}
    if not isinstance(payload, dict):
        raise TypeError(f"expected dict-like payload, got {type(payload)!r}")
    return payload


def _pick(payload: Dict[str, Any], *keys: Optional[str]) -> Optional[Any]:
    for key in keys:
        if key is not None and key in payload:
            return payload[key]
    return None


def _to_tensor(value: Any) -> Optional[Tensor]:
    if value is None:
        return None
    tensor = torch.as_tensor(value)
    if tensor.dtype.is_floating_point:
        return tensor.float()
    return tensor


def _ensure_sequence_tensor(tensor: Tensor, name: str) -> Tensor:
    if tensor.dim() == 4:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 5:
        raise ValueError(
            f"{name} must have shape [B,T,C,H,W] or [T,C,H,W], got {tuple(tensor.shape)}"
        )
    return tensor.float()


def _ensure_sample_tensor(tensor: Tensor, name: str) -> Tensor:
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 4:
        raise ValueError(
            f"{name} must have shape [N,C,H,W] or [C,H,W], got {tuple(tensor.shape)}"
        )
    return tensor.float()


def _ensure_optional_condition_tensor(
    tensor: Optional[Tensor],
    name: str,
    expect_dims: int,
) -> Optional[Tensor]:
    if tensor is None:
        return None
    if expect_dims == 5 and tensor.dim() == 4:
        tensor = tensor.unsqueeze(0)
    if expect_dims == 4 and tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != expect_dims:
        raise ValueError(f"{name} must have {expect_dims} dims, got {tuple(tensor.shape)}")
    return tensor.float()


def _default_coord_grid(
    batch: int,
    height: int,
    width: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    ys = torch.linspace(-1.0, 1.0, height, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, width, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)
    return grid.expand(batch, -1, -1, -1).clone()


def _normalize_grid_tensor(
    grid: Optional[Tensor],
    batch: int,
    height: int,
    width: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    if grid is None:
        return _default_coord_grid(batch, height, width, dtype=dtype)

    grid = grid.float()
    if grid.dim() == 3:
        if grid.shape == (2, height, width):
            grid = grid.unsqueeze(0)
        elif grid.shape == (height, width, 2):
            grid = grid.permute(2, 0, 1).unsqueeze(0)
        else:
            raise ValueError(f"unsupported static grid shape: {tuple(grid.shape)}")
    elif grid.dim() == 4:
        if grid.shape[1:] == (2, height, width):
            pass
        elif grid.shape[1:] == (height, width, 2):
            grid = grid.permute(0, 3, 1, 2)
        else:
            raise ValueError(f"unsupported batched grid shape: {tuple(grid.shape)}")
    else:
        raise ValueError(f"grid must be 3D or 4D, got {tuple(grid.shape)}")

    if grid.shape[0] == 1 and batch > 1:
        grid = grid.expand(batch, -1, -1, -1).clone()
    if grid.shape != (batch, 2, height, width):
        raise ValueError(
            f"grid must have shape {(batch, 2, height, width)}, got {tuple(grid.shape)}"
        )
    return grid.to(dtype=dtype)


def _normalize_temporal_times(times: Optional[Tensor], batch: int, steps: int) -> Tensor:
    if times is None:
        return torch.arange(steps, dtype=torch.float32).unsqueeze(0).expand(batch, -1).clone()
    times = times.float()
    if times.dim() == 1:
        if times.shape[0] != steps:
            raise ValueError(f"time length must be {steps}, got {times.shape[0]}")
        times = times.unsqueeze(0).expand(batch, -1).clone()
    if times.dim() != 2:
        raise ValueError(f"time must have shape [B,T] or [T], got {tuple(times.shape)}")
    if times.shape == (1, steps) and batch > 1:
        times = times.expand(batch, -1).clone()
    if times.shape != (batch, steps):
        raise ValueError(f"time must have shape {(batch, steps)}, got {tuple(times.shape)}")
    return times


def _normalize_pair_times(times: Optional[Tensor], batch: int) -> Optional[Tensor]:
    if times is None:
        return None
    times = times.float()
    if times.dim() == 0:
        times = times.expand(batch).clone()
    if times.dim() == 1:
        if times.shape[0] == 1 and batch > 1:
            times = times.expand(batch).clone()
        if times.shape[0] != batch:
            raise ValueError(f"time must have length {batch}, got {times.shape[0]}")
        return times
    raise ValueError(f"time must be scalar or [N], got {tuple(times.shape)}")


def _time_channel(time_value: Optional[Tensor], height: int, width: int, scale: float) -> Optional[Tensor]:
    if time_value is None:
        return None
    scaled = time_value.reshape(-1, 1, 1, 1).float() / max(scale, 1.0e-6)
    return scaled.expand(-1, 1, height, width)


def _compose_condition(
    grid: Optional[Tensor],
    time_value: Optional[Tensor],
    extra: Optional[Tensor],
    *,
    include_coords: bool,
    height: int,
    width: int,
    batch: int,
    time_scale: float,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    parts = []
    if include_coords:
        parts.append(_normalize_grid_tensor(grid, batch, height, width, dtype=dtype))
    time_part = _time_channel(time_value, height, width, time_scale)
    if time_part is not None:
        parts.append(time_part.to(dtype=dtype))
    if extra is not None:
        parts.append(extra.to(dtype=dtype))
    if not parts:
        return torch.empty(batch, 0, height, width, dtype=dtype)
    return torch.cat(parts, dim=1)


class TemporalPropertyDataset(Dataset):
    def __init__(
        self,
        fields: Tensor,
        *,
        step: int = 1,
        rollout_horizon: int = 0,
        grid: Optional[Tensor] = None,
        time: Optional[Tensor] = None,
        conditioning: Optional[Tensor] = None,
        output_conditioning: Optional[Tensor] = None,
        include_coords: bool = True,
        time_normalize_by: Optional[float] = None,
    ) -> None:
        self.fields = _ensure_sequence_tensor(fields, "fields")
        self.step = step
        self.rollout_horizon = max(0, int(rollout_horizon))
        self.include_coords = include_coords
        self.conditioning = _ensure_optional_condition_tensor(conditioning, "conditioning", 5)
        self.output_conditioning = _ensure_optional_condition_tensor(
            output_conditioning,
            "output_conditioning",
            5,
        )
        self.batch_size, self.num_steps = self.fields.shape[:2]
        self.max_future = max(int(self.step), max(1, self.rollout_horizon))
        if self.num_steps <= self.max_future:
            raise ValueError("fields must contain at least max(step, rollout_horizon) + 1 frames")
        self.grid = _to_tensor(grid)
        self.time = _normalize_temporal_times(_to_tensor(time), self.batch_size, self.num_steps)
        if time_normalize_by is None:
            self.time_scale = max(float(self.time.abs().max().item()), 1.0)
        else:
            self.time_scale = float(time_normalize_by)

    def __len__(self) -> int:
        return self.batch_size * (self.num_steps - self.max_future)

    def _extra_at(self, tensor: Optional[Tensor], seq_idx: int, t_idx: int, target: bool) -> Optional[Tensor]:
        if tensor is None:
            return None
        if tensor.shape[1] == self.num_steps:
            pick_idx = t_idx + self.step if target else t_idx
            return tensor[seq_idx, pick_idx : pick_idx + 1]
        if tensor.shape[1] == self.num_steps - self.step:
            return tensor[seq_idx, t_idx : t_idx + 1]
        raise ValueError("conditioning time axis must match T or T-step")

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        transitions_per_sequence = self.num_steps - self.max_future
        seq_idx = index // transitions_per_sequence
        t_idx = index % transitions_per_sequence
        source = self.fields[seq_idx, t_idx]
        target = self.fields[seq_idx, t_idx + self.step]
        h_in, w_in = source.shape[-2:]
        h_out, w_out = target.shape[-2:]

        grid_in = None if self.grid is None else _normalize_grid_tensor(
            self.grid,
            self.batch_size,
            h_in,
            w_in,
            dtype=source.dtype,
        )[seq_idx : seq_idx + 1]
        grid_out = grid_in
        input_condition = _compose_condition(
            grid_in,
            self.time[seq_idx : seq_idx + 1, t_idx],
            self._extra_at(self.conditioning, seq_idx, t_idx, target=False),
            include_coords=self.include_coords,
            height=h_in,
            width=w_in,
            batch=1,
            time_scale=self.time_scale,
            dtype=source.dtype,
        )[0]
        output_condition = _compose_condition(
            grid_out,
            self.time[seq_idx : seq_idx + 1, t_idx + self.step],
            self._extra_at(
                self.output_conditioning if self.output_conditioning is not None else self.conditioning,
                seq_idx,
                t_idx,
                target=True,
            ),
            include_coords=self.include_coords,
            height=h_out,
            width=w_out,
            batch=1,
            time_scale=self.time_scale,
            dtype=target.dtype,
        )[0]
        sample = {
            "source": source,
            "target": target,
            "input_condition": input_condition,
            "output_condition": output_condition,
            "sequence_index": torch.tensor(seq_idx, dtype=torch.long),
            "time_index": torch.tensor(t_idx, dtype=torch.long),
        }
        if self.rollout_horizon > 0:
            rollout_targets = self.fields[seq_idx, t_idx + 1 : t_idx + self.rollout_horizon + 1]
            rollout_input_conditions = []
            rollout_output_conditions = []
            for step_idx in range(self.rollout_horizon):
                source_time_idx = t_idx + step_idx
                target_time_idx = source_time_idx + self.step
                rollout_input_conditions.append(
                    _compose_condition(
                        grid_in,
                        self.time[seq_idx : seq_idx + 1, source_time_idx],
                        self._extra_at(self.conditioning, seq_idx, source_time_idx, target=False),
                        include_coords=self.include_coords,
                        height=h_in,
                        width=w_in,
                        batch=1,
                        time_scale=self.time_scale,
                        dtype=source.dtype,
                    )[0]
                )
                rollout_output_conditions.append(
                    _compose_condition(
                        grid_out,
                        self.time[seq_idx : seq_idx + 1, target_time_idx],
                        self._extra_at(
                            self.output_conditioning if self.output_conditioning is not None else self.conditioning,
                            seq_idx,
                            source_time_idx,
                            target=True,
                        ),
                        include_coords=self.include_coords,
                        height=h_out,
                        width=w_out,
                        batch=1,
                        time_scale=self.time_scale,
                        dtype=target.dtype,
                    )[0]
                )
            sample["rollout_targets"] = rollout_targets
            sample["rollout_input_condition"] = torch.stack(rollout_input_conditions, dim=0)
            sample["rollout_output_condition"] = torch.stack(rollout_output_conditions, dim=0)
        return sample


class PairedPropertyDataset(Dataset):
    def __init__(
        self,
        source: Tensor,
        target: Tensor,
        *,
        input_grid: Optional[Tensor] = None,
        output_grid: Optional[Tensor] = None,
        input_time: Optional[Tensor] = None,
        output_time: Optional[Tensor] = None,
        input_conditioning: Optional[Tensor] = None,
        output_conditioning: Optional[Tensor] = None,
        include_coords: bool = True,
        time_normalize_by: Optional[float] = None,
    ) -> None:
        self.source = _ensure_sample_tensor(source, "source")
        self.target = _ensure_sample_tensor(target, "target")
        if self.source.shape[0] != self.target.shape[0]:
            raise ValueError("source and target batch dimensions must match")
        self.num_samples = self.source.shape[0]
        self.include_coords = include_coords
        self.input_grid = _to_tensor(input_grid)
        self.output_grid = _to_tensor(output_grid)
        self.input_time = _normalize_pair_times(_to_tensor(input_time), self.num_samples)
        self.output_time = _normalize_pair_times(_to_tensor(output_time), self.num_samples)
        self.input_conditioning = _ensure_optional_condition_tensor(
            input_conditioning,
            "input_conditioning",
            4,
        )
        self.output_conditioning = _ensure_optional_condition_tensor(
            output_conditioning,
            "output_conditioning",
            4,
        )
        if self.input_conditioning is not None and self.input_conditioning.shape[0] != self.num_samples:
            raise ValueError("input_conditioning sample dimension must match source")
        if self.output_conditioning is not None and self.output_conditioning.shape[0] != self.num_samples:
            raise ValueError("output_conditioning sample dimension must match target")
        time_max = 0.0
        if self.input_time is not None:
            time_max = max(time_max, float(self.input_time.abs().max().item()))
        if self.output_time is not None:
            time_max = max(time_max, float(self.output_time.abs().max().item()))
        self.time_scale = float(time_normalize_by) if time_normalize_by is not None else max(time_max, 1.0)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        source = self.source[index]
        target = self.target[index]
        h_in, w_in = source.shape[-2:]
        h_out, w_out = target.shape[-2:]
        source_dtype = source.dtype
        target_dtype = target.dtype

        grid_in = None if self.input_grid is None else _normalize_grid_tensor(
            self.input_grid,
            self.num_samples,
            h_in,
            w_in,
            dtype=source_dtype,
        )[index : index + 1]
        grid_out = None if self.output_grid is None else _normalize_grid_tensor(
            self.output_grid,
            self.num_samples,
            h_out,
            w_out,
            dtype=target_dtype,
        )[index : index + 1]

        input_time = None if self.input_time is None else self.input_time[index : index + 1]
        output_time = None if self.output_time is None else self.output_time[index : index + 1]
        input_extra = None
        if self.input_conditioning is not None:
            input_extra = self.input_conditioning[index : index + 1]
        output_extra = None
        if self.output_conditioning is not None:
            output_extra = self.output_conditioning[index : index + 1]

        input_condition = _compose_condition(
            grid_in,
            input_time,
            input_extra,
            include_coords=self.include_coords,
            height=h_in,
            width=w_in,
            batch=1,
            time_scale=self.time_scale,
            dtype=source_dtype,
        )[0]
        output_condition = _compose_condition(
            grid_out,
            output_time,
            output_extra,
            include_coords=self.include_coords,
            height=h_out,
            width=w_out,
            batch=1,
            time_scale=self.time_scale,
            dtype=target_dtype,
        )[0]
        return {
            "source": source,
            "target": target,
            "input_condition": input_condition,
            "output_condition": output_condition,
            "sample_index": torch.tensor(index, dtype=torch.long),
        }


def load_generic_grid_dataset(
    path: str | Path,
    mode: str,
    *,
    sequence_key: str = "fields",
    source_key: str = "input",
    target_key: str = "target",
    input_low_key: str = "input_low",
    target_high_key: str = "target_high",
    grid_key: str = "grid",
    input_grid_key: str = "grid_input",
    output_grid_key: str = "grid_output",
    grid_low_key: str = "grid_low",
    grid_high_key: str = "grid_high",
    time_key: str = "time",
    input_time_key: str = "time_input",
    output_time_key: str = "time_output",
    conditioning_key: str = "conditioning",
    input_conditioning_key: str = "conditioning_input",
    output_conditioning_key: str = "conditioning_output",
    step: int = 1,
    include_coords: bool = True,
    time_normalize_by: Optional[float] = None,
) -> Dataset:
    payload = _load_payload(path)

    if mode == "temporal":
        fields = _to_tensor(_pick(payload, sequence_key, "fields", "state", "states"))
        if fields is None:
            raise KeyError("temporal payload must contain fields/state/states")
        return TemporalPropertyDataset(
            fields=fields,
            step=step,
            grid=_to_tensor(_pick(payload, grid_key)),
            time=_to_tensor(_pick(payload, time_key)),
            conditioning=_to_tensor(_pick(payload, conditioning_key, input_conditioning_key)),
            output_conditioning=_to_tensor(_pick(payload, output_conditioning_key)),
            include_coords=include_coords,
            time_normalize_by=time_normalize_by,
        )

    if mode == "field":
        source = _to_tensor(_pick(payload, source_key, "input", "source", "inputs"))
        target = _to_tensor(_pick(payload, target_key, "target", "targets"))
        if source is None or target is None:
            raise KeyError("field payload must contain source/input and target")
        common_time = _to_tensor(_pick(payload, time_key))
        input_time = _to_tensor(_pick(payload, input_time_key))
        output_time = _to_tensor(_pick(payload, output_time_key))
        if input_time is None:
            input_time = common_time
        if output_time is None:
            output_time = common_time
        return PairedPropertyDataset(
            source=source,
            target=target,
            input_grid=_to_tensor(_pick(payload, input_grid_key, grid_key)),
            output_grid=_to_tensor(_pick(payload, output_grid_key, grid_key)),
            input_time=input_time,
            output_time=output_time,
            input_conditioning=_to_tensor(_pick(payload, input_conditioning_key, conditioning_key)),
            output_conditioning=_to_tensor(_pick(payload, output_conditioning_key, conditioning_key)),
            include_coords=include_coords,
            time_normalize_by=time_normalize_by,
        )

    if mode == "superres":
        source = _to_tensor(_pick(payload, input_low_key, source_key, "input_low"))
        target = _to_tensor(_pick(payload, target_high_key, target_key, "target_high"))
        if source is None or target is None:
            raise KeyError("superres payload must contain input_low/source and target_high/target")
        common_time = _to_tensor(_pick(payload, time_key))
        input_time = _to_tensor(_pick(payload, input_time_key))
        output_time = _to_tensor(_pick(payload, output_time_key))
        if input_time is None:
            input_time = common_time
        if output_time is None:
            output_time = common_time
        return PairedPropertyDataset(
            source=source,
            target=target,
            input_grid=_to_tensor(_pick(payload, grid_low_key, input_grid_key, grid_key)),
            output_grid=_to_tensor(_pick(payload, grid_high_key, output_grid_key, grid_key)),
            input_time=input_time,
            output_time=output_time,
            input_conditioning=_to_tensor(_pick(payload, input_conditioning_key, conditioning_key)),
            output_conditioning=_to_tensor(_pick(payload, output_conditioning_key, conditioning_key)),
            include_coords=include_coords,
            time_normalize_by=time_normalize_by,
        )

    raise ValueError("mode must be one of: temporal, field, superres")


__all__ = [
    "PairedPropertyDataset",
    "TemporalPropertyDataset",
    "load_generic_grid_dataset",
]
