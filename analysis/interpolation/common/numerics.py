"""Shared exact legacy implementations; caller-specific scientific policies stay local."""
from __future__ import annotations

import numpy as np
import torch


def bias_keys(state: dict[str, torch.Tensor]) -> list[str]:
    return [
        key
        for key, tensor in sorted(state.items())
        if key.endswith(".bias") and torch.is_floating_point(tensor) and tensor.ndim == 1
    ]


def bias_array(state: dict[str, torch.Tensor], key: str) -> np.ndarray:
    return state[key].detach().cpu().float().numpy()


def robust_abs_limit(values: list[np.ndarray], quantile: float = 0.995) -> float:
    flat = np.concatenate([np.asarray(v).reshape(-1) for v in values])
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return 1.0
    lim = float(np.quantile(np.abs(flat), quantile))
    return lim if lim > 0 else 1.0


def integrate_psd(f_hz: np.ndarray, s_alpha: np.ndarray) -> float:
    if len(f_hz) < 2:
        return 0.0
    return float(np.trapz(s_alpha, f_hz))


def tensor_mean(state: dict[str, torch.Tensor], key: str) -> float:
    return float(state[key].detach().cpu().to(dtype=torch.float64).mean().item())
