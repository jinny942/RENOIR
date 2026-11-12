from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, Dataset, Subset

from .generic import TemporalPropertyDataset
from .oceananigans import load_oceananigans_case


@dataclass(frozen=True)
class Method1TargetSpec:
    name: str
    family: str
    description: str
    model410_variant_id: int
    resolution: int
    re_values: tuple[int, ...]
    epochs: int
    batch_size: int
    lr: float
    min_lr: float
    warmup_epochs: int
    weight_decay: float
    grad_clip: float
    early_stop_relative_threshold: float
    early_stop_patience: int
    early_stop_min_epochs: int
    model410_rollout_weight: float
    model410_rollout_horizon: int
    model410_rollout_prefixes: str
    model410_target_weight: float
    model410_target_l1_weight: float
    model410_bc_weight: float
    model410_div_weight: float
    model410_extra_target_weight: float
    model410_rhs_weight: float
    model410_rhs_l1_weight: float
    model410_correction_weight: float
    model410_teacher_tau_weight: float
    model410_teacher_tau_l1_weight: float
    model410_teacher_tau_spectral_weight: float
    model410_teacher_tau_spectral_high_weight: float
    model410_teacher_tau_noisy_weight: float
    model410_teacher_tau_noise_std: float
    model410_blend_weight: float
    model410_blend_lambda_max: float
    model410_rollout_curriculum: bool


METHOD1_CANONICAL_TARGETS: Dict[str, Method1TargetSpec] = {
    "method1_pressure_aux_model420": Method1TargetSpec(
        name="method1_pressure_aux_model420",
        family="method1_pressure_aux",
        description="Canonical Method1 pressure-aux resolvent-direct lite target.",
        model410_variant_id=424,
        resolution=64,
        re_values=(100, 400, 1000, 3200),
        epochs=100,
        batch_size=4,
        lr=2.0e-3,
        min_lr=1.0e-4,
        warmup_epochs=3,
        weight_decay=1.0e-4,
        grad_clip=0.0,
        early_stop_relative_threshold=0.05,
        early_stop_patience=5,
        early_stop_min_epochs=15,
        model410_rollout_weight=0.25,
        model410_rollout_horizon=4,
        model410_rollout_prefixes="4",
        model410_target_weight=1.0,
        model410_target_l1_weight=0.1,
        model410_bc_weight=0.1,
        model410_div_weight=0.05,
        model410_extra_target_weight=1.0,
        model410_rhs_weight=1.0,
        model410_rhs_l1_weight=0.1,
        model410_correction_weight=1.0e-3,
        model410_teacher_tau_weight=0.0,
        model410_teacher_tau_l1_weight=0.0,
        model410_teacher_tau_spectral_weight=0.0,
        model410_teacher_tau_spectral_high_weight=1.0,
        model410_teacher_tau_noisy_weight=0.0,
        model410_teacher_tau_noise_std=0.0,
        model410_blend_weight=0.0,
        model410_blend_lambda_max=0.5,
        model410_rollout_curriculum=False,
    ),
    "method1_pressure_aux_model421": Method1TargetSpec(
        name="method1_pressure_aux_model421",
        family="method1_pressure_aux",
        description="Canonical Method1 pressure-aux tau-refine lite target.",
        model410_variant_id=425,
        resolution=64,
        re_values=(100, 400, 1000, 3200),
        epochs=100,
        batch_size=4,
        lr=2.0e-3,
        min_lr=1.0e-4,
        warmup_epochs=3,
        weight_decay=1.0e-4,
        grad_clip=0.0,
        early_stop_relative_threshold=0.05,
        early_stop_patience=5,
        early_stop_min_epochs=15,
        model410_rollout_weight=0.25,
        model410_rollout_horizon=4,
        model410_rollout_prefixes="4",
        model410_target_weight=1.0,
        model410_target_l1_weight=0.1,
        model410_bc_weight=0.1,
        model410_div_weight=0.05,
        model410_extra_target_weight=1.0,
        model410_rhs_weight=1.0,
        model410_rhs_l1_weight=0.1,
        model410_correction_weight=1.0e-3,
        model410_teacher_tau_weight=0.0,
        model410_teacher_tau_l1_weight=0.0,
        model410_teacher_tau_spectral_weight=0.0,
        model410_teacher_tau_spectral_high_weight=1.0,
        model410_teacher_tau_noisy_weight=0.0,
        model410_teacher_tau_noise_std=0.0,
        model410_blend_weight=0.0,
        model410_blend_lambda_max=0.5,
        model410_rollout_curriculum=False,
    ),
    "method1_anchor_delta_tau_model426": Method1TargetSpec(
        name="method1_anchor_delta_tau_model426",
        family="method1_anchor_delta_tau",
        description="Canonical Method1 anchor/delta-tau noisy-rollout20 target.",
        model410_variant_id=426,
        resolution=64,
        re_values=(100, 400, 1000, 3200),
        epochs=80,
        batch_size=2,
        lr=1.0e-3,
        min_lr=1.0e-4,
        warmup_epochs=3,
        weight_decay=1.0e-4,
        grad_clip=1.0,
        early_stop_relative_threshold=0.05,
        early_stop_patience=10,
        early_stop_min_epochs=25,
        model410_rollout_weight=0.25,
        model410_rollout_horizon=20,
        model410_rollout_prefixes="5,10,20",
        model410_target_weight=1.0,
        model410_target_l1_weight=0.1,
        model410_bc_weight=0.1,
        model410_div_weight=0.05,
        model410_extra_target_weight=1.0,
        model410_rhs_weight=0.0,
        model410_rhs_l1_weight=0.0,
        model410_correction_weight=1.0e-3,
        model410_teacher_tau_weight=1.0,
        model410_teacher_tau_l1_weight=0.1,
        model410_teacher_tau_spectral_weight=0.01,
        model410_teacher_tau_spectral_high_weight=2.0,
        model410_teacher_tau_noisy_weight=0.10,
        model410_teacher_tau_noise_std=0.01,
        model410_blend_weight=0.0,
        model410_blend_lambda_max=0.8,
        model410_rollout_curriculum=True,
    ),
    "method1_anchor_delta_tau_model427": Method1TargetSpec(
        name="method1_anchor_delta_tau_model427",
        family="method1_anchor_delta_tau",
        description="Canonical Method1 anchor/delta-tau blended-rollout20 target.",
        model410_variant_id=427,
        resolution=64,
        re_values=(100, 400, 1000, 3200),
        epochs=80,
        batch_size=2,
        lr=1.0e-3,
        min_lr=1.0e-4,
        warmup_epochs=3,
        weight_decay=1.0e-4,
        grad_clip=1.0,
        early_stop_relative_threshold=0.05,
        early_stop_patience=10,
        early_stop_min_epochs=25,
        model410_rollout_weight=0.25,
        model410_rollout_horizon=20,
        model410_rollout_prefixes="5,10,20",
        model410_target_weight=1.0,
        model410_target_l1_weight=0.1,
        model410_bc_weight=0.1,
        model410_div_weight=0.05,
        model410_extra_target_weight=1.0,
        model410_rhs_weight=0.0,
        model410_rhs_l1_weight=0.0,
        model410_correction_weight=1.0e-3,
        model410_teacher_tau_weight=1.0,
        model410_teacher_tau_l1_weight=0.1,
        model410_teacher_tau_spectral_weight=0.01,
        model410_teacher_tau_spectral_high_weight=2.0,
        model410_teacher_tau_noisy_weight=0.10,
        model410_teacher_tau_noise_std=0.01,
        model410_blend_weight=1.0e-3,
        model410_blend_lambda_max=0.8,
        model410_rollout_curriculum=True,
    ),
}


def resolve_method1_target(name: str | None) -> Method1TargetSpec | None:
    if name is None:
        return None
    return METHOD1_CANONICAL_TARGETS.get(name)


def is_method1_target(name: str | None) -> bool:
    return name in METHOD1_CANONICAL_TARGETS


def apply_method1_target_preset(args: Any) -> None:
    spec = resolve_method1_target(getattr(args, "canonical_target", None))
    if spec is None:
        return

    args.use_model410 = True
    args.include_dummy_pressure = False
    args.oceananigans_demean_pressure = True
    args.resolution = int(spec.resolution)
    args.train_re = list(spec.re_values)
    args.test_re = list(spec.re_values)
    args.epochs = int(spec.epochs)
    args.batch_size = int(spec.batch_size)
    args.lr = float(spec.lr)
    args.min_lr = float(spec.min_lr)
    args.warmup_epochs = int(spec.warmup_epochs)
    args.weight_decay = float(spec.weight_decay)
    args.grad_clip = float(spec.grad_clip)
    args.early_stop_relative_threshold = float(spec.early_stop_relative_threshold)
    args.early_stop_patience = int(spec.early_stop_patience)
    args.early_stop_min_epochs = int(spec.early_stop_min_epochs)

    args.model410_variant_id = int(spec.model410_variant_id)
    args.model410_velocity_only_source_input = True
    args.model410_absolute_extra_output = True
    args.model410_zero_extra_recurrence = True
    args.model410_target_weight = float(spec.model410_target_weight)
    args.model410_target_l1_weight = float(spec.model410_target_l1_weight)
    args.model410_bc_weight = float(spec.model410_bc_weight)
    args.model410_div_weight = float(spec.model410_div_weight)
    args.model410_extra_target_weight = float(spec.model410_extra_target_weight)
    args.model410_rhs_weight = float(spec.model410_rhs_weight)
    args.model410_rhs_l1_weight = float(spec.model410_rhs_l1_weight)
    args.model410_correction_weight = float(spec.model410_correction_weight)
    args.model410_teacher_tau_weight = float(spec.model410_teacher_tau_weight)
    args.model410_teacher_tau_l1_weight = float(spec.model410_teacher_tau_l1_weight)
    args.model410_teacher_tau_spectral_weight = float(spec.model410_teacher_tau_spectral_weight)
    args.model410_teacher_tau_spectral_high_weight = float(spec.model410_teacher_tau_spectral_high_weight)
    args.model410_teacher_tau_noisy_weight = float(spec.model410_teacher_tau_noisy_weight)
    args.model410_teacher_tau_noise_std = float(spec.model410_teacher_tau_noise_std)
    args.model410_blend_weight = float(spec.model410_blend_weight)
    args.model410_blend_lambda_max = float(spec.model410_blend_lambda_max)
    args.model410_rollout_weight = float(spec.model410_rollout_weight)
    args.model410_rollout_horizon = int(spec.model410_rollout_horizon)
    args.model410_rollout_prefixes = str(spec.model410_rollout_prefixes)
    args.model410_rollout_curriculum = bool(spec.model410_rollout_curriculum)


def load_method1_case(
    loader: Any,
    reynolds: int,
    resolution: int,
    *,
    max_steps: int | None = None,
) -> Dict[str, Any]:
    metadata = loader.case_metadata(reynolds)
    available_resolutions = tuple(int(value) for value in metadata["available_resolutions"])
    if int(resolution) in available_resolutions:
        load_resolution = int(resolution)
    else:
        larger = [value for value in available_resolutions if value > int(resolution)]
        load_resolution = min(larger) if larger else available_resolutions[-1]
    case = load_oceananigans_case(
        loader,
        reynolds,
        load_resolution,
        include_dummy_pressure=False,
        max_steps=max_steps,
        demean_pressure=True,
    )
    fields = case["fields"]
    if int(load_resolution) != int(resolution):
        fields = F.interpolate(fields, size=(resolution, resolution), mode="area").contiguous()
        conditioning = case["conditioning"]
        if conditioning.shape[1] == 0:
            conditioning = conditioning.new_empty(conditioning.shape[0], 0, resolution, resolution)
        else:
            conditioning = F.interpolate(conditioning, size=(resolution, resolution), mode="nearest").contiguous()
        case = {
            **case,
            "fields": fields,
            "conditioning": conditioning,
            "resolution": torch.tensor(float(resolution)),
            "source_resolution": torch.tensor(float(load_resolution)),
        }
    num_steps, _, height, width = fields.shape
    empty_input_conditioning = torch.empty(num_steps, 0, height, width, dtype=fields.dtype)
    return {
        **case,
        "conditioning": empty_input_conditioning,
        "output_conditioning": case["conditioning"].clone(),
        "include_coords": False,
        "use_time_conditioning": False,
    }


def _split_counts(num_starts: int) -> Dict[str, int]:
    train_count = int(math.floor(0.8 * num_starts))
    val_count = int(math.floor(0.1 * num_starts))
    test_count = num_starts - train_count - val_count
    return {"train": train_count, "val": val_count, "test": test_count}


def split_method1_indices(num_starts: int, seed: int) -> Dict[str, np.ndarray]:
    generator = np.random.default_rng(seed)
    perm = generator.permutation(num_starts)
    counts = _split_counts(num_starts)
    train_end = counts["train"]
    val_end = train_end + counts["val"]
    return {
        "train": np.sort(perm[:train_end]),
        "val": np.sort(perm[train_end:val_end]),
        "test": np.sort(perm[val_end:val_end + counts["test"]]),
    }


def build_method1_temporal_splits(
    cases: Sequence[Dict[str, Any]],
    *,
    time_normalize_by: float,
    rollout_horizon: int,
    seed: int,
) -> tuple[Dataset, Dataset, Dataset, List[Dict[str, Any]]]:
    train_datasets: List[Dataset] = []
    val_datasets: List[Dataset] = []
    test_datasets: List[Dataset] = []
    split_records: List[Dict[str, Any]] = []

    for case in cases:
        dataset = TemporalPropertyDataset(
            fields=case["fields"].unsqueeze(0),
            time=None,
            conditioning=case["conditioning"].unsqueeze(0),
            output_conditioning=case["output_conditioning"].unsqueeze(0),
            include_coords=bool(case.get("include_coords", False)),
            time_normalize_by=time_normalize_by,
            rollout_horizon=rollout_horizon,
        )
        splits = split_method1_indices(len(dataset), seed)
        train_datasets.append(Subset(dataset, splits["train"].tolist()))
        val_datasets.append(Subset(dataset, splits["val"].tolist()))
        test_datasets.append(Subset(dataset, splits["test"].tolist()))
        split_records.append(
            {
                "reynolds": int(case["reynolds"].item()),
                "resolution": int(case["resolution"].item()),
                "num_rollout_starts": int(len(dataset)),
                "split_sizes": {name: int(indices.shape[0]) for name, indices in splits.items()},
                "split_indices": {name: indices.tolist() for name, indices in splits.items()},
                "path": str(case["path"]),
            }
        )

    def _combine(parts: List[Dataset]) -> Dataset:
        if len(parts) == 1:
            return parts[0]
        return ConcatDataset(parts)

    return _combine(train_datasets), _combine(val_datasets), _combine(test_datasets), split_records


__all__ = [
    "METHOD1_CANONICAL_TARGETS",
    "Method1TargetSpec",
    "apply_method1_target_preset",
    "build_method1_temporal_splits",
    "is_method1_target",
    "load_method1_case",
    "resolve_method1_target",
    "split_method1_indices",
]
