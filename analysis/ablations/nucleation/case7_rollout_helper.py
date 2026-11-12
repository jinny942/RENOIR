"""Case7 rollout support for the nucleation analysis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from defense_paths import repo_path
from renoir.boiling.training.train_bubble_phi_archive6lite_case import (
    build_coords, build_static_features, load_binary_mask, numeric_pngs, phi_from_bubble,
)
from renoir.boiling.training.train_bubble_phi_case7_exact_tau import (
    Case7TauUNet, append_bottom_view_age_features, append_bottom_view_prior_tau_feature,
    append_bottom_view_source_memory_features, append_cycle_phase_features, case7_refined_step,
)

RUN_DIR = repo_path('checkpoints/case7')
START_ORDINAL = 400


def cfg_get(config, key, default):
    value = config.get(key, default)
    return default if value is None else value


def load_config(run_dir, checkpoint):
    path = Path(run_dir) / 'config.json'
    return json.loads(path.read_text()) if path.exists() else dict(checkpoint['config'])


def infer_family(config, explicit_family):
    if explicit_family != 'auto':
        return explicit_family
    if 'max_flow_px' in config or 'tau_refine_steps' in config or 'use_surface_heads' in config:
        return 'case9'
    if 'nucleation_band_px' in config or 'use_curvature' in config:
        return 'case8'
    return 'case7' if 'history_k' in config else 'case6'


def build_model(family, config, checkpoint, device):
    if family != 'case7':
        raise ValueError('This rollout helper supports Case7 only')
    k = int(config['history_k'])
    inputs = int(config.get('model_input_channels', 2*k + 6
        + (4 if config.get('bottom_view_site_prior_features', False) else 0)
        + (2 if config.get('bottom_view_age_features', False) else 0)
        + (4 if config.get('bottom_view_source_memory_features', False) else 0)
        + (1 if config.get('bottom_view_prior_tau_feature', False) else 0)
        + (2*max(1, int(config.get('cycle_phase_harmonics', 1))) if int(config.get('cycle_phase_period', 0)) > 0 else 0)))
    outputs = int(config.get('model_output_channels', (2 if config.get('bottom_view_signed_tau_components', False) else 1)
                             * (1 + max(0, int(config.get('refine_steps', 0))))))
    model = Case7TauUNet(inputs, base_channels=int(config.get('base_channels', 16)), out_channels=outputs).to(device)
    model.load_state_dict(checkpoint['model_state'], strict=True)
    return model.eval()


def load_phi_stack(config):
    shape = (int(config['image_height']), int(config['image_width']))
    paths = numeric_pngs(Path(config['bubble_dir']))
    return np.stack([phi_from_bubble(load_binary_mask(path, shape)) for path in paths]).astype(np.float32), paths


def initial_history_np(phi_stack, start, history_k, mode):
    if mode == 'true_history':
        return [phi_stack[max(0, int(start)-offset)].copy() for offset in range(history_k, -1, -1)]
    value = {'all_liquid_history': 1.0, 'all_vapor_history': -1.0}[mode]
    return [np.full(phi_stack.shape[1:], value, np.float32) for _ in range(history_k+1)]


def history_to_tensors(history, device):
    return [torch.from_numpy(np.asarray(frame, dtype=np.float32)).to(device) for frame in history]


def step_case7(model, config, hist, static, history_k, global_start, step_index):
    usable = hist[-(history_k+1):]
    if len(usable) < history_k+1:
        usable = [usable[0]] * (history_k+1-len(usable)) + usable
    diffs = [usable[i+1]-usable[i] for i in range(len(usable)-1)]
    features = torch.cat([torch.stack(usable+diffs), static], dim=0).unsqueeze(0)
    ordinal = torch.tensor([int(cfg_get(config, 'cycle_phase_ordinal_offset', 0))+global_start+step_index],
                           dtype=torch.long, device=features.device)
    features = append_cycle_phase_features(features, ordinal, int(cfg_get(config, 'cycle_phase_period', 0)),
                                           int(cfg_get(config, 'cycle_phase_harmonics', 1)))
    features = append_bottom_view_age_features(features, history_k, bool(cfg_get(config, 'bottom_view_age_features', False)))
    features = append_bottom_view_source_memory_features(features, history_k,
        bool(cfg_get(config, 'bottom_view_source_memory_features', False)), float(cfg_get(config, 'prob_sharpness', 10.0)))
    features = append_bottom_view_prior_tau_feature(features, None, False)
    current = hist[-1].view(1, 1, *hist[-1].shape)
    pred, _ = case7_refined_step(current, model(features),
        float(cfg_get(config, 'alpha', cfg_get(config, 'alpha_dt_a', 0.0928317766723))),
        float(cfg_get(config, 'beta', cfg_get(config, 'beta_dt_b', 0.0464158883361))),
        refine_steps=int(cfg_get(config, 'refine_steps', 0)), refine_gamma=float(cfg_get(config, 'refine_gamma', 0.25)),
        anti_erasure_eta=float(cfg_get(config, 'anti_erasure_eta', 0.0)),
        anti_erasure_mode=str(cfg_get(config, 'anti_erasure_mode', 'legacy')),
        prob_sharpness=float(cfg_get(config, 'prob_sharpness', 10.0)), prior_tau=None, prior_weight=0.0,
        bottom_view_tau_gate_strength=float(cfg_get(config, 'bottom_view_tau_gate_strength', 0.0)),
        bottom_view_tau_gate_eta=float(cfg_get(config, 'bottom_view_tau_gate_eta', 0.8)),
        tau_output_scale=float(cfg_get(config, 'tau_output_scale', 1.0)),
        tau_output_bias=float(cfg_get(config, 'tau_output_bias', 0.0)), bottom_view_signed_tau_components=False,
        resolvent_bc=str(cfg_get(config, 'resolvent_bc', 'periodic')),
        resolvent_iters=int(cfg_get(config, 'resolvent_iters', 32)))
    scale = float(cfg_get(config, 'phase_saturation_tanh_scale', 0.0))
    return (torch.tanh(scale*pred) if scale > 0 else pred).squeeze(0).squeeze(0).detach()
