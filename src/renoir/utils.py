from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


RENOIR_ROOT = Path(__file__).resolve().parent
DEFAULT_TEMPORAL_ALL16_MANIFEST = (
    RENOIR_ROOT / "runs/oceananigans_temporal_cross_re_all16_epochs50_20260329/all16_manifest.json"
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(request: str) -> torch.device:
    if request == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(request)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


def load_temporal_all16_manifest(path: Path) -> List[Dict[str, Any]]:
    manifest = read_json(path)
    name_counts: Dict[str, int] = {}
    for row in manifest:
        name_counts[row["case_name"]] = name_counts.get(row["case_name"], 0) + 1
    for row in manifest:
        if name_counts[row["case_name"]] > 1:
            row["case_name"] = f"{row['case_name']}__test_re{int(row['test_re'])}"
    return manifest


def render_temporal_representative_panels(
    pred_seq: torch.Tensor,
    gt_seq: torch.Tensor,
    times: torch.Tensor,
    component_names: List[str],
    output_dir: Path,
    *,
    train_re: List[int],
    test_re: int,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    from train_oceananigans_temporal_reynolds import _component_plot_specs, render_rollout_frame

    specs = _component_plot_specs(pred_seq, gt_seq, component_names)
    panel_paths: Dict[str, str] = {}
    for label, idx in {"mid": int(len(times) // 2), "final": int(len(times) - 1)}.items():
        save_path = output_dir / f"{label}_panel.png"
        render_rollout_frame(
            gt_seq[idx],
            pred_seq[idx],
            save_path,
            component_names,
            specs,
            step_idx=idx,
            time_value=float(times[idx].item()),
            train_re=train_re,
            test_re=test_re,
        )
        panel_paths[label] = str(save_path)
    return panel_paths
