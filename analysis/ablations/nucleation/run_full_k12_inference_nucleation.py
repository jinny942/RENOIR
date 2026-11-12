#!/usr/bin/env python3
from __future__ import annotations

from defense_paths import repo_path, data_path

import argparse
import gc
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


ROOT = repo_path()
NUCLEATION_ROOT = ROOT / 'analysis/ablations/nucleation'
DEFAULT_OUTPUT = NUCLEATION_ROOT / "full_k12_long1000000_inference_nucleation_sites"

for path in (NUCLEATION_ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import analysis.ablations.nucleation.detect_nucleation as det  # noqa: E402
from analysis.ablations.nucleation.case7_rollout_helper import (  # noqa: E402
    RUN_DIR,
    START_ORDINAL,
    build_coords,
    build_model,
    build_static_features,
    cfg_get,
    history_to_tensors,
    infer_family,
    initial_history_np,
    load_binary_mask,
    load_config,
    load_phi_stack,
    step_case7,
)


MODES = ("true_history", "all_liquid_history", "all_vapor_history")


def parse_csv_ints(raw: str) -> list[int]:
    values: list[int] = []
    for token in raw.replace(",", " ").split():
        value = int(token)
        if value not in values:
            values.append(value)
    return values


def parse_csv_strings(raw: str) -> list[str]:
    values: list[str] = []
    for token in raw.replace(",", " ").split():
        if token and token not in values:
            values.append(token)
    return values


def detector_config(
    output: Path,
    horizon: int,
    dot_radius: int,
    event_mode: str,
    growth_horizon: int,
    min_track_length: int,
    growth_fraction: float,
    inlet_exclusion_cells: int,
) -> det.Config:
    return det.validate_config(
        det.Config(
            input=Path("streamed_full_k12_inference"),
            output=output,
            start=0,
            end=int(horizon),
            index_base=0,
            black_threshold=127,
            invert_mask=False,
            event_mode=event_mode,
            include_prior_sites=False,
            window=10,
            parent_lookback=2,
            growth_horizon=int(growth_horizon),
            min_detect_area=4,
            min_count_area=8,
            min_diameter=None,
            dx=None,
            dy=None,
            dt=1.0,
            min_track_length=int(min_track_length),
            growth_fraction=float(growth_fraction),
            max_displacement=6,
            link_overlap=0.50,
            parent_overlap=0.50,
            max_gap=1,
            site_radius=2.0,
            inlet_exclusion_cells=int(inlet_exclusion_cells),
            dot_radius=int(dot_radius),
            write_video=False,
            fps=12.0,
            save_debug=False,
        )
    )


def largest_record_by_frame(records: list[det.TrackRecord]) -> dict[int, det.TrackRecord]:
    by_frame: dict[int, det.TrackRecord] = {}
    for rec in records:
        old = by_frame.get(rec.frame)
        if old is None or rec.area > old.area or (rec.area == old.area and rec.component_id < old.component_id):
            by_frame[rec.frame] = rec
    return by_frame


def classify_online_events(
    lineages: dict[int, det.LineageState],
    cfg: det.Config,
    shape: tuple[int, int],
    context_start: int,
    context_end: int,
) -> tuple[list[det.EventRow], list[det.SiteRow]]:
    h, w = shape
    events: list[det.EventRow] = []
    selected_event_indices: list[int] = []

    for lineage in sorted(lineages.values(), key=lambda s: s.lineage_id):
        if not lineage.records:
            continue
        records_by_frame = largest_record_by_frame(lineage.records)
        frames = sorted(records_by_frame)
        birth = frames[0]
        end = frames[-1]
        birth_rec = records_by_frame[birth]
        track_length = len(frames)
        left_censored = birth == context_start
        required_future = max(cfg.growth_horizon, cfg.min_track_length - 1)
        right_censored = track_length < cfg.min_track_length or birth + required_future > context_end
        has_parent = bool(lineage.has_parent)

        first_merge = lineage.first_merge_frame
        premerge_frames = [f for f in frames if first_merge is None or f < first_merge]
        premerge_records = [records_by_frame[f] for f in premerge_frames]
        premerge_max = max((r.area for r in premerge_records), default=birth_rec.area)
        activation: int | str = ""
        for f in premerge_frames:
            if records_by_frame[f].area >= cfg.min_count_area:
                activation = f
                break

        growth_logs: list[float] = []
        for f in range(birth + 1, min(birth + cfg.growth_horizon, end) + 1):
            if f in records_by_frame:
                growth_logs.append(math.log(records_by_frame[f].area / max(birth_rec.area, 1)))
        early_growth_log = max(growth_logs) if growth_logs else 0.0
        early_growth_fraction = math.exp(early_growth_log) - 1.0
        site_x, site_y = det.estimate_site(records_by_frame, birth, h, w)
        inlet_start = h - cfg.inlet_exclusion_cells
        inlet_excluded = bool(
            cfg.inlet_exclusion_cells > 0
            and (site_y >= inlet_start or birth_rec.centroid_y >= inlet_start)
        )

        observable_root = (
            not left_censored
            and not has_parent
            and track_length >= cfg.min_track_length
            and not lineage.child_of_merge_or_split
            and not inlet_excluded
        )
        possible = bool(observable_root and activation != "")
        strict = bool(possible and early_growth_log >= math.log1p(cfg.growth_fraction) and not right_censored)
        merge_before_threshold = bool(first_merge is not None and (activation == "" or first_merge <= int(activation)))

        rejection: list[str] = []
        if left_censored:
            rejection.append("left_censored")
        if right_censored:
            rejection.append("right_censored")
        if inlet_excluded:
            rejection.append(f"inlet_exclusion_bottom_{cfg.inlet_exclusion_cells}")
        if has_parent:
            rejection.append("has_parent")
        if track_length < cfg.min_track_length:
            rejection.append("too_short")
        if activation == "":
            rejection.append("below_count_area")
        if possible and not strict:
            rejection.append("possible_not_strict")
        if merge_before_threshold:
            rejection.append("merge_before_threshold")
        if not rejection:
            rejection.append("accepted")

        selected = strict if cfg.event_mode == "strict" else possible
        if selected and activation != "":
            selected = bool((cfg.include_prior_sites and int(activation) <= cfg.end) or (cfg.start <= int(activation) <= cfg.end))

        event = det.EventRow(
            event_id=len(events) + 1,
            lineage_id=lineage.lineage_id,
            birth_frame=birth,
            end_frame=end,
            activation_frame=activation,
            birth_x=birth_rec.centroid_x,
            birth_y=birth_rec.centroid_y,
            site_x=site_x,
            site_y=site_y,
            birth_area=birth_rec.area,
            premerge_max_area=premerge_max,
            early_growth_log=early_growth_log,
            early_growth_fraction=early_growth_fraction,
            track_length=track_length,
            strict=strict,
            possible=possible,
            selected_for_render=selected,
            site_id="",
            left_censored=left_censored,
            right_censored=right_censored,
            inlet_excluded=inlet_excluded,
            merge_before_threshold=merge_before_threshold,
            first_merge_frame=first_merge if first_merge is not None else "",
            rejection_reason=";".join(rejection),
        )
        if selected:
            selected_event_indices.append(len(events))
        events.append(event)

    sites: list[det.SiteRow] = []
    for event_idx in sorted(selected_event_indices, key=lambda idx: (int(events[idx].activation_frame), events[idx].event_id)):
        event = events[event_idx]
        ex, ey = event.site_x, event.site_y
        best_site: det.SiteRow | None = None
        best_dist = float("inf")
        for site in sites:
            dist = math.hypot(ex - site.site_x, ey - site.site_y)
            if dist <= cfg.site_radius and (dist < best_dist or site.site_id < (best_site.site_id if best_site else 10**9)):
                best_site = site
                best_dist = dist
        if best_site is None:
            best_site = det.SiteRow(
                site_id=len(sites) + 1,
                site_x=ex,
                site_y=ey,
                activation_frame=int(event.activation_frame),
            )
            sites.append(best_site)
        best_site.activation_frame = min(best_site.activation_frame, int(event.activation_frame))
        best_site.event_count += 1
        best_site.strict_event_count += int(event.strict)
        best_site.possible_event_count += int(event.possible)
        event.site_id = best_site.site_id
        event.site_x = best_site.site_x
        event.site_y = best_site.site_y
    return events, sites


class OnlineTracker:
    def __init__(self, cfg: det.Config) -> None:
        self.cfg = cfg
        self.lineages: dict[int, det.LineageState] = {}
        self.next_lineage = 1
        self.prevprev_comps: list[det.Component] = []
        self.prevprev_active: dict[int, int] = {}
        self.prev_comps: list[det.Component] = []
        self.prev_active: dict[int, int] = {}
        self.num_components = 0
        self.num_frames = 0

    def parent_score(self, comp: det.Component) -> float:
        best = 0.0
        for lag, comps in ((1, self.prev_comps), (2, self.prevprev_comps)):
            for parent in comps:
                best = max(best, det.best_overlap(parent, comp, self.cfg.max_displacement * lag).score)
        return best

    def new_lineage(self, comp: det.Component, has_parent: bool) -> int:
        lid = self.next_lineage
        self.next_lineage += 1
        state = det.LineageState(lid, comp.frame, has_parent=has_parent)
        state.records.append(det.make_record(lid, comp, self.cfg))
        self.lineages[lid] = state
        return lid

    def process_components(self, cur: list[det.Component]) -> None:
        self.num_frames += 1
        self.num_components += len(cur)
        cur_active: dict[int, int] = {}
        if not self.prev_comps and not self.prevprev_comps and not self.lineages:
            for child_idx, comp in enumerate(cur):
                cur_active[child_idx] = self.new_lineage(comp, has_parent=False)
            self.prev_comps = cur
            self.prev_active = cur_active
            return

        edges = det.plausible_edges(self.prev_comps, cur, self.cfg)
        assigned = det.primary_assignment(edges, len(self.prev_comps), len(cur))
        parents_by_child: dict[int, list[det.Edge]] = {}
        children_by_parent: dict[int, list[det.Edge]] = {}
        for edge in edges:
            parents_by_child.setdefault(edge.child_idx, []).append(edge)
            children_by_parent.setdefault(edge.parent_idx, []).append(edge)

        for child_idx, comp in enumerate(cur):
            candidate_edge = assigned.get(child_idx)
            recovered_gap = False
            if candidate_edge is None and child_idx in parents_by_child:
                candidate_edge = sorted(
                    parents_by_child[child_idx],
                    key=lambda e: (-e.score, abs(e.dx) + abs(e.dy), e.parent_idx),
                )[0]
            if candidate_edge is None and self.cfg.max_gap == 1 and self.prevprev_comps:
                gap_edges = det.plausible_edges(
                    self.prevprev_comps,
                    [comp],
                    self.cfg,
                    max_disp=2 * self.cfg.max_displacement,
                )
                if gap_edges:
                    candidate_edge = sorted(gap_edges, key=lambda e: (-e.score, abs(e.dx) + abs(e.dy), e.parent_idx))[0]
                    recovered_gap = True

            if candidate_edge is not None:
                active = self.prevprev_active if recovered_gap else self.prev_active
                parent_comps = self.prevprev_comps if recovered_gap else self.prev_comps
                parent_lid = active.get(candidate_edge.parent_idx)
                if parent_lid is not None:
                    lid = parent_lid
                    parent_comp = parent_comps[candidate_edge.parent_idx]
                    is_merge = len(parents_by_child.get(child_idx, [])) > 1
                    is_split = len(children_by_parent.get(candidate_edge.parent_idx, [])) > 1 and not recovered_gap
                    if is_merge and self.lineages[lid].first_merge_frame is None:
                        self.lineages[lid].first_merge_frame = comp.frame
                    self.lineages[lid].records.append(
                        det.make_record(
                            lid,
                            comp,
                            self.cfg,
                            candidate_edge,
                            parent_comp,
                            is_merge=is_merge,
                            is_split=is_split,
                            is_composite=is_merge,
                        )
                    )
                    cur_active[child_idx] = lid
                    continue

            cur_active[child_idx] = self.new_lineage(comp, has_parent=self.parent_score(comp) >= self.cfg.parent_overlap)

        self.prevprev_comps = self.prev_comps
        self.prevprev_active = self.prev_active
        self.prev_comps = cur
        self.prev_active = cur_active


def phi_to_mask(phi: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(phi, torch.Tensor):
        arr = phi.detach().cpu().numpy()
    else:
        arr = np.asarray(phi)
    return np.asarray(arr < 0.0, dtype=bool)


def render_sites_overlay(phi: np.ndarray, sites: list[det.SiteRow], path: Path, dot_radius: int, scale: int = 2) -> None:
    base = np.where(np.asarray(phi) < 0.0, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    if scale != 1:
        rgb = cv2.resize(rgb, (rgb.shape[1] * scale, rgb.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    for site in sorted(sites, key=lambda row: (row.activation_frame, row.site_id)):
        x = int(round(site.site_x * scale))
        y = int(round(site.site_y * scale))
        cv2.circle(rgb, (x, y), max(1, int(dot_radius) * scale), (0, 0, 255), thickness=-1, lineType=cv2.LINE_AA)
    cv2.imwrite(str(path), rgb)


def write_outputs(
    *,
    output: Path,
    cfg: det.Config,
    mode: str,
    horizon: int,
    checkpoint_path: Path,
    checkpoint_epoch: int,
    context_start: int,
    context_end: int,
    shape: tuple[int, int],
    tracker: OnlineTracker,
    final_phi: np.ndarray,
    elapsed: float,
    write_tracks: bool,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    events, sites = classify_online_events(tracker.lineages, cfg, shape, context_start, context_end)
    event_fields = list(det.EventRow.__dataclass_fields__.keys())
    site_fields = list(det.SiteRow.__dataclass_fields__.keys())
    det.write_csv(output / "events.csv", (asdict(row) for row in events), event_fields)
    det.write_csv(output / "sites.csv", (asdict(row) for row in sites), site_fields)
    if write_tracks:
        track_fields = list(det.TrackRecord.__dataclass_fields__.keys())
        det.write_csv(output / "tracks.csv", det.track_rows(tracker.lineages), track_fields)
    render_sites_overlay(final_phi, sites, output / "sites_overlay_final.png", cfg.dot_radius)
    summary = {
        "version": f"{det.VERSION}.full_k12_stream",
        "mode": mode,
        "horizon": int(horizon),
        "start_ordinal": START_ORDINAL,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint_epoch),
        "context_start": int(context_start),
        "context_end": int(context_end),
        "num_frames_streamed": int(tracker.num_frames),
        "num_components": int(tracker.num_components),
        "num_lineages": int(len(tracker.lineages)),
        "num_events": int(len(events)),
        "num_strict_events": int(sum(row.strict for row in events)),
        "num_possible_events": int(sum(row.possible for row in events)),
        "num_selected_events": int(sum(row.selected_for_render for row in events)),
        "num_sites": int(len(sites)),
        "elapsed_seconds": float(elapsed),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "outputs": {
            "events_csv": str(output / "events.csv"),
            "sites_csv": str(output / "sites.csv"),
            "tracks_csv": str(output / "tracks.csv") if write_tracks else "",
            "sites_overlay_final": str(output / "sites_overlay_final.png"),
        },
        "completed": True,
    }
    (output / "run_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_one(
    *,
    model: torch.nn.Module,
    config: dict[str, Any],
    phi_stack: np.ndarray,
    static: torch.Tensor,
    mode: str,
    horizon: int,
    output: Path,
    checkpoint_path: Path,
    checkpoint_epoch: int,
    dot_radius: int,
    event_mode: str,
    growth_horizon: int,
    min_track_length: int,
    growth_fraction: float,
    inlet_exclusion_cells: int,
    progress_every: int,
    write_tracks: bool,
    force: bool,
) -> dict[str, Any]:
    run_config = output / "run_config.json"
    if run_config.exists() and not force:
        old = json.loads(run_config.read_text(encoding="utf-8"))
        if old.get("completed"):
            print(f"[full-k12-nucleation] skip existing {mode} h={horizon}: {output}", flush=True)
            return old

    cfg = detector_config(
        output,
        horizon,
        dot_radius,
        event_mode,
        growth_horizon,
        min_track_length,
        growth_fraction,
        inlet_exclusion_cells,
    )
    context_start = max(0, cfg.start - cfg.parent_lookback - cfg.max_gap)
    context_end = cfg.end + max(cfg.growth_horizon, cfg.min_track_length)
    history_k = int(cfg_get(config, "history_k", 20))
    hist_np = initial_history_np(phi_stack, START_ORDINAL, history_k, mode)
    hist = history_to_tensors(hist_np, static.device)
    tracker = OnlineTracker(cfg)
    shape = tuple(hist[-1].shape)
    final_phi = hist[-1].detach().cpu().numpy().astype(np.float32)

    started = time.monotonic()
    print(
        f"[full-k12-nucleation] start mode={mode} horizon={horizon} context_end={context_end} output={output}",
        flush=True,
    )

    for frame in range(context_start, context_end + 1):
        if frame == 0:
            phi = hist[-1]
        else:
            pred = step_case7(model, config, hist, static, history_k, START_ORDINAL, frame - 1)
            hist = hist[-history_k:] + [pred]
            phi = pred
        if frame == cfg.end:
            final_phi = phi.detach().cpu().numpy().astype(np.float32)
        comps = det.extract_components(phi_to_mask(phi), frame, cfg.min_detect_area)
        tracker.process_components(comps)
        if frame > 0 and frame % max(1, progress_every) == 0:
            elapsed = time.monotonic() - started
            print(
                f"[full-k12-nucleation] mode={mode} h={horizon} frame={frame}/{context_end} "
                f"lineages={len(tracker.lineages)} components={tracker.num_components} sps={frame / max(elapsed, 1e-9):.2f}",
                flush=True,
            )

    elapsed = time.monotonic() - started
    summary = write_outputs(
        output=output,
        cfg=cfg,
        mode=mode,
        horizon=horizon,
        checkpoint_path=checkpoint_path,
        checkpoint_epoch=checkpoint_epoch,
        context_start=context_start,
        context_end=context_end,
        shape=shape,
        tracker=tracker,
        final_phi=final_phi,
        elapsed=elapsed,
        write_tracks=write_tracks,
    )
    print(
        f"[full-k12-nucleation] done mode={mode} h={horizon} "
        f"sites={summary['num_sites']} strict={summary['num_strict_events']} possible={summary['num_possible_events']} "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )
    return summary


def load_k12(checkpoint_name: str, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any], np.ndarray, torch.Tensor, Path, int]:
    checkpoint_path = RUN_DIR / checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = load_config(RUN_DIR, checkpoint)
    family = infer_family(config, "auto")
    if family != "case7":
        raise RuntimeError(f"Expected Case7 full-K12 checkpoint, got {family}")
    phi_stack, _ = load_phi_stack(config)
    out_hw = (int(config["image_height"]), int(config["image_width"]))
    heater = load_binary_mask(Path(config["heater_mask_path"]), out_hw)
    x_coord, y_coord = build_coords(out_hw)
    static_np = build_static_features(heater, x_coord, y_coord)
    static = torch.from_numpy(static_np.astype(np.float32)).to(device)
    model = build_model(family, config, checkpoint, device).to(device)
    model.eval()
    return model, config, phi_stack, static, checkpoint_path, int(checkpoint.get("epoch", -1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run nucleation-site detection on streamed full-K12 conditioned inference.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--horizons", default="1000,10000,1000000")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--event-mode", choices=["strict", "possible"], default="strict")
    parser.add_argument("--dot-radius", type=int, default=2)
    parser.add_argument("--growth-horizon", type=int, default=3)
    parser.add_argument("--min-track-length", type=int, default=3)
    parser.add_argument("--growth-fraction", type=float, default=0.25)
    parser.add_argument("--inlet-exclusion-cells", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--write-tracks", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    modes = parse_csv_strings(args.modes)
    bad_modes = [mode for mode in modes if mode not in MODES]
    if bad_modes:
        raise ValueError(f"Unsupported modes: {bad_modes}")
    horizons = parse_csv_ints(args.horizons)
    device = torch.device(args.device)
    model, config, phi_stack, static, checkpoint_path, checkpoint_epoch = load_k12(str(args.checkpoint), device)
    args.output_root.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    for horizon in horizons:
        horizon_label = f"h{horizon:07d}" if horizon >= 1_000_000 else f"h{horizon:06d}"
        for mode in modes:
            output = args.output_root / horizon_label / mode
            summary = run_one(
                model=model,
                config=config,
                phi_stack=phi_stack,
                static=static,
                mode=mode,
                horizon=int(horizon),
                output=output,
                checkpoint_path=checkpoint_path,
                checkpoint_epoch=checkpoint_epoch,
                dot_radius=int(args.dot_radius),
                event_mode=str(args.event_mode),
                growth_horizon=int(args.growth_horizon),
                min_track_length=int(args.min_track_length),
                growth_fraction=float(args.growth_fraction),
                inlet_exclusion_cells=int(args.inlet_exclusion_cells),
                progress_every=int(args.progress_every),
                write_tracks=bool(args.write_tracks),
                force=bool(args.force),
            )
            summaries.append(summary)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

    manifest = {
        "output_root": str(args.output_root),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint_epoch,
        "modes": modes,
        "horizons": horizons,
        "event_mode": args.event_mode,
        "growth_horizon": int(args.growth_horizon),
        "min_track_length": int(args.min_track_length),
        "growth_fraction": float(args.growth_fraction),
        "inlet_exclusion_cells": int(args.inlet_exclusion_cells),
        "write_tracks": bool(args.write_tracks),
        "summaries": summaries,
        "completed": True,
    }
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
