#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


VERSION = "2026-06-21"
IMAGE_EXTS = {".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg"}


def natural_key(path: Path) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


@dataclass(frozen=True)
class Config:
    input: Path
    output: Path
    start: int
    end: int
    index_base: int = 0
    black_threshold: int = 127
    invert_mask: bool = False
    event_mode: str = "strict"
    include_prior_sites: bool = False
    window: int = 10
    parent_lookback: int = 2
    growth_horizon: int = 3
    min_detect_area: int = 4
    min_count_area: int = 8
    min_diameter: float | None = None
    dx: float | None = None
    dy: float | None = None
    dt: float = 1.0
    min_track_length: int = 3
    growth_fraction: float = 0.25
    max_displacement: int = 6
    link_overlap: float = 0.50
    parent_overlap: float = 0.50
    max_gap: int = 1
    site_radius: float = 2.0
    inlet_exclusion_cells: int = 0
    dot_radius: int = 4
    write_video: bool = False
    fps: float = 12.0
    save_debug: bool = False


@dataclass
class Component:
    component_id: int
    frame: int
    area: int
    centroid_x: float
    centroid_y: float
    bbox: tuple[int, int, int, int]
    xs: np.ndarray
    ys: np.ndarray
    mask: np.ndarray


@dataclass
class TrackRecord:
    lineage_id: int
    frame: int
    component_id: int
    area: int
    equivalent_diameter: float
    centroid_x: float
    centroid_y: float
    delta_x: float = 0.0
    delta_y: float = 0.0
    speed: float = 0.0
    growth_log_rate: float = 0.0
    area_ratio: float = 1.0
    retained_old_fraction: float = 1.0
    covered_new_fraction: float = 1.0
    is_merge: bool = False
    is_split: bool = False
    is_composite: bool = False


@dataclass
class LineageState:
    lineage_id: int
    birth_frame: int
    has_parent: bool = False
    child_of_merge_or_split: bool = False
    records: list[TrackRecord] = field(default_factory=list)
    first_merge_frame: int | None = None


@dataclass
class Edge:
    parent_idx: int
    child_idx: int
    score: float
    dx: int
    dy: int
    intersection: int


@dataclass
class EventRow:
    event_id: int
    lineage_id: int
    birth_frame: int
    end_frame: int
    activation_frame: int | str
    birth_x: float
    birth_y: float
    site_x: float
    site_y: float
    birth_area: int
    premerge_max_area: int
    early_growth_log: float
    early_growth_fraction: float
    track_length: int
    strict: bool
    possible: bool
    selected_for_render: bool
    site_id: int | str
    left_censored: bool
    right_censored: bool
    inlet_excluded: bool
    merge_before_threshold: bool
    first_merge_frame: int | str
    rejection_reason: str


@dataclass
class SiteRow:
    site_id: int
    site_x: float
    site_y: float
    activation_frame: int
    event_count: int = 0
    strict_event_count: int = 0
    possible_event_count: int = 0


def parse_args(argv: list[str] | None = None) -> Config:
    p = argparse.ArgumentParser(description="Detect cumulative operational nucleation-site candidates.")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--start", required=True, type=int)
    p.add_argument("--end", required=True, type=int)
    p.add_argument("--index-base", type=int, choices=[0, 1], default=0)
    p.add_argument("--black-threshold", type=int, default=127)
    p.add_argument("--invert-mask", action="store_true")
    p.add_argument("--event-mode", choices=["strict", "possible"], default="strict")
    p.add_argument("--include-prior-sites", action="store_true")
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--parent-lookback", type=int, default=2)
    p.add_argument("--growth-horizon", type=int, default=3)
    p.add_argument("--min-detect-area", type=int, default=4)
    p.add_argument("--min-count-area", type=int, default=8)
    p.add_argument("--min-diameter", type=float, default=None)
    p.add_argument("--dx", type=float, default=None)
    p.add_argument("--dy", type=float, default=None)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--min-track-length", type=int, default=3)
    p.add_argument("--growth-fraction", type=float, default=0.25)
    p.add_argument("--max-displacement", type=int, default=6)
    p.add_argument("--link-overlap", type=float, default=0.50)
    p.add_argument("--parent-overlap", type=float, default=0.50)
    p.add_argument("--max-gap", type=int, default=1)
    p.add_argument("--site-radius", type=float, default=2.0)
    p.add_argument("--inlet-exclusion-cells", type=int, default=0, help="Reject nucleation candidates in the bottom N image rows.")
    p.add_argument("--dot-radius", type=int, default=4)
    p.add_argument("--write-video", action="store_true")
    p.add_argument("--fps", type=float, default=12.0)
    p.add_argument("--save-debug", action="store_true")
    args = p.parse_args(argv)
    return Config(**vars(args))


def validate_config(cfg: Config) -> Config:
    if cfg.index_base == 1:
        start = cfg.start - 1
        end = cfg.end - 1
    else:
        start = cfg.start
        end = cfg.end
    if start < 0 or end < start:
        raise ValueError(f"invalid frame interval after index normalization: start={start}, end={end}")
    if cfg.window > 10:
        raise ValueError("--window must be <= 10 for this operational definition")
    if cfg.max_gap > 1:
        raise ValueError("--max-gap must be <= 1 for this operational definition")
    if cfg.inlet_exclusion_cells < 0:
        raise ValueError("--inlet-exclusion-cells must be >= 0")
    if cfg.min_diameter is not None:
        if cfg.dx is None or cfg.dy is None:
            raise ValueError("--min-diameter requires --dx and --dy")
        min_count_area = int(math.ceil(math.pi * cfg.min_diameter**2 / (4.0 * cfg.dx * cfg.dy)))
    else:
        min_count_area = cfg.min_count_area
    return Config(**{**asdict(cfg), "start": start, "end": end, "index_base": 0, "min_count_area": min_count_area})


def input_frames(input_path: Path) -> list[Path]:
    if input_path.is_dir():
        frames = sorted((p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTS), key=natural_key)
    else:
        frames = sorted(input_path.parent.glob(input_path.name), key=natural_key)
    if not frames:
        raise FileNotFoundError(f"no image frames found for {input_path}")
    return frames


def load_grayscale(frames: list[Path]) -> list[np.ndarray]:
    images: list[np.ndarray] = []
    shape: tuple[int, int] | None = None
    for path in frames:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"failed to read image: {path}")
        if shape is None:
            shape = img.shape
        elif img.shape != shape:
            raise ValueError(f"shape mismatch for {path}: got {img.shape}, expected {shape}")
        images.append(img)
    return images


def vapor_mask(gray: np.ndarray, cfg: Config) -> np.ndarray:
    mask = gray <= cfg.black_threshold
    return ~mask if cfg.invert_mask else mask


def extract_components(mask: np.ndarray, frame: int, min_area: int) -> list[Component]:
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    comps: list[Component] = []
    component_id = 0
    for label in range(1, num):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        ys, xs = np.nonzero(labels == label)
        x0 = int(stats[label, cv2.CC_STAT_LEFT])
        y0 = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        comp_mask = labels == label
        component_id += 1
        comps.append(
            Component(
                component_id=component_id,
                frame=frame,
                area=area,
                centroid_x=float(centroids[label][0]),
                centroid_y=float(centroids[label][1]),
                bbox=(x0, y0, x0 + w - 1, y0 + h - 1),
                xs=xs.astype(np.int16),
                ys=ys.astype(np.int16),
                mask=comp_mask,
            )
        )
    return comps


def bbox_can_overlap(a: Component, b: Component, max_disp: int) -> bool:
    ax0, ay0, ax1, ay1 = a.bbox
    bx0, by0, bx1, by1 = b.bbox
    return not (
        ax1 + max_disp < bx0
        or bx1 + max_disp < ax0
        or ay1 + max_disp < by0
        or by1 + max_disp < ay0
    )


def shifted_intersection(a: Component, b: Component, dx: int, dy: int) -> int:
    xs = a.xs.astype(np.int32) + dx
    ys = a.ys.astype(np.int32) + dy
    h, w = b.mask.shape
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if not np.any(valid):
        return 0
    return int(np.count_nonzero(b.mask[ys[valid], xs[valid]]))


def best_overlap(a: Component, b: Component, max_disp: int) -> Edge:
    best = Edge(-1, -1, 0.0, 0, 0, 0)
    denom = max(1, min(a.area, b.area))
    if not bbox_can_overlap(a, b, max_disp):
        return best
    for dy in range(-max_disp, max_disp + 1):
        for dx in range(-max_disp, max_disp + 1):
            inter = shifted_intersection(a, b, dx, dy)
            score = inter / denom
            if (
                score > best.score
                or (score == best.score and abs(dx) + abs(dy) < abs(best.dx) + abs(best.dy))
                or (
                    score == best.score
                    and abs(dx) + abs(dy) == abs(best.dx) + abs(best.dy)
                    and (dy, dx) < (best.dy, best.dx)
                )
            ):
                best = Edge(-1, -1, score, dx, dy, inter)
    return best


def plausible_edges(prev: list[Component], cur: list[Component], cfg: Config, max_disp: int | None = None) -> list[Edge]:
    if max_disp is None:
        max_disp = cfg.max_displacement
    edges: list[Edge] = []
    for i, a in enumerate(prev):
        for j, b in enumerate(cur):
            e = best_overlap(a, b, max_disp)
            if e.score >= cfg.link_overlap:
                e.parent_idx = i
                e.child_idx = j
                edges.append(e)
    return edges


def primary_assignment(edges: list[Edge], n_parent: int, n_child: int) -> dict[int, Edge]:
    if not edges or n_parent == 0 or n_child == 0:
        return {}
    score = np.full((n_parent, n_child), -1.0, dtype=np.float64)
    edge_map: dict[tuple[int, int], Edge] = {}
    for e in edges:
        prev = score[e.parent_idx, e.child_idx]
        if e.score > prev:
            score[e.parent_idx, e.child_idx] = e.score
            edge_map[(e.parent_idx, e.child_idx)] = e
    rows, cols = linear_sum_assignment(-score)
    assigned: dict[int, Edge] = {}
    for r, c in zip(rows, cols):
        if score[r, c] >= 0:
            assigned[c] = edge_map[(int(r), int(c))]
    return assigned


def equivalent_diameter(area: int, cfg: Config) -> float:
    if cfg.dx is not None and cfg.dy is not None:
        return float(2.0 * math.sqrt(area * cfg.dx * cfg.dy / math.pi))
    return float(2.0 * math.sqrt(area / math.pi))


def make_record(
    lineage_id: int,
    comp: Component,
    cfg: Config,
    edge: Edge | None = None,
    parent_comp: Component | None = None,
    is_merge: bool = False,
    is_split: bool = False,
    is_composite: bool = False,
) -> TrackRecord:
    delta_x = float(edge.dx) if edge else 0.0
    delta_y = float(edge.dy) if edge else 0.0
    speed = float(math.hypot(delta_x * (cfg.dx or 1.0), delta_y * (cfg.dy or 1.0)) / max(cfg.dt, 1e-12))
    if edge and parent_comp:
        area_ratio = comp.area / max(parent_comp.area, 1)
        growth_log_rate = math.log(area_ratio) / max(cfg.dt, 1e-12)
        retained_old_fraction = edge.intersection / max(parent_comp.area, 1)
        covered_new_fraction = edge.intersection / max(comp.area, 1)
    else:
        area_ratio = 1.0
        growth_log_rate = 0.0
        retained_old_fraction = 1.0
        covered_new_fraction = 1.0
    return TrackRecord(
        lineage_id=lineage_id,
        frame=comp.frame,
        component_id=comp.component_id,
        area=comp.area,
        equivalent_diameter=equivalent_diameter(comp.area, cfg),
        centroid_x=comp.centroid_x,
        centroid_y=comp.centroid_y,
        delta_x=delta_x,
        delta_y=delta_y,
        speed=speed,
        growth_log_rate=growth_log_rate,
        area_ratio=area_ratio,
        retained_old_fraction=retained_old_fraction,
        covered_new_fraction=covered_new_fraction,
        is_merge=is_merge,
        is_split=is_split,
        is_composite=is_composite,
    )


def build_tracks(components_by_frame: list[list[Component]], cfg: Config) -> dict[int, LineageState]:
    lineages: dict[int, LineageState] = {}
    active_by_component: dict[tuple[int, int], int] = {}
    next_lineage = 1

    if not components_by_frame:
        return lineages

    for idx, comp in enumerate(components_by_frame[0]):
        lid = next_lineage
        next_lineage += 1
        state = LineageState(lid, comp.frame)
        state.records.append(make_record(lid, comp, cfg))
        lineages[lid] = state
        active_by_component[(0, idx)] = lid

    for t in range(len(components_by_frame) - 1):
        prev = components_by_frame[t]
        cur = components_by_frame[t + 1]
        edges = plausible_edges(prev, cur, cfg)
        assigned = primary_assignment(edges, len(prev), len(cur))
        parents_by_child: dict[int, list[Edge]] = {}
        children_by_parent: dict[int, list[Edge]] = {}
        for e in edges:
            parents_by_child.setdefault(e.child_idx, []).append(e)
            children_by_parent.setdefault(e.parent_idx, []).append(e)

        for child_idx, comp in enumerate(cur):
            candidate_edge = assigned.get(child_idx)
            recovered_gap = False
            if candidate_edge is None and child_idx in parents_by_child:
                candidate_edge = sorted(
                    parents_by_child[child_idx],
                    key=lambda e: (-e.score, abs(e.dx) + abs(e.dy), e.parent_idx),
                )[0]
            if candidate_edge is None and cfg.max_gap == 1 and t >= 1:
                gap_prev = components_by_frame[t - 1]
                gap_edges = plausible_edges(gap_prev, [comp], cfg, max_disp=2 * cfg.max_displacement)
                if gap_edges:
                    candidate_edge = sorted(gap_edges, key=lambda e: (-e.score, abs(e.dx) + abs(e.dy), e.parent_idx))[0]
                    recovered_gap = True

            if candidate_edge is not None:
                parent_frame_index = t - 1 if recovered_gap else t
                parent_comp_index = candidate_edge.parent_idx
                parent_lid = active_by_component.get((parent_frame_index, parent_comp_index))
                if parent_lid is None:
                    candidate_edge = None
                else:
                    lid = parent_lid
                    parent_comp = components_by_frame[parent_frame_index][parent_comp_index]
                    is_merge = len(parents_by_child.get(child_idx, [])) > 1
                    is_split = len(children_by_parent.get(parent_comp_index, [])) > 1 and not recovered_gap
                    if is_merge and lineages[lid].first_merge_frame is None:
                        lineages[lid].first_merge_frame = comp.frame
                    if is_merge or is_split:
                        lineages[lid].child_of_merge_or_split = lineages[lid].child_of_merge_or_split or False
                    rec = make_record(
                        lid,
                        comp,
                        cfg,
                        candidate_edge,
                        parent_comp,
                        is_merge=is_merge,
                        is_split=is_split,
                        is_composite=is_merge,
                    )
                    lineages[lid].records.append(rec)
                    active_by_component[(t + 1, child_idx)] = lid
                    continue

            lid = next_lineage
            next_lineage += 1
            state = LineageState(lid, comp.frame)
            state.records.append(make_record(lid, comp, cfg))
            lineages[lid] = state
            active_by_component[(t + 1, child_idx)] = lid

    return lineages


def parent_score_for_birth(
    lineage: LineageState, components_by_global_frame: dict[int, list[Component]], birth_comp: Component, cfg: Config
) -> float:
    best = 0.0
    b = birth_comp.frame
    for lag in range(1, cfg.parent_lookback + 1):
        parent_frame = b - lag
        if parent_frame < 0:
            continue
        for parent in components_by_global_frame.get(parent_frame, []):
            score = best_overlap(parent, birth_comp, cfg.max_displacement * lag).score
            best = max(best, score)
    return best


def largest_record_by_frame(records: list[TrackRecord]) -> dict[int, TrackRecord]:
    by_frame: dict[int, TrackRecord] = {}
    for rec in records:
        old = by_frame.get(rec.frame)
        if old is None or rec.area > old.area or (rec.area == old.area and rec.component_id < old.component_id):
            by_frame[rec.frame] = rec
    return by_frame


def estimate_site(records_by_frame: dict[int, TrackRecord], birth: int, h: int, w: int) -> tuple[float, float]:
    birth_rec = records_by_frame[birth]
    deltas: list[tuple[float, float]] = []
    for frame in range(birth + 1, birth + 4):
        rec = records_by_frame.get(frame)
        if rec is not None and (rec.delta_x != 0.0 or rec.delta_y != 0.0):
            deltas.append((rec.delta_x, rec.delta_y))
    if deltas:
        dx = float(np.median([d[0] for d in deltas]))
        dy = float(np.median([d[1] for d in deltas]))
    else:
        dx = 0.0
        dy = 0.0
    x = min(max(birth_rec.centroid_x - 0.5 * dx, 0.0), w - 1.0)
    y = min(max(birth_rec.centroid_y - 0.5 * dy, 0.0), h - 1.0)
    return x, y


def classify_events(
    lineages: dict[int, LineageState],
    components_by_frame: list[list[Component]],
    cfg: Config,
    shape: tuple[int, int],
    context_start: int,
    context_end: int,
) -> tuple[list[EventRow], list[SiteRow]]:
    h, w = shape
    events: list[EventRow] = []
    selected_event_indices: list[int] = []

    comp_lookup: dict[tuple[int, int], Component] = {}
    components_by_global_frame: dict[int, list[Component]] = {}
    for frame_comps in components_by_frame:
        if frame_comps:
            components_by_global_frame[frame_comps[0].frame] = frame_comps
        for comp in frame_comps:
            comp_lookup[(comp.frame, comp.component_id)] = comp

    for lineage in sorted(lineages.values(), key=lambda s: s.lineage_id):
        if not lineage.records:
            continue
        records_by_frame = largest_record_by_frame(lineage.records)
        frames = sorted(records_by_frame)
        birth = frames[0]
        end = frames[-1]
        birth_rec = records_by_frame[birth]
        birth_comp = comp_lookup[(birth_rec.frame, birth_rec.component_id)]
        track_length = len(frames)
        left_censored = birth == context_start
        required_future = max(cfg.growth_horizon, cfg.min_track_length - 1)
        right_censored = track_length < cfg.min_track_length or birth + required_future > context_end
        parent_score = parent_score_for_birth(lineage, components_by_global_frame, birth_comp, cfg)
        has_parent = lineage.has_parent or parent_score >= cfg.parent_overlap

        first_merge = lineage.first_merge_frame
        premerge_frames = [f for f in frames if first_merge is None or f < first_merge]
        premerge_records = [records_by_frame[f] for f in premerge_frames]
        premerge_max = max((r.area for r in premerge_records), default=birth_rec.area)
        activation = ""
        for f in premerge_frames:
            if records_by_frame[f].area >= cfg.min_count_area:
                activation = f
                break

        growth_logs = []
        for f in range(birth + 1, min(birth + cfg.growth_horizon, end) + 1):
            if f in records_by_frame:
                growth_logs.append(math.log(records_by_frame[f].area / max(birth_rec.area, 1)))
        early_growth_log = max(growth_logs) if growth_logs else 0.0
        early_growth_fraction = math.exp(early_growth_log) - 1.0
        site_x, site_y = estimate_site(records_by_frame, birth, h, w)
        inlet_start = h - cfg.inlet_exclusion_cells
        inlet_excluded = bool(
            cfg.inlet_exclusion_cells > 0
            and (
                site_y >= inlet_start
                or birth_rec.centroid_y >= inlet_start
                or birth_comp.bbox[3] >= inlet_start
            )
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
            rejection.append(f"parent_overlap_{parent_score:.3f}")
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

        selected = False
        if cfg.event_mode == "strict":
            selected = strict
        else:
            selected = possible
        if selected and activation != "":
            selected = bool((cfg.include_prior_sites and int(activation) <= cfg.end) or (cfg.start <= int(activation) <= cfg.end))

        event = EventRow(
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

    sites: list[SiteRow] = []
    for event_idx in sorted(selected_event_indices, key=lambda idx: (int(events[idx].activation_frame), events[idx].event_id)):
        event = events[event_idx]
        ex, ey = event.site_x, event.site_y
        best_site: SiteRow | None = None
        best_dist = float("inf")
        for site in sites:
            dist = math.hypot(ex - site.site_x, ey - site.site_y)
            if dist <= cfg.site_radius and (dist < best_dist or site.site_id < (best_site.site_id if best_site else 10**9)):
                best_site = site
                best_dist = dist
        if best_site is None:
            best_site = SiteRow(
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


def track_rows(lineages: dict[int, LineageState]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for lineage in sorted(lineages.values(), key=lambda s: s.lineage_id):
        for rec in sorted(lineage.records, key=lambda r: (r.frame, r.component_id)):
            rows.append(asdict(rec))
    return rows


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def render_outputs(frames: list[Path], images: list[np.ndarray], sites: list[SiteRow], cfg: Config) -> None:
    annotated_dir = cfg.output / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    sites_sorted = sorted(sites, key=lambda s: (s.activation_frame, s.site_id))
    video_writer = None
    if cfg.write_video:
        h, w = images[0].shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(cfg.output / "annotated.mp4"), fourcc, cfg.fps, (w, h))
    for t in range(cfg.start, cfg.end + 1):
        rgb = cv2.cvtColor(images[t], cv2.COLOR_GRAY2BGR)
        for site in sites_sorted:
            if site.activation_frame <= t:
                x = int(round(site.site_x))
                y = int(round(site.site_y))
                cv2.circle(rgb, (x, y), cfg.dot_radius, (0, 0, 255), thickness=-1, lineType=cv2.LINE_AA)
        out_path = annotated_dir / f"{frames[t].stem}.png"
        cv2.imwrite(str(out_path), rgb)
        if video_writer is not None:
            video_writer.write(rgb)
    if video_writer is not None:
        video_writer.release()


def process(cfg: Config) -> dict[str, object]:
    cfg = validate_config(cfg)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    frames = input_frames(cfg.input)
    if cfg.end >= len(frames):
        raise ValueError(f"--end {cfg.end} exceeds available frames {len(frames)}")
    images = load_grayscale(frames)
    context_start = max(0, cfg.start - cfg.parent_lookback - cfg.max_gap)
    context_end = min(len(frames) - 1, cfg.end + max(cfg.growth_horizon, cfg.min_track_length))
    masks = [vapor_mask(images[idx], cfg) for idx in range(context_start, context_end + 1)]
    components_by_frame = [
        extract_components(mask, context_start + local_idx, cfg.min_detect_area)
        for local_idx, mask in enumerate(masks)
    ]
    lineages = build_tracks(components_by_frame, cfg)
    events, sites = classify_events(lineages, components_by_frame, cfg, images[0].shape, context_start, context_end)

    cfg.output.mkdir(parents=True, exist_ok=True)
    render_outputs(frames, images, sites, cfg)

    event_fields = list(EventRow.__dataclass_fields__.keys())
    site_fields = list(SiteRow.__dataclass_fields__.keys())
    track_fields = list(TrackRecord.__dataclass_fields__.keys())
    write_csv(cfg.output / "events.csv", (asdict(e) for e in events), event_fields)
    write_csv(cfg.output / "sites.csv", (asdict(s) for s in sites), site_fields)
    write_csv(cfg.output / "tracks.csv", track_rows(lineages), track_fields)
    resolved = {
        "version": VERSION,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "num_input_frames": len(frames),
        "context_start": context_start,
        "context_end": context_end,
        "input_frames": [str(p) for p in frames],
        "num_components": int(sum(len(c) for c in components_by_frame)),
        "num_lineages": int(len(lineages)),
        "num_events": int(len(events)),
        "num_strict_events": int(sum(e.strict for e in events)),
        "num_possible_events": int(sum(e.possible for e in events)),
        "num_selected_events": int(sum(e.selected_for_render for e in events)),
        "num_sites": int(len(sites)),
    }
    (cfg.output / "run_config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    logging.info(
        "frames=%d output=%d components=%d lineages=%d strict=%d possible=%d rendered=%d sites=%d",
        len(frames),
        cfg.end - cfg.start + 1,
        resolved["num_components"],
        len(lineages),
        resolved["num_strict_events"],
        resolved["num_possible_events"],
        resolved["num_selected_events"],
        len(sites),
    )
    return resolved


def main(argv: list[str] | None = None) -> int:
    try:
        cfg = parse_args(argv)
        process(cfg)
    except Exception as exc:
        logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
        logging.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
