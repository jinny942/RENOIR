from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
from functools import lru_cache
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "runs" / "informer_upgrade"
MANIFEST_PATH = REPO_ROOT / "data" / "informer_upgrade_manifest.csv"


@dataclass(frozen=True)
class InformerUpgradeBodySpec:
    key: str
    script_relative_path: str
    legacy_source_relative_path: str
    content_hash: str
    notes: str

    @property
    def script_path(self) -> Path:
        return REPO_ROOT / self.script_relative_path

    @property
    def legacy_source_path(self) -> Path:
        return REPO_ROOT / self.legacy_source_relative_path


@dataclass(frozen=True)
class InformerUpgradeManifestEntry:
    entry_kind: str
    source_name: str
    relative_path: str
    strategy_tag: str
    run_status: str
    protocol_level: str
    body_key: str
    content_hash: str
    timestamp: str
    is_best_current_snapshot: bool

    @property
    def path(self) -> Path:
        return REPO_ROOT / self.relative_path


@dataclass(frozen=True)
class InformerUpgradeStrategySpec:
    strategy_tag: str
    default_body_key: str
    default_run_status: str
    default_protocol_level: str
    newest_top_level_relative_path: str | None
    newest_campaign_relative_path: str | None
    notes: str

    @property
    def newest_top_level_path(self) -> Path | None:
        if self.newest_top_level_relative_path is None:
            return None
        return REPO_ROOT / self.newest_top_level_relative_path

    @property
    def newest_campaign_path(self) -> Path | None:
        if self.newest_campaign_relative_path is None:
            return None
        return REPO_ROOT / self.newest_campaign_relative_path


BODY_SPECS: dict[str, InformerUpgradeBodySpec] = {
    "score_v1_basic": InformerUpgradeBodySpec(
        key="score_v1_basic",
        script_relative_path="tasks/informer_upgrade_bodies/body_score_v1_basic.py",
        legacy_source_relative_path=(
            "trashbin_A/informer_upgrade_zoo_legacy/"
            "mini_renoir_smoke_informer_for_upgrade__boundary_loss__20260321_173100.py"
        ),
        content_hash="d029faa5ee1f",
        notes="Earliest campaign body with single campaign_score and no v2/v3 ranking layers.",
    ),
    "score_v2_refine_multiscale": InformerUpgradeBodySpec(
        key="score_v2_refine_multiscale",
        script_relative_path="tasks/informer_upgrade_bodies/body_score_v2_refine_multiscale.py",
        legacy_source_relative_path=(
            "trashbin_A/informer_upgrade_zoo_legacy/"
            "mini_renoir_smoke_informer_for_upgrade__refine2_multiscale__20260321_180020.py"
        ),
        content_hash="12e11982229c",
        notes="Adds campaign_score_v2 and the first broader refine/multiscale family.",
    ),
    "score_v2_defectcorr": InformerUpgradeBodySpec(
        key="score_v2_defectcorr",
        script_relative_path="tasks/informer_upgrade_bodies/body_score_v2_defectcorr.py",
        legacy_source_relative_path=(
            "trashbin_A/informer_upgrade_zoo_legacy/"
            "mini_renoir_smoke_informer_for_upgrade__refine2_shared_defectcorr__20260321_180200.py"
        ),
        content_hash="324ebcd3bb5c",
        notes="Defect-correction branch that still ranks on v2 scoring.",
    ),
    "score_v3_baseline_transfer": InformerUpgradeBodySpec(
        key="score_v3_baseline_transfer",
        script_relative_path="tasks/informer_upgrade_bodies/body_score_v3_baseline_transfer.py",
        legacy_source_relative_path=(
            "trashbin_A/informer_upgrade_zoo_legacy/"
            "mini_renoir_smoke_informer_for_upgrade__baseline_curriculum_medium_ckpt__20260321_181003.py"
        ),
        content_hash="dc24064ef27a",
        notes="First transfer-aware body with campaign_score_v3 and medium/full ranking logic.",
    ),
    "score_v3_refine_transfer": InformerUpgradeBodySpec(
        key="score_v3_refine_transfer",
        script_relative_path="tasks/informer_upgrade_bodies/body_score_v3_refine_transfer.py",
        legacy_source_relative_path=(
            "trashbin_A/informer_upgrade_zoo_legacy/"
            "mini_renoir_smoke_informer_for_upgrade__best_transfer_aware_refine_hybrid__20260321_181013.py"
        ),
        content_hash="25a45987a75b",
        notes="Transfer-aware refinement family promoted after the initial v3 baseline phase.",
    ),
    "score_v3_seedgrid_campaign": InformerUpgradeBodySpec(
        key="score_v3_seedgrid_campaign",
        script_relative_path="tasks/informer_upgrade_bodies/body_score_v3_seedgrid_campaign.py",
        legacy_source_relative_path="trashbin_A/informer_upgrade_zoo_legacy/best_current_variant.py",
        content_hash="35cd89039669",
        notes="Best-current snapshot and seedgrid/EMA/checkpoint-averaging campaign phase.",
    ),
    "score_v3_champion_campaign": InformerUpgradeBodySpec(
        key="score_v3_champion_campaign",
        script_relative_path="tasks/informer_upgrade_bodies/body_score_v3_champion_campaign.py",
        legacy_source_relative_path=(
            "trashbin_A/informer_upgrade_zoo_legacy/"
            "mini_renoir_smoke_informer_for_upgrade__champion_plus_curvaware_soft_light__20260321_211744.py"
        ),
        content_hash="98978f91f5ae",
        notes="Late champion/campaign body covering the final promoted curvaware family and related refresh runs.",
    ),
}


def body_choices() -> tuple[str, ...]:
    return tuple(BODY_SPECS)


def get_body_spec(key: str) -> InformerUpgradeBodySpec:
    try:
        return BODY_SPECS[key]
    except KeyError as exc:
        raise KeyError(f"unknown informer-upgrade body {key!r}") from exc


def body_spec_to_dict(spec: InformerUpgradeBodySpec) -> dict[str, object]:
    payload = asdict(spec)
    payload["script_path"] = str(spec.script_path)
    payload["legacy_source_path"] = str(spec.legacy_source_path)
    return payload


def manifest_entry_to_dict(entry: InformerUpgradeManifestEntry) -> dict[str, object]:
    payload = asdict(entry)
    payload["path"] = str(entry.path)
    return payload


@lru_cache(maxsize=1)
def load_manifest_entries() -> tuple[InformerUpgradeManifestEntry, ...]:
    if not MANIFEST_PATH.exists():
        return ()
    entries: list[InformerUpgradeManifestEntry] = []
    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            entries.append(
                InformerUpgradeManifestEntry(
                    entry_kind=row["entry_kind"],
                    source_name=row["source_name"],
                    relative_path=row["relative_path"],
                    strategy_tag=row["strategy_tag"],
                    run_status=row["run_status"],
                    protocol_level=row["protocol_level"],
                    body_key=row["body_key"],
                    content_hash=row["content_hash"],
                    timestamp=row["timestamp"],
                    is_best_current_snapshot=row["is_best_current_snapshot"] == "1",
                )
            )
    return tuple(entries)


@lru_cache(maxsize=1)
def strategy_specs() -> tuple[InformerUpgradeStrategySpec, ...]:
    entries = load_manifest_entries()
    grouped: dict[str, list[InformerUpgradeManifestEntry]] = {}
    for entry in entries:
        if not entry.strategy_tag:
            continue
        grouped.setdefault(entry.strategy_tag, []).append(entry)

    specs: list[InformerUpgradeStrategySpec] = []
    for strategy_tag, group in grouped.items():
        top_level = sorted(
            (entry for entry in group if entry.entry_kind == "top_level"),
            key=lambda entry: (entry.timestamp, entry.source_name),
        )
        campaign = sorted(
            (entry for entry in group if entry.entry_kind == "campaign_run"),
            key=lambda entry: (entry.timestamp, entry.source_name),
        )
        newest_top_level = top_level[-1] if top_level else None
        newest_campaign = campaign[-1] if campaign else None
        preferred = newest_top_level or newest_campaign or group[-1]
        default_run_status = (
            newest_campaign.run_status
            if newest_campaign is not None and newest_campaign.run_status
            else preferred.run_status
            or "hybrid"
        )
        default_protocol_level = (
            newest_campaign.protocol_level
            if newest_campaign is not None and newest_campaign.protocol_level
            else ("smoke" if default_run_status == "smoke" else "full")
        )
        notes = BODY_SPECS[preferred.body_key].notes
        specs.append(
            InformerUpgradeStrategySpec(
                strategy_tag=strategy_tag,
                default_body_key=preferred.body_key,
                default_run_status=default_run_status,
                default_protocol_level=default_protocol_level,
                newest_top_level_relative_path=(
                    newest_top_level.relative_path if newest_top_level is not None else None
                ),
                newest_campaign_relative_path=(
                    newest_campaign.relative_path if newest_campaign is not None else None
                ),
                notes=notes,
            )
        )

    return tuple(sorted(specs, key=lambda spec: spec.strategy_tag))


def strategy_choices() -> tuple[str, ...]:
    return tuple(spec.strategy_tag for spec in strategy_specs())


def get_strategy_spec(strategy_tag: str) -> InformerUpgradeStrategySpec | None:
    for spec in strategy_specs():
        if spec.strategy_tag == strategy_tag:
            return spec
    return None


def strategy_spec_to_dict(spec: InformerUpgradeStrategySpec) -> dict[str, object]:
    payload = asdict(spec)
    payload["newest_top_level_path"] = (
        str(spec.newest_top_level_path) if spec.newest_top_level_path is not None else None
    )
    payload["newest_campaign_path"] = (
        str(spec.newest_campaign_path) if spec.newest_campaign_path is not None else None
    )
    return payload


def default_strategy_tag() -> str:
    promoted = [
        entry
        for entry in load_manifest_entries()
        if entry.entry_kind == "campaign_run" and entry.run_status == "promoted" and entry.strategy_tag
    ]
    if promoted:
        return max(promoted, key=lambda entry: (entry.timestamp, entry.source_name)).strategy_tag

    specs = strategy_specs()
    if specs:
        return specs[0].strategy_tag
    return "original"
