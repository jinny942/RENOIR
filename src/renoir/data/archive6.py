from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "runs" / "archive6"


@dataclass(frozen=True)
class Archive6VariantSpec:
    key: str
    variant_name: str
    variant_slug: str
    legacy_relative_path: str
    baseline_metrics_relative_path: str
    use_state_recon: bool
    use_latent_consistency: bool
    use_split_latent: bool
    state_recon_u_weight: float
    state_recon_phi_weight: float
    next_state_recon_u_weight: float
    next_state_recon_phi_weight: float
    single_state_recon_weight: float
    single_next_recon_weight: float
    latent_consistency_weight: float
    current_latent_consistency_weight: float
    u_latent_channels: int
    phi_latent_channels: int
    notes: str

    @property
    def legacy_path(self) -> Path:
        return REPO_ROOT / self.legacy_relative_path

    @property
    def baseline_metrics_path(self) -> Path:
        return REPO_ROOT / self.baseline_metrics_relative_path


@dataclass(frozen=True)
class Archive6SubclusterStatus:
    key: str
    formulation: str
    status: str
    canonical_surface: str
    archived_relative_path: str | None
    notes: str

    @property
    def archived_path(self) -> Path | None:
        if self.archived_relative_path is None:
            return None
        return REPO_ROOT / self.archived_relative_path


ARCHIVE6_VARIANTS: dict[str, Archive6VariantSpec] = {
    "archive6_state_recon": Archive6VariantSpec(
        key="archive6_state_recon",
        variant_name="ARCHIVE6_STATE_RECON",
        variant_slug="archive6_state_recon",
        legacy_relative_path=(
            "trashbin_A/archive6_state_recon_legacy/"
            "archive6_state_recon/source_variant.py"
        ),
        baseline_metrics_relative_path=(
            "models/archive6/"
            "archive6_phi_transport_variants_20260325/"
            "archive6_splithead_phitransport_prior_rollout/metrics.json"
        ),
        use_state_recon=True,
        use_latent_consistency=False,
        use_split_latent=False,
        state_recon_u_weight=0.20,
        state_recon_phi_weight=0.30,
        next_state_recon_u_weight=0.10,
        next_state_recon_phi_weight=0.15,
        single_state_recon_weight=0.20,
        single_next_recon_weight=0.10,
        latent_consistency_weight=0.0,
        current_latent_consistency_weight=0.0,
        u_latent_channels=5,
        phi_latent_channels=5,
        notes="Base state-reconstruction promotion from the retained A Archive6 latent-state branch.",
    ),
    "archive6_state_recon_latent_consistency": Archive6VariantSpec(
        key="archive6_state_recon_latent_consistency",
        variant_name="ARCHIVE6_STATE_RECON_LATENT_CONSISTENCY",
        variant_slug="archive6_state_recon_latent_consistency",
        legacy_relative_path=(
            "trashbin_A/archive6_state_recon_legacy/"
            "archive6_state_recon_latent_consistency/source_variant.py"
        ),
        baseline_metrics_relative_path=(
            "models/archive6/"
            "archive6_phi_transport_variants_20260325/"
            "archive6_splithead_phitransport_prior_rollout/metrics.json"
        ),
        use_state_recon=True,
        use_latent_consistency=True,
        use_split_latent=False,
        state_recon_u_weight=0.20,
        state_recon_phi_weight=0.30,
        next_state_recon_u_weight=0.10,
        next_state_recon_phi_weight=0.15,
        single_state_recon_weight=0.20,
        single_next_recon_weight=0.10,
        latent_consistency_weight=0.05,
        current_latent_consistency_weight=0.02,
        u_latent_channels=5,
        phi_latent_channels=5,
        notes="Base state reconstruction with next/current latent re-encoding consistency retained from A.",
    ),
    "archive6_state_recon_splitlatent": Archive6VariantSpec(
        key="archive6_state_recon_splitlatent",
        variant_name="ARCHIVE6_STATE_RECON_SPLITLATENT",
        variant_slug="archive6_state_recon_splitlatent",
        legacy_relative_path=(
            "trashbin_A/archive6_state_recon_legacy/"
            "archive6_state_recon_splitlatent/source_variant.py"
        ),
        baseline_metrics_relative_path=(
            "models/archive6/"
            "archive6_phi_transport_variants_20260325/"
            "archive6_splithead_phitransport_prior_rollout/metrics.json"
        ),
        use_state_recon=True,
        use_latent_consistency=True,
        use_split_latent=True,
        state_recon_u_weight=0.18,
        state_recon_phi_weight=0.28,
        next_state_recon_u_weight=0.08,
        next_state_recon_phi_weight=0.12,
        single_state_recon_weight=0.18,
        single_next_recon_weight=0.08,
        latent_consistency_weight=0.05,
        current_latent_consistency_weight=0.02,
        u_latent_channels=4,
        phi_latent_channels=4,
        notes="State reconstruction with explicit u/phi/shared latent partition retained from A.",
    ),
}


ARCHIVE6_SUBCLUSTERS: dict[str, Archive6SubclusterStatus] = {
    "archive6_latent_state_variants_20260325": Archive6SubclusterStatus(
        key="archive6_latent_state_variants_20260325",
        formulation="state reconstruction, latent consistency, and split-latent variants",
        status="canonicalized",
        canonical_surface=(
            "python tasks/archive6.py --variant "
            "archive6_state_recon|archive6_state_recon_latent_consistency|archive6_state_recon_splitlatent"
        ),
        archived_relative_path="trashbin_A/archive6_state_recon_legacy/",
        notes="The state-recon cluster is the live repo-native Archive6 surface.",
    ),
    "archive6_phi_transport_variants_20260325": Archive6SubclusterStatus(
        key="archive6_phi_transport_variants_20260325",
        formulation="split-head phi transport prior/loss/rollout variants",
        status="archived legacy",
        canonical_surface="tasks/archive6.py (state-recon surface only; no direct replacement retained)",
        archived_relative_path="trashbin_A/archive6_phi_transport_variants_legacy_20260325/",
        notes="Closed as a merge problem by archiving the implementation bodies and leaving archival reference stubs only.",
    ),
    "archive6_singlephase_stability_variants_20260325": Archive6SubclusterStatus(
        key="archive6_singlephase_stability_variants_20260325",
        formulation="singlephase velocity-aux, rollout, and multiscale stability variants",
        status="archived legacy",
        canonical_surface="tasks/archive6.py (state-recon surface only; no direct replacement retained)",
        archived_relative_path="trashbin_A/archive6_singlephase_stability_variants_legacy_20260325/",
        notes="Closed as a merge problem by archiving the implementation bodies and leaving archival reference stubs only.",
    ),
    "archive6_state_recon_singlephase_rollout_G2_20260325": Archive6SubclusterStatus(
        key="archive6_state_recon_singlephase_rollout_G2_20260325",
        formulation="singlephase rollout G2 branch with extra diagnostics and export scripts",
        status="archived legacy",
        canonical_surface="tasks/archive6.py (state-recon surface only; no direct G2 replacement retained)",
        archived_relative_path="trashbin_A/archive6_state_recon_singlephase_rollout_G2_legacy_20260325/",
        notes="Closed as a merge problem by archiving the implementation bodies and export scripts.",
    ),
    "archive6_resolvent_variants_20260408": Archive6SubclusterStatus(
        key="archive6_resolvent_variants_20260408",
        formulation="resolvent force-direct, q-scaled, and tau-convbase variants",
        status="archived legacy",
        canonical_surface="tasks/archive6.py (state-recon surface only; no direct replacement retained)",
        archived_relative_path="trashbin_A/archive6_resolvent_variants_legacy_20260408/",
        notes="Closed as a merge problem by archiving the implementation bodies and leaving archival reference stubs only.",
    ),
}


def archive6_variant_choices() -> tuple[str, ...]:
    return tuple(ARCHIVE6_VARIANTS)


def get_archive6_variant_spec(key: str) -> Archive6VariantSpec:
    try:
        return ARCHIVE6_VARIANTS[key]
    except KeyError as exc:
        raise KeyError(f"unknown Archive6 variant {key!r}") from exc


def variant_spec_to_dict(spec: Archive6VariantSpec) -> dict[str, object]:
    payload = asdict(spec)
    payload["legacy_path"] = str(spec.legacy_path)
    payload["baseline_metrics_path"] = str(spec.baseline_metrics_path)
    return payload


def archive6_subcluster_statuses() -> tuple[Archive6SubclusterStatus, ...]:
    return tuple(ARCHIVE6_SUBCLUSTERS.values())


def subcluster_status_to_dict(status: Archive6SubclusterStatus) -> dict[str, object]:
    payload = asdict(status)
    payload["archived_path"] = str(status.archived_path) if status.archived_path is not None else None
    return payload
