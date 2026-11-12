"""Lazy, dependency-free catalogue of interpolation analysis responsibilities."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Tool:
    description: str
    accepts_arguments: bool = False
    historical_inventory: bool = False


TOOLS = {
    'rollouts.snapshot_strips': Tool('Assemble previously exported snapshots into comparison strips.'),
    'reporting.every_pair_report': Tool('Reformat all-pair results into per-target reports without new inference.'),
    'diagnostics.source_preflight': Tool('Check included source, synthetic numerical invariants and optional prepared data.', True),
}


def module_name(name):
    if name not in TOOLS:
        raise KeyError(name)
    return 'analysis.interpolation.' + name
