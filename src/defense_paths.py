"""Portable locations shared by the research scripts.

Set DEFENSE_DATA_ROOT to use experimental inputs stored outside this checkout.
"""

from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DEFENSE_DATA_ROOT", str(ROOT / "data"))).expanduser()

def repo_path(suffix: str = "") -> Path:
    return ROOT / suffix


def data_path(collection: str, suffix: str = "") -> Path:
    locations = {
        "kdh": "TR_IR", "kaeri": "KAERI/originals", "ldc": "LDC",
        "jeon": "DATASET_JEON", "bubbleml": "BubbleML", "external": "external",
    }
    return DATA_ROOT / locations.get(collection, collection) / suffix


# A single checkout root exposes the analysis package. Legacy short names use
# a finite lazy registry instead of adding every analysis folder to sys.path.
ANALYSIS_ROOT = ROOT / "analysis"
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from analysis._compat import install as _install_analysis_compatibility

_install_analysis_compatibility()
