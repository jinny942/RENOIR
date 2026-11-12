"""Read-only source/numerical checks without private checkpoints or inventories."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from defense_paths import repo_path
from ..registry import TOOLS, module_name


def check_sources():
    root = repo_path('analysis/interpolation')
    paths = sorted(root.rglob('*.py'))
    for path in paths:
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    for name in TOOLS:
        path = repo_path(module_name(name).replace('.', '/') + '.py')
        if not path.is_file():
            raise FileNotFoundError(f'Catalogue source missing: {path}')
    return {'name': 'canonical source catalogue and Python syntax', 'status': 'passed',
            'modules': len(TOOLS), 'python_files': len(paths)}


def check_numerics():
    import numpy as np
    from ..common.numerics import integrate_psd, robust_abs_limit
    frequency = np.array([0., 1., 2.])
    density = np.zeros(3)
    assert integrate_psd(frequency, density) == 0.
    assert robust_abs_limit([np.array([np.nan, 0.])]) == 1.
    return {'name': 'spectral numerical helpers', 'status': 'passed'}


def check_prepared_data(data_dir):
    import numpy as np
    from PIL import Image
    from renoir_pipeline.tr import prepared_paths

    _, heater, frames = prepared_paths(Path(data_dir))
    for path in [heater, *frames]:
        with Image.open(path) as image:
            values = np.asarray(image.convert('L'))
        if values.shape != (258, 35) or not np.isin(values, [0, 255]).all():
            raise ValueError(f'Expected native 258×35 binary prepared image: {path}')
    return {'name': 'supplied prepared TR geometry/polarity encoding', 'status': 'passed',
            'frames': len(frames), 'note': 'Checks binary encoding, not experimental physical co-registration.'}


def run_checks(data_dir=None):
    checks = [check_sources(), check_numerics()]
    if data_dir is not None:
        checks.append(check_prepared_data(data_dir))
    else:
        checks.append({'name': 'prepared experimental data', 'status': 'skipped',
                       'reason': 'No --data-dir supplied; no dataset availability claim is made.'})
    checks.append({'name': 'historical product inventory', 'status': 'skipped',
                   'reason': 'Omitted private artifacts are outside this portable source check.'})
    return {'passed': True, 'checks': checks,
            'scope': 'Source and synthetic numerical checks only; not training or scientific-result reproduction.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, help='Optional prepared directory with binary_vapor_white/ and zero heater mask')
    args = parser.parse_args(argv)
    try:
        result = run_checks(args.data_dir)
    except (AssertionError, ValueError, FileNotFoundError, SyntaxError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
