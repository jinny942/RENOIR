"""One lazy entrypoint for the categorized interpolation analysis tools."""
from __future__ import annotations

import argparse
import json
import runpy
import sys

from .registry import TOOLS, module_name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List tools without importing models or loading data')
    parser.add_argument('--json', action='store_true', help='Emit the catalogue as JSON')
    parser.add_argument('tool', nargs='?', choices=sorted(TOOLS))
    parser.add_argument('arguments', nargs=argparse.REMAINDER, help='Arguments for a tool with its own CLI')
    args = parser.parse_args(argv)
    if args.list or args.json or args.tool is None:
        if args.json:
            print(json.dumps({key: {'module': module_name(key), **vars(value)}
                              for key, value in TOOLS.items()}, indent=2))
        else:
            for key, value in TOOLS.items():
                print(f'{key:40s} {value.description}')
        return 0
    tool = TOOLS[args.tool]
    # Fixed-preset legacy main() functions do not parse argv: never invoke one
    # for --help, which previously could start an expensive analysis by accident.
    if not tool.accepts_arguments:
        if args.arguments and args.arguments not in (['--help'], ['-h']):
            parser.error(f'{args.tool} is a fixed-preset tool and accepts no arguments')
        if args.arguments:
            print(args.tool + '\n' + tool.description)
            print('Fixed historical preset; numerical defaults and output paths are retained.')
            if tool.historical_inventory:
                print('Requires omitted historical artifact/inventory; use diagnostics.source_preflight for the portable check.')
            return 0
    previous = sys.argv
    try:
        sys.argv = [module_name(args.tool), *args.arguments]
        runpy.run_module(module_name(args.tool), run_name='__main__')
    except (FileNotFoundError, ModuleNotFoundError, RuntimeError) as error:
        parser.error(str(error))
    finally:
        sys.argv = previous
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
