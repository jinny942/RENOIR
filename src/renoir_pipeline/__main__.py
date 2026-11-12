"""Single command entry point for the full experimental-data pipeline."""
from __future__ import annotations

import argparse
import importlib
import sys


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("tr", "thermal", "interpolation"),
                        help="Choose a stage; append --help for its commands")
    if not arguments or arguments[0] in ("-h", "--help"):
        parser.print_help()
        return
    selected = parser.parse_args(arguments[:1]).stage
    module = importlib.import_module(f"{__package__}.{selected}")
    return module.main(arguments[1:])


if __name__ == "__main__":
    raise SystemExit(main())
