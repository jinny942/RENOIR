"""Shared filesystem and subprocess mechanics, independent of model physics.

Callers retain control over creation versus validation-only, resume permission,
device visibility, logging and subprocess error handling. No model, dataset or
scientific defaults belong in this module.
"""
from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
from collections.abc import Mapping, Sequence


def output_directory(path: str | Path, *, create: bool = True,
                     resume: bool = False, error_message: str | None = None) -> Path:
    """Resolve and validate an output; never clear or replace existing content.

    Validation-only is important for dry-run commands. Resume permits content
    in an existing directory, but never permits an existing regular file.
    """
    output = Path(path).expanduser().resolve()
    if output.exists() and (not output.is_dir() or (any(output.iterdir()) and not resume)):
        template = error_message or "Refusing to overwrite nonempty output: {path}; choose a new directory"
        raise FileExistsError(template.format(path=output))
    if create:
        output.mkdir(parents=True, exist_ok=True)
    return output


def thread_environment(threads: int = 2, *, overrides: Mapping[str, str] | None = None,
                       base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Copy an environment and constrain CPU threads without altering the parent.

    CUDA visibility and plotting backend remain untouched unless a caller
    explicitly supplies overrides (the thermal sample intentionally uses CPU).
    """
    if threads < 1:
        raise ValueError("threads must be positive")
    env = dict(os.environ if base is None else base)
    env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1")
    if overrides:
        env.update(overrides)
    return env


def run_command(command: Sequence, *, cwd: str | Path, dry_run: bool = False,
                threads: int = 2, env: Mapping[str, str] | None = None,
                stdout=None, stderr=None, check: bool = True, announce: bool = True):
    """Run an argument vector (never a shell), preserving caller log policy."""
    arguments = list(map(str, command))
    if announce:
        print(shlex.join(arguments), flush=True)
    if dry_run:
        return None
    environment = thread_environment(threads) if env is None else dict(env)
    return subprocess.run(arguments, cwd=cwd, env=environment, stdout=stdout,
                          stderr=stderr, check=check)
