"""Lazy legacy imports and safe, source-inspected analysis tool discovery.

The registry contains names, not loaded modules. Importing a legacy name
returns the canonical module object, so module globals are never copied.
Listing tools or requesting help parses Python source without executing it.
"""
from __future__ import annotations

import ast
from functools import lru_cache
import importlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import MappingProxyType


ANALYSIS_ROOT = Path(__file__).resolve().parent
CHECKOUT_ROOT = ANALYSIS_ROOT.parent
_FINDER = None


@lru_cache(maxsize=1)
def legacy_aliases():
    """Return the collision-checked name map without importing any targets."""
    data = json.loads((ANALYSIS_ROOT / "_legacy_modules.json").read_text(encoding="utf-8"))
    aliases = dict(data["aliases"])
    qualified_aliases = data.get("qualified_aliases", {})
    if aliases.keys() & qualified_aliases.keys():
        raise ValueError("Duplicate qualified analysis compatibility alias")
    aliases.update(qualified_aliases)
    for old, target in aliases.items():
        if not all(part.isidentifier() for part in old.split(".")):
            raise ValueError(f"Invalid legacy module name: {old}")
        if not target.startswith("analysis.") or not all(part.isidentifier() for part in target.split(".")):
            raise ValueError(f"Invalid canonical analysis name: {target}")
        if old == target or target in aliases:
            raise ValueError(f"Self-referencing or chained analysis alias: {old}")
    return MappingProxyType(aliases)


def module_path(canonical: str) -> Path:
    if not canonical.startswith("analysis.") or not all(part.isidentifier() for part in canonical.split(".")):
        raise ValueError(f"Not a canonical analysis module: {canonical}")
    path = CHECKOUT_ROOT.joinpath(*canonical.split(".")).with_suffix(".py")
    if not path.is_file():
        raise FileNotFoundError(f"Analysis source is unavailable: {canonical}")
    return path


class _AliasLoader(importlib.abc.InspectLoader):
    def __init__(self, alias: str, canonical: str):
        self.alias = alias
        self.canonical = canonical

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        # Replace only the temporary alias object. Canonical __spec__, globals,
        # function bindings and module identity remain untouched.
        sys.modules[self.alias] = importlib.import_module(self.canonical)

    def get_source(self, fullname):
        if fullname != self.alias:
            raise ImportError(fullname)
        # runpy/-m obtains code without invoking exec_module. A central shim
        # forwards execution and intercepts help before historical side effects.
        return ("from analysis._compat import run_legacy as _run_legacy\n"
                f"_run_legacy({self.canonical!r})\n")

    def get_code(self, fullname):
        return compile(self.get_source(fullname), f"<analysis alias {fullname}>", "exec")

    def is_package(self, fullname):
        return False


class _LegacyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        canonical = legacy_aliases().get(fullname)
        if canonical is None:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(fullname, canonical),
                                              origin=str(module_path(canonical)), is_package=False)


def install():
    """Install once; no target imports and no recursive sys.path modification."""
    global _FINDER
    if _FINDER is None:
        legacy_aliases()  # Validate the finite registry eagerly, targets lazily.
        _FINDER = _LegacyFinder()
    if _FINDER not in sys.meta_path:
        # Existing real modules and other explicit import finders keep precedence.
        sys.meta_path.append(_FINDER)
    return _FINDER


def inspect_tool(canonical: str) -> dict:
    """Collect descriptions and literal argument declarations without imports."""
    path = module_path(canonical)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    doc = ast.get_docstring(tree) or ""
    arguments = []
    seen = set()
    has_parser = False
    has_entrypoint = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "main":
            has_entrypoint = True
        if isinstance(node, ast.Compare) and any(isinstance(x, ast.Constant) and x.value == "__main__"
                                                for x in [node.left, *node.comparators]):
            has_entrypoint = True
        if not isinstance(node, ast.Call):
            continue
        function = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if function == "ArgumentParser":
            has_parser = True
        if function != "add_argument":
            continue
        names = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
        if not names or tuple(names) in seen:
            continue
        seen.add(tuple(names))
        keywords = {}
        for kw in node.keywords:
            try:
                keywords[kw.arg] = ast.literal_eval(kw.value)
            except (ValueError, TypeError):
                pass  # Dynamic defaults/types are deliberately not evaluated.
        arguments.append({"names": names, **keywords})
    return {"module": canonical, "tool": canonical.removeprefix("analysis."),
            "path": str(path.relative_to(CHECKOUT_ROOT)), "description": doc,
            "has_parser": has_parser, "has_entrypoint": has_entrypoint,
            "arguments": arguments}


def discover_tools() -> list[dict]:
    """Discover runnable tools, excluding packages and shared helper folders."""
    tools = []
    for path in sorted(ANALYSIS_ROOT.rglob("*.py")):
        relative = path.relative_to(ANALYSIS_ROOT)
        if path.name.startswith("_") or path.name.startswith("test_"):
            continue
        if any(part.startswith("_") or part in {"helpers", "common"} for part in relative.parts[:-1]):
            continue
        canonical = "analysis." + ".".join(relative.with_suffix("").parts)
        info = inspect_tool(canonical)
        if info["has_entrypoint"] or info["has_parser"]:
            tools.append(info)
    return tools


def resolve_tool(name: str) -> str:
    clean = name.removesuffix(".py").replace("/", ".").strip(".")
    aliases = legacy_aliases()
    if clean in aliases:
        return aliases[clean]
    canonical = clean if clean.startswith("analysis.") else "analysis." + clean
    tools = [info["module"] for info in discover_tools()]
    if canonical in tools:
        return canonical
    matches = [tool for tool in tools if tool.endswith("." + clean)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous tool {name!r}; use a qualified name: {', '.join(matches)}")
    raise ValueError(f"Unknown analysis tool {name!r}; run 'python -m analysis list'")


def format_help(canonical: str) -> str:
    info = inspect_tool(canonical)
    lines = [f"usage: python -m analysis run {info['tool']} [tool arguments]", "",
             info["description"] or f"Analysis tool: {info['tool']}", "",
             f"Canonical module: {canonical}", f"Source: {info['path']}", "",
             "Safe static help: the tool has NOT been imported or executed."]
    if info["has_parser"]:
        lines += ["Argument declarations found in source (dynamic defaults are not evaluated):"]
        for argument in info["arguments"]:
            suffix = str(argument.get("help", ""))
            if argument.get("required"):
                suffix += " [required]"
            if "default" in argument:
                suffix += f" [default: {argument['default']!r}]"
            if "choices" in argument:
                suffix += f" [choices: {argument['choices']!r}]"
            lines.append("  " + ", ".join(argument["names"]) + ("  " + suffix if suffix else ""))
        if not info["arguments"]:
            lines.append("  Arguments are constructed dynamically; inspect the source before running.")
    else:
        lines += ["No argparse parser was found. This historical tool may use fixed paths and write outputs.",
                  "Inspect its source/configuration before explicit execution; --help never runs it."]
    return "\n".join(lines) + "\n"


def execute_tool(canonical: str, arguments: list[str]) -> None:
    if "--help" in arguments or "-h" in arguments:
        print(format_help(canonical), end="")
        return
    module_path(canonical)
    previous = sys.argv
    try:
        sys.argv = [canonical, *arguments]
        runpy.run_module(canonical, run_name="__main__", alter_sys=True)
    finally:
        sys.argv = previous


def run_legacy(canonical: str) -> None:
    """Entry used only by the centralized legacy -m loader."""
    execute_tool(canonical, list(sys.argv[1:]))
