"""Discover and run organized analysis tools without importing them for help."""
from __future__ import annotations

import argparse
import sys

from ._compat import discover_tools, execute_tool, format_help, resolve_tool


def main(argv=None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, usage="python -m analysis {list,help,run} ...",
        epilog="Examples: python -m analysis list thermal; python -m analysis help phase.diagnostics.convolution_shapes; "
               "python -m analysis run phase.diagnostics.convolution_shapes --help")
    parser.add_argument("command", nargs="?", help="list [category], help TOOL, or run TOOL [arguments]")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    parser.add_argument("--list", action="store_true", help="Alias for list [category]; never imports research tools")
    if not arguments or arguments in (["-h"], ["--help"]):
        parser.print_help()
        return
    command, rest = arguments[0], arguments[1:]
    if command in {"list", "--list", "run", "help"} and rest in (["--help"], ["-h"]):
        parser.print_help()
        return
    try:
        if command in {"list", "--list"}:
            if len(rest) > 1:
                parser.error("list accepts at most one category prefix")
            prefix = rest[0].replace("/", ".").removeprefix("analysis.") if rest else ""
            tools = [item for item in discover_tools() if not prefix or item["tool"] == prefix
                     or item["tool"].startswith(prefix + ".")]
            if prefix and not tools:
                parser.error(f"Unknown or empty category {prefix!r}")
            print("Analysis tools (source-inspected only; no tools imported):")
            for item in tools:
                label = "arguments" if item["has_parser"] else "fixed workflow; inspect help first"
                print(f"  {item['tool']}  [{label}]")
            print(f"\n{len(tools)} tools. Use: python -m analysis help CATEGORY.TOOL")
            return
        if command == "help":
            if len(rest) != 1:
                parser.error("help requires exactly one tool name")
            print(format_help(resolve_tool(rest[0])), end="")
            return
        if command == "run":
            if not rest:
                parser.error("run requires a tool name")
            tool, forwarded = rest[0], rest[1:]
        else:
            tool, forwarded = command, rest
        if forwarded[:1] == ["--"]:
            forwarded = forwarded[1:]
        execute_tool(resolve_tool(tool), forwarded)
    except (ValueError, FileNotFoundError, SyntaxError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
