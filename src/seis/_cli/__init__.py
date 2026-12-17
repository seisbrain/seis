"""
The ``seis`` command line: one console script with a subcommand per tool.

Every subcommand is a module of this package, listed in `COMMANDS`, with
``add(subparsers)``, which adds its parser and sets the defaults ``run``
(a function of the parsed arguments returning the exit status) and
``parser`` (its parser, for errors). The modules import what
their work needs only inside ``run``, so ``seis --help`` stays fast.
"""

from __future__ import annotations

import argparse
import importlib

#: The subcommands, in the order of ``seis --help``: ``seis.<module>``.
COMMANDS = ("_cli._test", "_cli._benchmark", "_cli._citations")


def parser() -> argparse.ArgumentParser:
    """The parser of ``seis`` and its subcommands."""
    from seis import __version__

    ap = argparse.ArgumentParser(
        prog="seis",
        description="seis: a complete earthquake seismology environment.",
    )
    ap.add_argument("--version", action="version", version=f"seis {__version__}")
    commands = ap.add_subparsers(title="commands", metavar="COMMAND", required=True)
    for name in COMMANDS:
        importlib.import_module(f"seis.{name}").add(commands)
    return ap


def main(argv: list[str] | None = None) -> int:
    """Run ``seis`` with ``argv`` (default ``sys.argv[1:]``); returns the
    exit status."""
    args = parser().parse_args(argv)
    return args.run(args)
