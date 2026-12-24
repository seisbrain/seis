"""``seis benchmark``: time seis against the programs it rewrites
(`seis.benchmark.run`)."""

from __future__ import annotations

import argparse
from pathlib import Path


def _ints(text: str) -> list[int]:
    try:
        return [int(v) for v in text.replace(",", " ").split()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a list of integers: {text!r}") from None


def add(commands) -> None:
    from seis.benchmark._programs import PROGRAMS

    sub = commands.add_parser(
        "benchmark",
        help="time seis against the programs it rewrites",
        description="Time seis against the programs it rewrites, on the same "
        "inputs, and print a summary. Writes one CSV per program and "
        "machine.json. An original that is not available (reference "
        "programs in SEIS_BIN_DIR; pyocto, filterpicker and sourcespec "
        "installed; SeisDvv.jl through SEIS_SEISDVV_PROJECT, pySATSI and etas "
        "through SEIS_PYSATSI_PYTHON and SEIS_ETAS_PYTHON) is reported "
        "as such, and seis is timed alone.",
    )
    sub.add_argument(
        "--program",
        nargs="+",
        action="extend",
        choices=PROGRAMS,
        metavar="NAME",
        help=f"programs to run (default: all): {', '.join(PROGRAMS)}",
    )
    sizes = sub.add_mutually_exclusive_group()
    sizes.add_argument(
        "--quick", action="store_true", help="the small sizes, 2 repetitions"
    )
    sizes.add_argument(
        "--sizes",
        type=_ints,
        metavar="N,N",
        help="these input sizes for every case (in each case's unit)",
    )
    sub.add_argument(
        "--threads",
        type=_ints,
        metavar="N,N",
        help="seis thread counts (default: 1 and all CPUs, and 1, 2, 4, 8, 16 "
        "at the realistic size)",
    )
    sub.add_argument(
        "--seis-only",
        action="store_true",
        help="skip the originals, even where they are available",
    )
    sub.add_argument(
        "--reps",
        type=int,
        metavar="N",
        help="timed repetitions of each measurement (default: 5, 2 with --quick)",
    )
    sub.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help="where to write the CSVs and machine.json (default: a new folder "
        "seis-benchmark-<date> in the current directory)",
    )
    sub.add_argument(
        "--under-load",
        action="store_true",
        help="record that the machine was busy (the docs say so)",
    )
    sub.set_defaults(run=run, parser=sub)


def run(args) -> int:
    from seis.benchmark import run as benchmark

    try:
        benchmark(
            args.program,
            quick=args.quick,
            sizes=args.sizes,
            threads=args.threads,
            seis_only=args.seis_only,
            reps=args.reps,
            out=args.out,
            under_load=args.under_load,
        )
    except ValueError as exc:
        args.parser.error(str(exc))
    return 0
