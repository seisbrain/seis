"""``seis test``: the self-test of an installation (`seis.test.test`)."""

from __future__ import annotations


def add(commands) -> None:
    sub = commands.add_parser(
        "test",
        help="check the installation: a small case through every program",
        description="Run a small case through every program in a few seconds "
        "and print a table of the results (seis.test.test()). Exits with "
        "status 1 if a check failed.",
    )
    sub.set_defaults(run=run, parser=sub)


def run(args) -> int:
    from seis.test._selftest import main

    return main()
