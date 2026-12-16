"""
Benchmarks of seis against the programs it rewrites, run by
``seis benchmark`` (see ``seis benchmark --help``).

`run` times each program's cases with seis and, where it is available,
the original, and writes the CSVs and ``machine.json`` the Benchmarks
pages of the documentation are drawn from. `PROGRAMS` names the programs.
"""

from seis.benchmark._programs import PROGRAMS
from seis.benchmark._run import run

__all__ = ["PROGRAMS", "run"]
