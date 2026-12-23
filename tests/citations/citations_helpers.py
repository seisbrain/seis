"""A small project of Python files and notebooks for the citation scanner:
every import form, variables of the same name, marimo and Jupyter notebooks,
syntax errors, and directories the scan skips. Written into a temporary
directory by `make`, so that no tool lints or collects them."""

from __future__ import annotations

import json
from pathlib import Path

FILES = {
    "imports.py": """\
# Every form of import of seis (see test_scan.py for the expected uses).
import numpy as np
import obspy
import seis
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc
from seis import pick
from seis.locate.nonlinloc import locate
from seis.source.hash import *
from seis.waveform import cluster as group

from . import helpers

cat = hypo.locate(None, None, None)
seis.source.hash.focal_mechanisms(cat)
grids = seis.locate.nonlinloc.travel_time_grids
picks = pick.filterpicker(None)
located = locate(cat)
table = focal_mechanisms(None)
st = group("x.mseed")
st2 = seis.spool("x.mseed").pass_filter(time=(1.0, 10.0))
empty = seis.Spool()
raw = obspy.read()
alias = hypo
fp = pick.filterpicker
np.zeros(3)
helpers.run()
""",
    "same_name.py": """\
# A variable with the name of an imported module, and another name for it.
import seis.source.hash as hash

other = hash
other.focal_mechanisms(1)


def parameter(hash):
    return hash.focal_mechanisms(1)
""",
    "conditional.py": """\
# One name for two modules is both.
try:
    import seis.locate.growclust as grow
except ImportError:
    grow = None

if grow is None:
    hdd = None
else:
    from seis.locate import hypodd as grow

grow.relocate(None)
""",
    "broken.py": """\
import seis.locate.hypodd as hdd

def broken(:
    pass
""",
    "marimo_app.py": """\
import marimo

app = marimo.App()


@app.cell
def _():
    import seis.locate.hypodd as hdd

    return (hdd,)


@app.cell
def _(hdd):
    hdd.relocate(1)
    return


@app.cell(hide_code=True)
def _():
    hdd = 5
    hdd.relocate(2)
    return


@app.cell
def _(hdd):
    again = hdd
    return (again,)


@app.cell
def _(again):
    again.relocate(3)
    return


if __name__ == "__main__":
    app.run()
""",
    "sub/nested.py": """\
from seis import source

source.kagan_angle(0.0, 45.0, 90.0, 0.0, 45.0, -90.0)
""",
    ".hidden/skipped.py": "import seis.locate.hypoinverse as hypo\n",
    "myenv/pyvenv.cfg": "home = /usr/bin\n",
    "myenv/code/skipped.py": "import seis.locate.hypoinverse as hypo\n",
    "notes.txt": "not python\n",
}

NOTEBOOK = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["# Notes\n", "import seis.locate.hypoinverse as hypo\n"],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "%matplotlib inline\n",
            "!pip list\n",
            "import seis.associate.octo as octo\n",
        ],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": "def broken(:\n    pass\n",
    },
    {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": ["events = octo.associate(None, None, None)\n"],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": ["%%bash\n", "import seis.locate.hypodd as hdd\n"],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": ["\n", "%%time\n", "octo.travel_time_table\n"],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "%time octo.station_tables\n",
            "%timeit -n 10 -r2 -q octo.resolve_model\n",
            "def later():\n",
            "    return grow.relocate\n",
        ],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": "import seis.locate.growclust as grow\n",
    },
    {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "octo.associate?\n",
            "?octo.associate\n",
            "import seis.source as src\n",
        ],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "ml = (\n",
            "    '%s'\n",
            "    % src.local_magnitudes(1)\n",
            ")\n",
            "if (\n",
            "    1\n",
            "    != src.kagan_angle(1)\n",
            "):\n",
            "    pass\n",
        ],
    },
]


def make(root: Path) -> Path:
    """Write the project under ``root``; returns ``root``."""
    for name, text in FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    notebook = {"cells": NOTEBOOK, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    (root / "notebook.ipynb").write_text(json.dumps(notebook, indent=1))
    return root
