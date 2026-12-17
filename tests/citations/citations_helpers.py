"""A small project of Python files and notebooks for the citation scanner:
every import form, aliases, shadowing, branches, marimo and Jupyter
notebooks, syntax errors, and directories the scan skips. Written into a
temporary directory by `make`, so that no tool lints or collects them."""

from __future__ import annotations

import json
from pathlib import Path

FILES = {
    "tour.py": """\
# Every kind of statement the scanner follows (see test_scan.py).
import json as hypo_json
from os import *
from obspy import *
import seis.locate.hypoinverse as hypo
from seis.core.traveltime import *
from seis.nope import *

annotated: int = 1
counter = 0
counter += 1
del counter
holder = [hypo]
holder[0] = hypo.locate
first, second = hypo, hypo
while holder:
    looped = hypo.locate_arrays
    break
else:
    pass
for item in range(2):
    hypo.origin_table
else:
    pass
with open(__file__) as handle:
    hypo.layered_model
try:
    pass
except* ValueError as err:
    hypo.io
match hypo:
    case {"key": value, **rest}:
        hypo.DEFAULTS
    case [head, *others]:
        pass
    case str() as text if text:
        pass
if (walrus := hypo) is not None:
    walrus.STATUS
squares = {k: hypo.REMARKS for k in range(2) if k}
default = lambda x=hypo.CrustModel: x
print(hypo.HYPOINVERSE_DEFAULTS, sep=first_arrival)


class Locator(hypo.CrustModel, metaclass=type):
    method = hypo.locate

    def run(self):
        return hypo.locate_arrays

    async def arun(self, things):
        async with things as hypo:
            pass
        async for hypo in things:
            pass
        return hypo


def outer(flag=hypo.REMARKS):
    hypo = None
    check = lambda: hypo  # noqa: E731
    try:
        check()
    except ValueError as problem:
        print(problem)

    def inner():
        nonlocal hypo
        return hypo

    def declared():
        global hypo
        return hypo.origin_table

    def undeclared():
        global missing
        return missing

    return inner, declared, undeclared


def comprehension_only(model: hypo.CrustModel, *rest: int) -> hypo.REMARKS:
    names = [hypo for hypo in range(2)]
    return hypo.locate, names


*rest, last = hypo, hypo


@hypo.CrustModel
class Decorated:
    rest.locate
""",
    "flow.py": """\
# Aliases through annotations, unpacking, patterns, type parameters,
# class bodies, and paths that end early (see test_citations_scan.py).
import seis
from seis import pick as p

trace: seis.Trace
q: object = seis.pick
q.baer(1)
a, (b, c) = seis.pick, (seis.waveform, 3)
a.ar_aic(1)
b.read(1)


def early(flag, r=None):
    if flag:
        r = seis.pick
        return r.baer(3)
    return r.baer(4)


match early:
    case seis.Stream(stats={"a": seis.Trace}):
        p = None
    case 3.0 | seis.waveform.Trace:
        p = None
    case _:
        p = None

p.baer(5)
for item in range(3):
    s = seis.pick
    break
else:
    s = None
s.baer(6)
if early:

    def process(stream):
        return pick.baer(stream)


from seis import pick as p
from seis import pick


class Analysis:
    p = None
    results = [p.baer(x) for x in range(2)]
    fn = lambda: p.ar_aic(0)  # noqa: E731


def generic[seis](x: seis) -> seis:
    return seis.Stream


type Alias[seis] = seis.Stream
type Other = seis.Stream


def raises():
    try:
        z = seis.pick
        raise ValueError
    except ValueError:
        return z.baer(7)
    finally:
        seis.read


def loops():
    for i in range(2):
        w = seis.pick
        continue
    return w.baer(8)


def walrus():
    [y := p for _ in range(1)]
    return y.baer(9)


source = None


def setup():
    global source
    from seis import source


def run_it():
    return source.kagan_angle(1)
""",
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
from seis.waveform import read as wread

from . import helpers

cat = hypo.locate(None, None, None)
seis.source.hash.focal_mechanisms(cat)
grids = seis.locate.nonlinloc.travel_time_grids
picks = pick.filterpicker(None)
located = locate(cat)
table = takeoff_table(None)
st = wread("x.mseed")
st2 = seis.read("x.mseed").filter("bandpass", freqmin=1.0, freqmax=10.0)
empty = seis.Stream()
raw = obspy.read()
alias = hypo
alias.locate(None)
fp = pick.filterpicker
fp(st)
np.zeros(3)
helpers.run()
""",
    "shadow.py": """\
# Names that hide a seis alias.
import seis.source.hash as hash


def parameter(hash):
    return hash.focal_mechanisms(1)


def local():
    hash = {}
    return hash.focal_mechanisms(2)


def uses_global():
    return hash.focal_mechanisms(3)


lam = lambda hash: hash.focal_mechanisms(4)  # noqa: E731
comp = [hash.focal_mechanisms(5) for hash in range(3)]
hash.takeoff_table(6)
""",
    "reassigned.py": """\
# A module-level variable replaces the alias from where it is assigned.
import seis.source.hash as hash

hash.focal_mechanisms(1)
hash = 3
hash.focal_mechanisms(2)
""",
    "conditional.py": """\
# Imports in branches: each branch keeps the aliases it may bind.
try:
    import seis.locate.growclust as grow
except ImportError:
    grow = None

if grow is None:
    hdd = None
else:
    from seis.locate import hypodd as hdd

grow.relocate(None)
hdd.relocate(None)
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
            "files = !ls\n",
            "t = %timeit -o octo.associate\n",
            "octo.associate?\n",
            "%prun -s cumulative octo.station_tables(1)\n",
            "import seis.source as src\n",
        ],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "ml = (  # a ( in a comment\n",
            "    '%s (' 'it\\'s'\n",
            "    % src.local_magnitudes(1)\n",
            ")\n",
            "if (\n",
            "    1\n",
            "    != src.kagan_angle(1)\n",
            "):\n",
            '    doc = """(\n',
            "%not a magic\n",
            '"""\n',
            "total = 1 + \\\n",
            "    2\n",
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
