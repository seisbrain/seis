"""
The conventions of ``docs/about/conventions.qmd`` that can be checked
mechanically, over the public API the API reference documents (the walk of
``tests/core/test_docstrings.py``, `shared.documented_objects`, and the
methods of the extension's documented classes):

- no parameter, ``DEFAULTS`` entry, public name (converters aside), shared
  table column or column of the locators' and HASH's array results names
  its unit (``_km``, ``_deg``, ``_ms``);
- a documented parameter named for a physical quantity (distance, depth,
  elevation, thickness, velocity, density, time, period, frequency, moment,
  angle, gap)
  states a unit, or refers to the function that does (which unit is right
  is for the review);
- a ``compat`` module says that it follows the original's conventions.

The only exemptions are the page's: ``compat`` modules and
`seis.test.reference` (not in the API reference). The rest of the page
(signs, frames, datums) is for the review, not for this file.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re
import warnings
from collections.abc import Mapping

import griffe
import pandas as pd
import pytest
from shared import documented_objects, is_compiled, reference_names, resolve, spy_arrays

import seis
from seis.core import _schema
from seis.core._relative import DT_ALL_COLUMNS
from seis.core.stations import CHANNEL_COLUMNS

#: Name parts that are units. ``s`` is not one: as a name part it is the S
#: phase (``s_weight``, ``n_dt_s``), as ``p`` is P (conventions.qmd, Units).
UNIT_PARTS = frozenset(
    [
        "km",
        "m",
        "cm",
        "mm",
        "um",
        "nm",
        "deg",
        "degs",
        "degree",
        "degrees",
        "rad",
        "radians",
        "sec",
        "secs",
        "seconds",
        "ms",
        "us",
        "ns",
        "hz",
        "khz",
        "mps",
        "kms",
        "kg",
        "pa",
        "kpa",
        "mpa",
        "dyn",
        "dyne",
        "meters",
        "metres",
        "kilometers",
        "kilometres",
    ]
)

#: The last part of a name (``min`` and ``max`` aside) that makes it a
#: physical quantity whose docstring states its unit.
QUANTITIES = frozenset(
    [
        "distance",
        "depth",
        "vp",
        "vs",
        "density",
        "period",
        "elevation",
        "velocity",
        "time",
        "duration",
        "lag",
        "delay",
        "frequency",
        "freq",
        "freqmin",
        "freqmax",
        "moment",
        "m0",
        "strike",
        "dip",
        "rake",
        "azimuth",
        "takeoff",
        "angle",
        "gap",
        "thickness",
        "latitude",
        "longitude",
    ]
)

#: A unit, or a time type, in a parameter's description.
UNIT = re.compile(
    r"(?<![\w/'’])(?:m|s|m/s|s/m|m/s²|Hz|N·m|N|J|Pa|kg/m³|degrees?|seconds)(?![\w/])"
    r"|UTCDateTime|datetime64"
)

#: A description that defers to another function's (``As for `f()`.``,
#: ``(see `f()`)``).
DEFERS = re.compile(r"\b(?:[Aa]s (?:for|in)|see) `[\w.]+\(\)`")


def is_compat(name: str) -> bool:
    return "compat" in name.split(".")


OBJECTS = [(n, o) for n, o in documented_objects() if not is_compat(n)]
#: The documented classes of the extension module, whose constructor
#: signatures are inspectable but whose docstrings the walk leaves out.
COMPILED = [
    (n, o)
    for n in reference_names()
    if is_compiled(o := resolve(n)) and not is_compat(n)
]
#: Their public methods, static constructors included (``CrustModel.layered``).
COMPILED += [
    (f"{n}.{a}", m)
    for n, o in list(COMPILED)
    for a in dir(o)
    if not a.startswith("_") and callable(m := getattr(o, a))
]

#: The converters, whose job is a unit or a time representation and whose
#: names say so (conventions.qmd, Units).
CONVERTERS = frozenset(
    [
        "metres_to_degrees",
        "degrees_to_metres",
        "epoch_ns",
        "epoch_seconds",
        "from_seconds",
        "seconds_since",
        "relative_seconds",
    ]
)


def unit_parts(name: str) -> set[str]:
    """The parts of a snake-case name that are units."""
    return UNIT_PARTS & set(name.lower().split("_"))


def parameter_names(obj) -> list[str]:
    func = obj.fget if isinstance(obj, property) else getattr(obj, "__func__", obj)
    if not callable(func):
        return []
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):  # a builtin without a signature
        return []
    return [p for p in params if p not in ("self", "cls") and not p.startswith("_")]


def defaults_keys(obj) -> list[str]:
    """The keys of a ``DEFAULTS`` mapping, nested ones too."""
    if not isinstance(obj, Mapping):
        return []
    keys = []
    for key, value in obj.items():
        keys.append(str(key))
        keys += defaults_keys(value)
    return keys


def test_unit_parts_rule():
    assert unit_parts("max_station_distance_km") == {"km"}
    assert unit_parts("warning_limit_deg") == {"deg"}
    assert unit_parts("epoch_ns") == {"ns"}
    assert unit_parts("timeout_seconds") == {"seconds"}
    assert not unit_parts("radiation_s") and not unit_parts("s_weight")
    assert not unit_parts("max_station_distance")


@pytest.mark.parametrize(
    ("name", "obj"), OBJECTS + COMPILED, ids=[n for n, _ in OBJECTS + COMPILED]
)
def test_names_carry_no_units(name, obj):
    """Parameters and ``DEFAULTS`` entries are named without their unit."""
    names = parameter_names(obj)
    if name.rsplit(".", 1)[-1].endswith("DEFAULTS"):
        names += defaults_keys(obj)
    bad = [n for n in names if unit_parts(n)]
    assert not bad, f"seis.{name}: names with a unit (conventions.qmd, Units): {bad}"


def public_names() -> list[tuple[str, str]]:
    """``(owner, name)`` for every public name of seis: a module's
    ``__all__`` (or the public names it defines), and the public attributes
    of the classes seis defines."""
    out = []
    for info in pkgutil.walk_packages(seis.__path__, "seis."):
        module_name = info.name
        if any(p.startswith("_") for p in module_name.split(".")) or is_compat(
            module_name
        ):
            continue
        if module_name.startswith("seis.test.reference"):
            continue
        module = importlib.import_module(module_name)
        names = getattr(module, "__all__", None) or [
            n
            for n, o in vars(module).items()
            if not n.startswith("_")
            and getattr(o, "__module__", module_name) == module_name
        ]
        for name in names:
            out.append((module_name, name))
            obj = getattr(module, name, None)
            if inspect.isclass(obj) and obj.__module__.startswith("seis"):
                out += [(f"{module_name}.{name}", a) for a in vars(obj) if a[0] != "_"]
    return out


def test_public_names_carry_no_units():
    """Functions, classes, constants and attributes, converters aside."""
    names = public_names()
    assert {name for _, name in names} >= CONVERTERS, "a converter is gone"
    bad = sorted(
        f"{owner}.{name}"
        for owner, name in names
        if unit_parts(name) and name not in CONVERTERS
    )
    assert not bad, f"public names with a unit (conventions.qmd, Units): {bad}"


def table_columns() -> dict[str, list[str]]:
    """The columns of the shared tables: event tables, station tables and
    differential times, and every public ``*COLUMNS`` constant."""
    out = {f"EventTables.{t}": list(s) for t, s in _schema.SCHEMAS.items()}
    out["channel_table"] = list(CHANNEL_COLUMNS)
    out["differential times"] = list(DT_ALL_COLUMNS)
    for name, obj in documented_objects():
        if name.endswith("COLUMNS") and not is_compat(name):
            out[name] = list(obj)
    return out


def array_runs():
    """``(name, spied, function, relocates)``: a catalog function on the
    example data, the ``_arrays`` call whose result it reads, and whether it
    takes the example's differential times."""
    import seis.locate.growclust as grow
    import seis.locate.hypodd as hdd
    import seis.locate.hypoinverse as hypo
    import seis.locate.nonlinloc as nll
    import seis.source.hash as hash

    return [
        (
            "hypoinverse",
            "seis.locate.hypoinverse.core.locate_arrays",
            hypo.locate,
            False,
        ),
        ("nonlinloc", "seis.locate.nonlinloc.core._locate", nll.locate, False),
        (
            "growclust",
            "seis.locate.growclust.core.relocate_arrays",
            grow.relocate,
            True,
        ),
        ("hypodd", "seis.locate.hypodd.core.relocate_arrays", hdd.relocate, True),
        (
            "hash",
            "seis.source.hash.core.focal_mechanisms_arrays",
            hash.focal_mechanisms,
            False,
        ),
    ]


def result_columns(value, prefix: str = "") -> list[str]:
    """The keys of a dict of arrays and the columns of its DataFrames,
    nested ones too, as ``prefix.key``."""
    if isinstance(value, pd.DataFrame):
        return [f"{prefix}{c}" for c in value.columns]
    if isinstance(value, Mapping):
        out = []
        for key, item in value.items():
            out.append(f"{prefix}{key}")
            out += result_columns(item, f"{prefix}{key}.")
        return out
    return []


@pytest.fixture(scope="module")
def example():
    from seis import examples

    return examples.load()


@pytest.mark.parametrize("run", array_runs(), ids=lambda r: r[0])
def test_returned_columns_carry_no_units(run, example):
    """The dicts of arrays the programs return, run on the example data."""
    name, spied, function, relocates = run
    kw = {"differential_times": example.differential_times} if relocates else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, arrays = spy_arrays(
            spied, function, example.catalog, example.inventory, example.model, **kw
        )
    columns = result_columns(arrays)
    assert columns, f"{name}: {spied} was not called"
    bad = [c for c in columns if unit_parts(c.rsplit(".", 1)[-1])]
    assert not bad, f"{name}: returned columns with a unit: {bad}"


def test_table_columns_carry_no_units():
    bad = {
        table: [c for c in columns if unit_parts(c)]
        for table, columns in table_columns().items()
    }
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, f"table columns with a unit (conventions.qmd, Units): {bad}"


def quantity(name: str) -> bool:
    """Whether a parameter is named for a physical quantity."""
    parts = [p for p in name.lstrip("*").lower().split("_") if p not in ("min", "max")]
    if {"vp", "vs"} <= set(parts):  # a Vp/Vs ratio
        return False
    return bool(parts) and parts[-1] in QUANTITIES


def test_quantity_rule():
    assert quantity("max_station_distance") and quantity("freq_min")
    assert quantity("trial_origin_time") and quantity("depth")
    assert not quantity("velocity_model") and not quantity("vp_vs")
    assert UNIT.search("Largest distance (m).") and UNIT.search("Pick times (s).")
    assert UNIT.search("Times, `UTCDateTime` or `datetime64`.")
    assert not UNIT.search("The event's trial depth.")
    assert DEFERS.search("As for `stretching()`.")
    assert DEFERS.search("Where zero lag is (see `stretching()`).")


@pytest.fixture(scope="module")
def griffe_package():
    return griffe.load(
        "seis",
        docstring_parser=griffe.Parser.numpy,
        allow_inspection=False,
        resolve_aliases=False,
    )


def test_quantities_state_their_units(griffe_package):
    """Every documented parameter named for a physical quantity, other than
    a flag (``fix_depth : bool``), states its unit."""
    bad = []
    for name, _ in OBJECTS:
        target = griffe_package[name]
        target = target.final_target if target.is_alias else target
        if target.docstring is None:
            continue
        for section in target.docstring.parse(griffe.Parser.numpy):
            if section.kind.value not in ("parameters", "other parameters"):
                continue
            for entry in section.value:
                text = entry.description
                if str(entry.annotation).startswith("bool"):
                    continue
                if quantity(entry.name) and not (
                    UNIT.search(text) or DEFERS.search(text)
                ):
                    bad.append((name, entry.name))
    assert not bad, f"parameters without their unit (conventions.qmd, Units): {bad}"


def compat_modules() -> list[str]:
    """Every module of seis named ``compat``."""
    return [
        m.name
        for m in pkgutil.walk_packages(seis.__path__, "seis.")
        if m.name.rsplit(".", 1)[-1] == "compat"
    ]


def test_there_is_a_compat_module():
    assert "seis.associate.octo.compat" in compat_modules()


@pytest.mark.parametrize("module", compat_modules())
def test_compat_modules_say_whose_conventions(module):
    """A ``compat`` module reproduces the original's interface and
    conventions, and its docstring says so."""
    doc = importlib.import_module(module).__doc__ or ""
    assert re.search(r"\bconventions\b", doc), (
        f"{module}: the module docstring must say that it follows the "
        "original's conventions (conventions.qmd, Where other conventions apply)"
    )
