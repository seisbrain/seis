"""
The conventions of ``docs/about/conventions.qmd`` that can be checked
mechanically, over the public API the API reference documents (the walk of
``tests/core/test_docstrings.py``, `shared.documented_objects`, and the
methods of the extension's documented classes):

- no parameter, ``DEFAULTS`` entry, public name (converters aside), shared
  table column or column of the locators' and HASH's array results names
  its unit (``_km``, ``_deg``, ``_ms``);
- no parameter or ``DEFAULTS`` entry spells a band other than ``frequency_min``
  and ``frequency_max``, or puts a phase last (``radiation_s``), and none, nor a
  column of a table, a docstring or a guide, has a name that seis no longer uses
  (``starttime``);
- a documented parameter named for a physical quantity (distance, depth,
  elevation, thickness, velocity, density, time, period, frequency, moment,
  angle, gap)
  states a unit, or refers to the function that does (which unit is right
  is for the review);
- a ``compat`` module says that it follows the original's conventions;
- every documented function with a ``datum`` keyword (a model top other
  than sea level) has its program's row in the page's Datum table;
- an event's reference origin is its preferred, else its last, in the
  event tables and for a Green's-function source, which is at its moment
  tensor's own origin before that, a centroid's time the middle of its
  triangle;
- the depths that Octo and HypoDD's ``travel_times`` named ``z`` (m below
  sea level, positive down) are named ``depth``, in parameters, settings
  and returned columns (``z`` is up);
- a moment tensor is in QuakeML's order, r up, t south, p east, in
  `seis.source` and `seis.greens` alike: `double_couple_tensor` matches
  an ObsPy ``Tensor`` filled by name, and `greens` gives the page's
  strike-slip its first motions;
- every warning class is defined in `seis.warnings` and every exception
  class in `seis.exceptions`, each under its module's base, named once and
  in the API reference, and no other namespace offers one.

The only exemptions are the page's: ``compat`` modules and
`seis.test.reference` (not in the API reference). The rest of the page
(signs, other frames, datums) is for the review, not for this file.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import pathlib
import pkgutil
import re
import warnings
from collections.abc import Mapping

import griffe
import numpy as np
import pandas as pd
import pytest
from shared import (
    doc_sections,
    documented_objects,
    is_compiled,
    reference_names,
    resolve,
    spy_arrays,
)

import seis
import seis.exceptions as se
import seis.warnings as sw
from seis.core import _schema
from seis.core._relative import DT_ALL_COLUMNS
from seis.core.stations import CHANNEL_COLUMNS
from seis.warnings import RiskySettingWarning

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


#: Names of one concept spelt another way (conventions.qmd, Names and
#: identifiers): a band is ``frequency_min`` and ``frequency_max``; a phase comes first
#: (``s_radiation``), as a trailing ``_s`` reads as seconds.
OTHER_SPELLINGS = (
    "freq_min",
    "freq_max",
    *(f"{w}_{p}" for w in ("radiation", "lta", "sta", "window", "order") for p in "ps"),
)
#: Names that went when each thing got one name, of options and of columns.
FORMER_NAMES = {
    # the two ends of a range or of an axis are quantity_min and quantity_max
    *("freqmin", "freqmax", "max_frequency", "max_magnitude"),
    *("min_depth", "max_depth", "depth_range", "max_distance"),
    *("min_slope", "max_slope", "min_velocity", "max_velocity"),
    *("start_time", "end_time", "starttime", "endtime", "start_date", "end_date"),
    *("minlatitude", "maxlatitude", "minlongitude", "maxlongitude", "lag_window"),
    # one name for one thing
    *("mag", "mag_uncertainty", "takeoff", "takeoff_uncertainty", "dvv_error"),
}
#: Options that went, by package: names that another package, or a table, still has.
FORMER_OPTIONS = {
    "catalog": {"start", "end"},
    "greens": {"model", "top"},
    "hypoinverse": {"pick_uncertainty", "wave"},
    "io": {"source"},
    "isola": {"time_shift", "top"},
    "pick": {"on", "off"},
    "surface": {"wavelengths"},
    "traveltime": {"model", "wave"},
}
#: Names that programs gave what conventions.qmd's table of shared names has
#: under another.
OTHER_NAMES = FORMER_NAMES | {
    "stream",
    "max_gap",
    "association_cutoff_distance",
    "depth_step",
    "distance_step",
    "n_p_picks",
    "n_s_picks",
    "min_phases",
    "num_scatter",
    "vp_vs",
    "vpvs_factor",
    "sample_rate",
}


def spelt_another_way(name: str) -> bool:
    """Whether ``name`` is one of `OTHER_NAMES` or holds one of `OTHER_SPELLINGS`
    as whole ``_`` parts."""
    return name in OTHER_NAMES or any(f"_{o}_" in f"_{name}_" for o in OTHER_SPELLINGS)


@pytest.mark.parametrize(
    "name, other",
    [
        ("freq_min", True),
        ("energy_freq_max", True),
        ("radiation_s", True),
        ("radiation_p_value", True),
        ("lta_s", True),
        ("window_p", True),
        ("max_gap", True),
        ("vp_vs", True),
        ("freqmin", True),
        ("max_depth", True),
        ("mag_uncertainty", True),
        ("frequency_min", False),
        ("max_separation", False),
        ("s_radiation", False),
        ("s_window", False),
        ("radiation_pattern", False),
        ("vp_vs_ratio", False),
    ],
)
def test_spelt_another_way(name, other):
    assert spelt_another_way(name) is other


def test_one_spelling_per_concept():
    """Parameters and ``DEFAULTS`` entries spell a band and a phase one way, and
    none has a name that went: a branch from before that brings it back, and git
    merges it without a conflict. (What ``from_obspy`` takes is an ObsPy
    ``Stream``.)"""
    legacy = [
        f"{owner}.{name}".removeprefix("seis.")
        for owner, name in public_names()
        if owner.endswith(".legacy")
    ]
    assert "pick.legacy.ar_aic" in legacy
    bad = []
    for name, obj in OBJECTS + COMPILED + [(n, resolve(n)) for n in legacy]:
        if name.endswith(".from_obspy"):
            continue
        names = parameter_names(obj)
        if name.rsplit(".", 1)[-1].endswith("DEFAULTS"):
            names += defaults_keys(obj)
        bad += [f"seis.{name}: {n}" for n in names if spelt_another_way(n)]
    assert not bad, f"names spelt another way: {bad}"


def test_former_names_are_gone_from_tables():
    """From the shared tables, and from what a docstring says of the others.
    (``tr`` takes ObsPy's names.)"""
    held = table_columns()
    for name, obj in OBJECTS:
        if not name.endswith(".tr"):
            held[name] = re.findall(r"`(?:\w+\.)*(\w+)[`=]", inspect.getdoc(obj) or "")
    held = {name: FORMER_NAMES.intersection(words) for name, words in held.items()}
    bad = {name: words for name, words in held.items() if words}
    assert not bad, f"former names: {bad}"


def former_options(name: str) -> set[str]:
    """Those of the packages that ``name`` goes through (``source.isola.io``)."""
    return set().union(*(FORMER_OPTIONS.get(part, ()) for part in name.split(".")))


def test_former_options_are_gone():
    """From the parameters and from what is said of them; a table may still have a
    column of the name."""
    bad = {}
    for name, obj in OBJECTS:
        said = doc_sections(inspect.getdoc(obj) or "").get("Parameters", [])
        words = {*parameter_names(obj), *re.findall(r"`(\w+)`", "".join(said))}
        if words := words & former_options(name):
            bad[name] = words
    assert not bad, f"former options: {bad}"


def test_former_names_are_gone_from_the_guides():
    """From the names in backticks, alone or with a value (``on=3``): those of a
    package's options on the pages of its name. ObsPy's names stand in a call or
    after a dot (``stats.starttime``)."""
    bad = {}
    for page in sorted(CONVENTIONS.parents[1].glob("*/*.qmd")):
        text = page.read_text(encoding="utf-8")
        text = re.sub(r"^```.*?^```", "", text, flags=re.S | re.M)
        names = re.findall(r"`(\w+)(?:=[^`]*)?`", text)
        words = (FORMER_NAMES | former_options(page.stem)).intersection(names)
        if words:
            bad[f"{page.parent.name}/{page.name}"] = words
    assert not bad, f"former names: {bad}"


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
    """``(name, spied, function, options)``: a catalog function on the example
    data, the call whose arrays it reads, and its options where it
    takes the example's differential times, else None."""
    import seis.locate.growclust as grow
    import seis.locate.hypodd as hdd
    import seis.locate.hypoinverse as hypo
    import seis.locate.nonlinloc as nll
    import seis.source.hash as hash

    return [
        (
            "hypoinverse",
            "seis._seis.hypoinverse.locate",
            hypo.locate,
            None,
        ),
        ("nonlinloc", "seis._seis.nonlinloc.locate", nll.locate, None),
        (
            "growclust",
            "seis._seis.growclust.relocate",
            grow.relocate,
            {"fill_cc": 1.0},
        ),
        ("hypodd", "seis._seis.hypodd.relocate", hdd.relocate, {}),
        (
            "hash",
            "seis.source.hash.core.engine",
            hash.focal_mechanisms,
            None,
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
    name, spied, function, options = run
    kw = {}
    if options is not None:
        kw = {"differential_times": example.differential_times, **options}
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
    a flag (``fix_depth : bool``) and a date, states its unit."""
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
                # (a flag and a date have no unit)
                if str(entry.annotation).startswith(("bool", "datetime")):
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


# ---------------------------------------------------------- datums

CONVENTIONS = pathlib.Path(__file__).parents[1] / "docs" / "about" / "conventions.qmd"


def _datum_rows() -> list[str]:
    """The first cells of the page's Datum table, in lower case."""
    section = CONVENTIONS.read_text().split("### Datum", 1)[1].split("\n#", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")][2:]
    return [row.split("|")[1].strip().lower() for row in rows]


def test_datum_keywords_have_a_datum_row():
    rows = _datum_rows()
    assert "hypodd" in rows
    programs = set()
    for name, obj in OBJECTS:
        try:
            params = (
                obj if name.endswith(".SETTINGS") else inspect.signature(obj).parameters
            )
        except (TypeError, ValueError):
            continue
        if "datum" in params:
            programs.add(name.split(".")[-2])
    assert {"greens", "isola", "taup"} <= programs
    missing = [p for p in sorted(programs) if not any(p in row for row in rows)]
    assert not missing, f"no row in the Datum table of conventions.qmd: {missing}"


# ---------------------------------------------------------- event origins


def test_event_origins():
    """The page's Data model and Green's functions: an event's reference
    origin is its preferred, else its last, in the event tables and for a
    Green's-function source; the source is at its moment tensor's own
    origin before either, and a centroid's time is the middle of its
    triangle."""
    import obspy
    from obspy.core.event import (
        Catalog,
        Event,
        FocalMechanism,
        MomentTensor,
        Origin,
        SourceTimeFunction,
        Tensor,
    )

    from seis.core import select
    from seis.greens._source import as_sources

    t = obspy.UTCDateTime(2020, 1, 1)
    origins = [
        Origin(latitude=0.0, longitude=0.0, depth=3000.0 + 1000.0 * i, time=t + i)
        for i in range(3)
    ]
    tensor = Tensor(m_rr=1e15, m_tt=-1e15, m_pp=0.0, m_rt=0.0, m_rp=0.0, m_tp=0.0)
    mt = MomentTensor(tensor=tensor)
    ev = Event(origins=origins[:2], focal_mechanisms=[FocalMechanism(moment_tensor=mt)])

    def depths():
        tables = seis.core.to_tables(Catalog([ev]), read_picks=False)
        (src,) = as_sources(tables)
        return select.reference_origins(tables)["depth"].item(), src.depth

    assert depths() == (4000.0, 4000.0)  # the last
    ev.preferred_origin_id = origins[0].resource_id
    assert depths() == (3000.0, 3000.0)  # the preferred
    centroid = origins[2]
    centroid.origin_type = "centroid"
    ev.origins.insert(1, centroid)  # neither preferred nor last
    mt.derived_origin_id = centroid.resource_id
    mt.source_time_function = SourceTimeFunction(type="triangle", duration=2.0)
    tables = seis.core.to_tables(Catalog([ev]), read_picks=False)
    assert select.reference_origins(tables)["depth"].item() == 3000.0
    (s,) = as_sources(tables)
    assert (s.depth, s.time) == (5000.0, np.datetime64("2020-01-01T00:00:01"))


# ------------------------------------------------------------------ depths

#: Parameters that are depths (m below sea level, positive down), by
#: function: once named ``z``, ``zlim``, ``station_z``, ``source_z`` and
#: ``receiver_z`` (conventions.qmd, Coordinates: ``z`` is up). The
#: bindings too: a wrapper that calls one positionally does not show its
#: keywords.
DEPTH_PARAMETERS = {
    "_seis.octo.associate": ["station_depth", "depth_range"],
    "_seis.octo.check_params": ["depth_range"],
}


@pytest.mark.parametrize("name", sorted(DEPTH_PARAMETERS))
def test_depths_are_named_depth(name):
    params = list(inspect.signature(resolve(name)).parameters)
    assert set(DEPTH_PARAMETERS[name]) <= set(params), name
    z = [p for p in params if p in ("z", "zlim") or p.endswith("_z")]
    assert not z, f"{name}: depths named z: {z}"


def test_octo_depths_are_named_depth():
    """Octo's options; compat keeps PyOcto's ``z`` and
    ``zlim``."""
    from seis.associate import octo
    from seis.associate.octo import compat

    for function in (octo.associate, octo.station_tables):
        names = inspect.signature(function).parameters.keys()
        assert {"depth_min", "depth_max"} <= names
    assert "zlim" in inspect.signature(compat.OctoAssociator).parameters


# ---------------------------------------------------------- moment tensors


#: An id seis makes (Conventions, "Resource id"): the program, the kind
#: and an id, or a method id.
RESOURCE_ID = re.compile(
    r"smi:local/seis/(method/[a-z0-9_]+(/[a-z0-9_]+)*|[a-z0-9_]+/[a-z_]+/[^/].*)"
)


def test_resource_ids_follow_the_pattern():
    """Every id seis makes is ``smi:local/seis/<program>/<kind>/<id>``:
    the tables' filled ids, content keys and summary origins as the
    program ``tables``, example data as ``examples``, and the HASH phase
    readers' picks as ``hash``. Ids the user gave are kept."""
    from obspy.core import event as ev

    from seis import examples
    from seis.core import tables as T
    from seis.core import to_catalog
    from seis.source.hash import io as hio

    def kinds(ids) -> set[tuple[str, str]]:
        ids = list(ids)
        assert all(RESOURCE_ID.fullmatch(i) for i in ids), ids
        return {tuple(i.split("/")[2:4]) for i in ids}

    assert kinds(T.new_ids("nonlinloc", "origin", 2)) == {("nonlinloc", "origin")}
    picks = pd.DataFrame({"event_id": ["e1", "e1"], "station": ["A", "B"]})
    t = T.to_tables({"picks": picks})
    assert kinds(t.picks["resource_id"]) == {("tables", "pick")}
    events = pd.DataFrame(
        {
            "event_id": ["e1"],
            "time": pd.to_datetime(["2024-01-01"]),
            "latitude": [1.0],
            "longitude": [3.0],
            "magnitude": [1.5],
        }
    )
    t = T.to_tables({"events": events})
    assert kinds(t.origins["resource_id"]) == {("tables", "origin")}
    assert kinds(t.magnitudes["resource_id"]) == {("tables", "magnitude")}
    assert kinds([str(to_catalog(t).resource_id)]) == {("tables", "catalog")}
    anonymous = ev.Event(origins=[ev.Origin(latitude=1.0, longitude=2.0)])
    anonymous.resource_id = None
    t = T.to_tables(ev.Catalog(events=[anonymous]))
    assert kinds(t.events["event_id"]) == {("tables", "event")}
    named = ev.Event(resource_id=ev.ResourceIdentifier("smi:local/event/1"))
    assert T.to_tables(ev.Catalog(events=[named])).events["event_id"].tolist() == [
        "smi:local/event/1"
    ]
    catalog = examples.make_synthetic(n_events=2, n_stations=3).catalog
    assert kinds(catalog.events["event_id"]) == {("examples", "event")}
    phase = pathlib.Path(__file__).parents[1] / "vendor" / "hash" / "north1.phase"
    _, hash_picks = hio.read_fpfit_phase(phase)
    assert kinds(hash_picks["resource_id"]) == {("hash", "pick")}


def _double_couple_rtp(strike, dip, rake):
    """A unit double couple, M = n s + s n with the fault normal n and the
    slip s (Aki & Richards, 2002, ch. 4), as a 3 x 3 matrix in r (up), t
    (south), p (east): written from the vectors, independent of
    `seis.source.double_couple_tensor`."""
    st, dp, rk = np.radians([strike, dip, rake])
    normal = np.array([-np.sin(dp) * np.sin(st), np.sin(dp) * np.cos(st), -np.cos(dp)])
    slip = np.array(
        [
            np.cos(rk) * np.cos(st) + np.cos(dp) * np.sin(rk) * np.sin(st),
            np.cos(rk) * np.sin(st) - np.cos(dp) * np.sin(rk) * np.cos(st),
            -np.sin(rk) * np.sin(dp),
        ]
    )
    ned_to_rtp = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    n, s = ned_to_rtp @ normal, ned_to_rtp @ slip
    return np.outer(n, s) + np.outer(s, n)


MECHANISMS = [(30.0, 60.0, 90.0), (0.0, 90.0, 0.0), (110.0, 35.0, -40.0)]


@pytest.fixture(scope="module")
def wholespace_store():
    from seis import greens

    return greens.wholespace.compute(
        velocity_p=6000.0,
        velocity_s=3464.0,
        density=2700.0,
        source_depths=[3000.0, 4000.0],
        distances=[0.0, 2000.0, 4000.0],
        sampling_rate=50.0,
    )


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_moment_tensor_order(wholespace_store, mechanism):
    """`source.double_couple_tensor` is in QuakeML's order (conventions.qmd,
    Moment tensors): `greens.source` given it makes the same seismograms as
    an ObsPy event whose ``Tensor`` is filled by name from the double couple
    in r, t, p, and a swap of two elements does not."""
    import obspy
    from obspy.core.event import Event, FocalMechanism, MomentTensor, Origin, Tensor

    from seis import greens
    from seis.source import double_couple_tensor

    m0, time = 1e15, obspy.UTCDateTime(2020, 1, 1)
    m = m0 * _double_couple_rtp(*mechanism)
    axis = {"r": 0, "t": 1, "p": 2}
    tensor = Tensor(
        **{
            f"m_{a}{b}": m[axis[a], axis[b]]
            for a, b in ("rr", "tt", "pp", "rt", "rp", "tp")
        }
    )
    event = Event(
        origins=[Origin(latitude=0.0, longitude=0.0, depth=3500.0, time=time)],
        focal_mechanisms=[FocalMechanism(moment_tensor=MomentTensor(tensor=tensor))],
    )
    stations = pd.DataFrame(
        {
            "network": "XX",
            "station": ["A", "B", "C"],
            "latitude": [0.011, -0.007, 0.002],
            "longitude": [0.017, 0.013, -0.024],
            "elevation": 0.0,
        }
    )
    vector = double_couple_tensor(*mechanism, m0)

    def seismograms(sources):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RiskySettingWarning)
            st = greens.seismograms(wholespace_store, sources, stations)
        return np.concatenate([patch.data for patch in st])

    def source(moment_tensor):
        return greens.source(0.0, 0.0, 3500.0, time, moment_tensor=moment_tensor)

    want = seismograms(obspy.Catalog([event]))
    got = seismograms(source(vector))
    scale = np.abs(want).max()
    assert scale > 0
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * scale)
    swapped = vector[[0, 1, 2, 3, 5, 4]]  # m_rp and m_tp exchanged
    assert np.abs(seismograms(source(swapped)) - want).max() > 1e-3 * scale


def test_moment_tensor_frame(wholespace_store):
    """conventions.qmd's strike-slip (strike 0, dip 90, rake 0; m_tp =
    -1e15 N·m) through a whole-space store: the first motion on Z is up
    (compression) at a station to the north-east and down at one to the
    south-east. This pins the frame of `seis.greens`, not only the order."""
    import obspy

    from seis import greens, source

    stations = pd.DataFrame(
        {
            "network": "XX",
            "station": ["NE", "SE"],
            "latitude": [0.0225, -0.0225],
            "longitude": [0.0225, 0.0225],
            "elevation": 0.0,
        }
    )
    tensor = source.double_couple_tensor(0.0, 90.0, 0.0, 1e15)
    np.testing.assert_allclose(tensor, [0, 0, 0, 0, 0, -1e15], atol=1.0)
    src = greens.source(
        0.0, 0.0, 3500.0, obspy.UTCDateTime(2020, 1, 1), moment_tensor=tensor
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RiskySettingWarning)
        st = greens.seismograms(wholespace_store, src, stations)
    first = {}
    for patch in st.select(channel="*Z"):
        (z,), (station,) = patch.data, patch.get_array("station").tolist()
        first[station] = z[np.flatnonzero(np.abs(z) > 1e-3 * np.abs(z).max())[0]]
    assert first["NE"] > 0 > first["SE"]


# --------------------------------------------------------------------------
# Warnings and exceptions
# --------------------------------------------------------------------------

SOURCE = pathlib.Path(seis.__file__).parent

#: ObsPy's uncertainty object, whose name ends like an exception's.
NOT_EXCEPTIONS = {"QuantityError"}


def _classes(module) -> dict[str, type]:
    """The classes a module defines."""
    return {
        name: obj
        for name, obj in vars(module).items()
        if inspect.isclass(obj) and obj.__module__ == module.__name__
    }


def _exception_classes(source: str, known: set[str]) -> set[str]:
    """The classes in ``source`` (functions' own included) that derive from
    an exception: one of ``known``, or a class found here."""
    nodes = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ClassDef)]
    found: set[str] = set()
    while True:
        more = {
            n.name
            for n in nodes
            for b in n.bases
            if ast.unparse(b).rpartition(".")[2] in known | found
        }
        if more <= found:
            return found
        found |= more


def test_exception_classes_rule():
    """The rule sees indirect and local classes."""
    source = """
class A(aw.SeisWarning): ...
class B(A): ...
class C(dict): ...
def f():
    class D(ValueError): ...
"""
    assert _exception_classes(source, {"SeisWarning", "ValueError"}) == {"A", "B", "D"}


def test_warnings_and_exceptions_live_in_two_modules():
    """No other module of seis defines a warning or exception class, or
    offers one under its own name."""
    known = {
        name
        for name, obj in vars(builtins).items()
        if inspect.isclass(obj) and issubclass(obj, BaseException)
    }
    ours = set(_classes(sw)) | set(_classes(se))
    wrong, offered = [], []
    for path in sorted(SOURCE.rglob("*.py")):
        where = path.relative_to(SOURCE).as_posix()
        assert path.name not in ("_warnings.py", "_exceptions.py"), where
        if where in ("warnings.py", "exceptions.py"):
            continue
        source = path.read_text(encoding="utf-8")
        found = _exception_classes(source, known | ours) - NOT_EXCEPTIONS
        wrong += [f"{where}: {name}" for name in sorted(found)]
        public = re.search(r"^__all__ = [\[(](.*?)[\])]", source, re.M | re.S)
        if public:
            names = set(re.findall(r'"(\w+)"', public[1]))
            offered += [f"{where}: {name}" for name in sorted(names & ours)]
    assert not wrong, f"move to seis.warnings or seis.exceptions: {wrong}"
    assert not offered, f"import it from seis.warnings or seis.exceptions: {offered}"


def test_the_trees_of_warnings_and_exceptions():
    """One root each (and `_Signal` for what seis catches itself), every
    name used once, every public class listed in ``__all__`` and in the API
    reference; a seis exception is also a builtin one."""
    kinds, errors = _classes(sw), _classes(se)
    assert not set(kinds) & set(errors)
    assert all(issubclass(c, sw.SeisWarning) for c in kinds.values())
    assert all(issubclass(c, se.SeisError | se._Signal) for c in errors.values())
    for module, classes in ((sw, kinds), (se, errors)):
        public = {name for name in classes if not name.startswith("_")}
        assert set(module.__all__) == public
        short = module.__name__.removeprefix("seis.")
        listed = {
            name.rpartition(".")[2]
            for name in reference_names()
            if name.startswith(f"{short}.")
        }
        assert listed == public
    for error in set(errors.values()) - {se.SeisError}:
        builtin = (ValueError, RuntimeError, OSError)
        assert issubclass(error, builtin) != issubclass(error, se._Signal)
    # Filters by group, and the one kind that is part of another.
    groups = {sw.SkippedWarning, sw.FailedWarning, sw.AdjustedWarning}
    groups |= {sw.QualityWarning}
    for c in set(kinds.values()) - groups - {sw.SeisWarning}:
        assert issubclass(c, tuple(groups)), c
        assert set(c.__bases__) <= groups | {sw.PickSkippedWarning}, c
    assert sw.DuplicatePickWarning.__base__ is sw.PickSkippedWarning


def test_the_bindings_define_no_exceptions():
    """The extension raises builtin exceptions."""
    crate = SOURCE.parents[1] / "crates" / "seis-py" / "src"
    if not crate.is_dir():
        pytest.skip("the crates are not here (the tests run outside the repository)")
    made = [p.name for p in crate.rglob("*.rs") if "create_exception!" in p.read_text()]
    assert not made
