"""
Columnar event tables: the internal representation of catalogs.

Every catalog API converts its input once with `to_tables()`, reads
columns from the tables (numpy views go to Rust), writes its results as
new rows (`new_rows()`) and returns them with `output_results()`,
which returns the kind of catalog it was given in every program::

    from seis.core import tables as T

    def locate(catalog, stations, **params):
        tables = T.to_tables(catalog)
        ...  # read tables.picks, tables.origins; run Rust
        origins = T.new_rows("origins", "hypoinverse", event_id=..., time=..., ...)
        arrivals = T.new_rows("arrivals", "hypoinverse", origin_id=..., ...)
        return T.output_results(
            catalog, tables, {"origins": origins, "arrivals": arrivals}
        )

Kinds: ObsPy (a ``Catalog`` or ``Event``), pydantic (a
``schema.Catalog``, or a ``schema.Event`` for one Event) or tables
(`EventTables`, a DataFrame or a mapping of them, or the path of a file). A
catalog API returns the kind it was given: ObsPy in, ObsPy out; pydantic in,
pydantic out; tables in, `EventTables` out.
`to_catalog()`, `to_pydantic()` and `to_tables()` convert
between them. Released obsplus (0.3.5) gives its pydantic ``Catalog`` no
sequence behaviour, so use ``catalog.events`` for its length, indexing
and iteration (``len(cat.events)``, ``cat.events[0]``).

An ObsPy output is a copy of the input with the results in it, which shares
nothing with it.
For a pydantic input, results share unchanged objects with the input;
every event of the output (changed or not) is a shallow copy of the
input's with lists of its own (picks, origins, magnitudes, comments,
...), and so is the catalog with its events and comments. The input
itself is never changed.
`to_catalog()` and `to_pydantic()` copy an input of the other
object kind (`seis.core._objects.Converter`), so the result
shares nothing with it, and an ObsPy input loses in pydantic the fields
obsplus cannot hold (see below); a tables input they build from the
tables. A single input Event gives an Event, of either object kind.

The tables hold every field of the pydantic schema except those in
`seis.core._schema.UNREPRESENTED` (the catalog's own attributes, the
ids and creation info of comments, and the derived ``seed_string``); those
are lost only when objects are built from tables. ObsPy fields that
obsplus cannot hold (e.g. nodal-plane and principal-axis errors) are lost
in the tables and in pydantic objects. Text that is empty or None becomes
``""`` in the tables and None in objects. Times are exact to the
nanosecond in tables, from ObsPy and in ObsPy outputs, and rounded to the
microsecond in pydantic objects (Python ``datetime``). Objects without a
resource id get one (`seis.core._objects.child_ids()`, never one a
sibling has), which object outputs carry too; an event without one gets
an id from its content (`seis.core._objects.content_digest()`).

One bad object never aborts a catalog, and costs as little as it can:

- objects that repeat a resource id within an event's origins, picks,
  focal mechanisms or magnitudes (so references to it are ambiguous):
  the first is kept, the others are left out of the tables, with one
  ``DataSkippedWarning`` naming event, kind and id;
- a time outside 1677 to 2262 counts as missing, with one
  ``AdjustedWarning`` naming the objects;
- the whole event is left out (``EventSkippedWarning``) only when, in tables
  given as input, its arrivals name an origin it does not have;
- `to_pydantic()` leaves out events with an origin without a time
  (which obsplus requires), with one warning too.

Objects left out of the tables stay in an object output (it is made from
the input's objects).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
from collections.abc import Callable, Collection, Mapping
from typing import NoReturn, overload

import numpy as np
import pandas as pd

import seis
from seis.core import _objects, _warn
from seis.core._checks import (
    check_latitudes,
    code_text,
    floats,
    require_columns,
    warn_km,
)
from seis.core._keys import (
    id_string,
    id_strings,
    is_event,
    is_obspy,
    is_path,
    is_pydantic,
    isin,
    keys,
)
from seis.core._schema import (
    ENUMS,
    MORE_COLUMNS,
    OBJECT_CLASSES,
    SCHEMAS,
    TABLES,
    empty_table,
)
from seis.core.stations import _CODES
from seis.core.times import _checked_ns, to_datetime64
from seis.warnings import AdjustedWarning, DataSkippedWarning, EventSkippedWarning

#: Preferred-object columns of the events table, by table name.
PREFERRED = {
    "origins": "preferred_origin_id",
    "focal_mechanisms": "preferred_focal_mechanism_id",
    "magnitudes": "preferred_magnitude_id",
}


class _Table:
    """One table of `EventTables`, held in the instance's ``__dict__``
    under its name. Each read gives a fresh shallow copy (cheap under
    pandas' copy on write: it shares the data until one side is changed),
    so editing it with pandas leaves the tables as they were. A table
    cannot be assigned (`EventTables.replace()` makes new tables); the
    ``__set__`` that refuses it also keeps the instance's ``__dict__``
    from shadowing the descriptor."""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    @overload
    def __get__(self, obj: None, owner: type | None = None) -> _Table: ...

    @overload
    def __get__(self, obj: EventTables, owner: type | None = None) -> pd.DataFrame: ...

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        try:
            df = obj.__dict__[self.name]
        except KeyError:
            raise AttributeError(
                f"'EventTables' object has no attribute {self.name!r}",
                name=self.name,
                obj=obj,
            ) from None
        return df.copy(deep=False)

    def __set__(self, obj: EventTables, df: pd.DataFrame) -> NoReturn:
        raise _immutable(self.name)


def _immutable(name: str) -> AttributeError:
    """The error for changing `EventTables`: they are immutable."""
    hint = f"tables.replace({name}=...)" if name in TABLES else "tables.replace()"
    return AttributeError(
        f"EventTables are immutable: cannot set {name!r}; {hint} gives new "
        "tables with a table replaced"
    )


class EventTables:
    """
    Event data as one DataFrame per object type.

    Construct it with `to_tables()`, or from your own DataFrames; the
    constructor normalizes and validates the frames it is given (missing
    tables are empty, missing columns take their missing value, dtypes are
    set, enumerations checked, links verified, bad events left out). The
    location, relocation and focal-mechanism programs take it and return
    it, and `seis.associate.octo.associate()` returns it; `to_catalog()` and
    `to_pydantic()` convert it to a catalog.

    The tables and their main columns (units):

    - ``events``, one row per event: ``event_id`` (unique),
      ``preferred_origin_id``, ``preferred_focal_mechanism_id``, and seis's own
      ``is_new`` (True for an event that `seis.detect.associate()` found).
    - ``origins``, one per origin: ``event_id``, ``resource_id``,
      ``preferred`` (True for at most one an event: its reference origin,
      where the events table names none; without one it is the event's last),
      ``time`` (UTC), ``latitude`` and ``longitude``
      (degrees), ``depth`` (m below sea level), ``standard_error`` (s),
      ``method_id``, and seis's own ``cluster``, ``cluster_size``,
      ``n_dt_p`` and ``n_dt_s``: a relocation's cluster, its number of
      events, and the P and S differential times used (GrowClust, HypoDD;
      NaN for other origins).
    - ``picks``, one per pick: ``event_id``, ``resource_id``, ``network``,
      ``station``, ``location``, ``channel``, ``phase_hint``, ``time``
      (UTC), ``uncertainty`` (s), ``polarity``, ``onset``.
    - ``arrivals``, one per pick associated with an origin (its
      ``time_weight``, and the origin's ``used_phase_count``, tell whether
      it was used): ``event_id``,
      ``origin_id``, ``pick_id``, ``phase``, ``distance`` (epicentral,
      degrees), ``azimuth`` (to the station) and ``takeoff_angle``
      (degrees), ``time_residual`` (s), ``time_weight``, and seis's own
      ``takeoff_azimuth`` (degrees): the azimuth of the ray at the source
      where a program traces rays (NonLinLoc; in a 3D model it differs from
      ``azimuth``).
    - ``focal_mechanisms``, one per mechanism: ``event_id``, ``preferred``,
      ``strike_1``, ``dip_1``, ``rake_1``, ``strike_2``, ``dip_2``,
      ``rake_2``, the principal axes ``t_azimuth``, ``t_plunge``,
      ``t_length``, ``p_*`` and ``n_*`` (degrees, the plunge below the
      horizontal as GCMT and ObsPy's NDK reader give it; length N·m), and
      seis's own ``quality`` (a grade, "A" best), ``probability``,
      ``n_acceptable`` and ``sp_misfit`` (HASH's). QuakeML's principal axes
      need the T and P axes, each with its length: objects hold the axes there
      when they are complete, otherwise (HASH's, which have no length) as
      seis's own fields, so that written QuakeML stays valid.
    - ``amplitudes`` and ``magnitudes``, one per amplitude or magnitude.

    Ids are text: ``event_id`` is the event's resource id (made unique) and
    links every table to its event, ``resource_id`` is a row's own id, and
    ``origin_id`` and ``pick_id`` link an arrival to its origin and pick.
    Times are ``datetime64[ns]`` (UTC); depths are in m and epicentral
    distances in degrees, as in QuakeML, as are a pick's
    ``horizontal_slowness`` (s/degree) and an arrival's
    ``horizontal_slowness_residual`` (uncertainties of a position, such
    as ``horizontal_uncertainty``, in m); missing text is ``""``, a missing number NaN.
    An uncertainty's confidence level (``depth_confidence_level``,
    ``confidence_level`` of the horizontal one, in %) says what it is; seis's
    programs record it: 68.27 for one sigma (Hypoinverse, NonLinLoc), 95
    for HypoDD's 1.96 sigma, 50 for GrowClust's bootstrap median absolute
    deviations of depth and time (the half-width of the central half; its
    horizontal one, a quadrature sum of two, has none). The level of a
    horizontal ellipse is its coverage in two dimensions: 95 for HypoDD's
    2.4477 sigma, 68.27 for NonLinLoc's 1.5152 sigma (Hypoinverse's
    horizontal uncertainty, a largest one-sigma error, is labelled 68.27 as
    one quantity). A program that needs a standard deviation (HASH;
    NonLinLoc and polarity analysis for pick times) divides a value by the
    Gaussian half-width of its level in its dimensions (1.96 at 95%, 0.6745
    at 50% for one quantity; 2.4477 at 95% for an ellipse) and takes a
    value without a level as one standard deviation.
    seis's own fields (named above) are not in QuakeML:
    ObsPy objects hold them in ``extra`` (namespace
    ``https://seisbrain.github.io/seis``, written to QuakeML as elements of
    it), pydantic objects as a comment ``"seis:<name>=<value>"``.
    Names follow obsplus (``picks_to_df``, ``arrivals_to_df``,
    ``events_to_df``), and ``seis.core.tables.SCHEMAS`` lists every column
    of every table.

    ``unread`` names the tables that were not read (``to_tables(...,
    read_picks=False)``: picks, arrivals and amplitudes), so that they are not taken
    for empty ones: `output_results()` checks new rows of those
    tables against the source's objects instead.

    Event tables are immutable. Each table (``tables.picks``, and each
    value of `as_dict()`) is a fresh copy on every access, cheap under
    pandas' copy on write: edit it with pandas (``.loc`` writes, new or
    changed columns) and the tables stay as they were. The constructor
    keeps such copies of the frames it is given, so editing those
    afterwards does not reach the tables either. To keep an edit, make
    new tables with `replace()`: ``tables = tables.replace(picks=picks)``.
    A table cannot be assigned (``tables.picks = picks`` raises
    ``AttributeError``). Objects inside cells (comments, descriptions) are
    shared, as with any pandas copy, and so may be arrays written to
    directly (``picks["time"].array[0] = t``).

    Parameters
    ----------
    events : pandas.DataFrame, optional
        The events table. An obsplus ``events_to_df`` style events table
        (``time``, ``latitude``, ``longitude``, ``depth``, ``magnitude``
        columns, or some of them) also gives the origins and magnitudes when
        those tables are not given. If it is the only table it needs no
        ``event_id``: the events are numbered from ``"0"``.
    origins : pandas.DataFrame, optional
        The origins table.
    picks : pandas.DataFrame, optional
        The picks table.
    arrivals : pandas.DataFrame, optional
        The arrivals table. Arrivals without an ``event_id`` take the event of
        their origin.
    amplitudes : pandas.DataFrame, optional
        The amplitudes table.
    focal_mechanisms : pandas.DataFrame, optional
        The focal mechanisms table.
    magnitudes : pandas.DataFrame, optional
        The magnitudes table.

    Raises
    ------
    TypeError
        If a table is not a DataFrame.
    ValueError
        If a column has another name (``lat``) or cannot take its schema dtype,
        an enumerated column holds a value that is not allowed, or a latitude
        lies beyond a pole.

    Warns
    -----
    DataSkippedWarning
        For the columns of your own tables that no table has (``remarks``), which
        are left out.
    RiskySettingWarning
        If the depths of your own table differ and all lie within 100 m of sea
        level, as depths in km do.

    Examples
    --------
    ```python
    import seis.locate.hypoinverse as hypo
    from seis import examples

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)  # EventTables too
    origins = located.origins.query("preferred")
    print(origins[["event_id", "latitude", "longitude", "depth"]].head(2))
    ```

    Your own picks need no other table:

    ```python
    picks = tables.picks[["event_id", "network", "station", "phase_hint", "time"]]
    located = hypo.locate(picks, ex.inventory, ex.model)
    ```

    More in [Key concepts](../user-guide/basics.qmd#event-tables).
    """

    #: The names of the tables that were not read (empty, but not empty
    #: in the source).
    unread: frozenset[str] = frozenset()
    events = _Table()
    origins = _Table()
    picks = _Table()
    arrivals = _Table()
    amplitudes = _Table()
    focal_mechanisms = _Table()
    magnitudes = _Table()

    def __init__(
        self,
        events: pd.DataFrame | None = None,
        origins: pd.DataFrame | None = None,
        picks: pd.DataFrame | None = None,
        arrivals: pd.DataFrame | None = None,
        amplitudes: pd.DataFrame | None = None,
        focal_mechanisms: pd.DataFrame | None = None,
        magnitudes: pd.DataFrame | None = None,
    ):
        frames = {
            "events": events,
            "origins": origins,
            "picks": picks,
            "arrivals": arrivals,
            "amplitudes": amplitudes,
            "focal_mechanisms": focal_mechanisms,
            "magnitudes": magnitudes,
        }
        for name, df in _normalize(frames).items():
            self.__dict__[name] = df.copy(deep=False)

    @classmethod
    def _trusted(
        cls, frames: Mapping[str, pd.DataFrame], unread: Collection[str] = ()
    ) -> EventTables:
        """Tables from frames that already follow the schemas (no checks)."""
        out = cls.__new__(cls)
        for name in TABLES:
            df = frames.get(name)
            out.__dict__[name] = (
                empty_table(name) if df is None else df.copy(deep=False)
            )
        if unread:
            out.__dict__["unread"] = frozenset(unread)
        return out

    def __setattr__(self, name: str, value: object) -> NoReturn:
        raise _immutable(name)

    def __delattr__(self, name: str) -> NoReturn:
        raise _immutable(name)

    def replace(self, **tables: pd.DataFrame) -> EventTables:
        """
        New tables with some tables replaced, the others kept.

        The tables given are normalized as the constructor normalizes them
        (missing columns take their missing value, extra columns are
        dropped, dtypes are set, enumerations checked), and the links of
        all the tables are checked again, as by the constructor: an event
        that only the new rows name is added, rows and events that cannot
        be used are left out of every table with a warning (an event whose
        arrivals lost their origin, say). A row flagged ``preferred`` in a
        table given becomes its event's preferred one, unless an events table
        given with it names another. Otherwise the other tables are kept as
        they are (copies, as on every access), and so is `unread`: a
        source's objects of an unread table are still not in these
        tables.

        Parameters
        ----------
        **tables : pandas.DataFrame
            The new tables, by name: ``events``, ``origins``, ``picks``,
            ``arrivals``, ``amplitudes``, ``focal_mechanisms`` or
            ``magnitudes``. An empty DataFrame empties a table.

        Returns
        -------
        EventTables
            New tables; these stay as they were.

        Raises
        ------
        TypeError
            If a name is not that of a table, or a table is not a
            DataFrame.
        ValueError
            As the constructor raises it: a column that cannot take its
            schema dtype, an enumerated value that is not allowed, rows
            without an ``event_id``, more than one ``preferred`` row an event.
            And for an events table without all the events of the other tables:
            `select()` gives the tables of some events.

        Examples
        --------
        Edit a table with pandas, then make tables with it:

        ```python
        from seis import examples

        tables = examples.load().catalog
        picks = tables.picks
        picks.loc[picks["phase_hint"] == "S", "uncertainty"] = 0.05
        tables = tables.replace(picks=picks)

        cleared = tables.replace(picks=tables.picks.assign(polarity=""))
        ```
        """
        unknown = sorted(set(tables) - set(TABLES))
        if unknown:
            raise TypeError(
                f"replace() got names that are not tables: {unknown}; the "
                f"tables are {list(TABLES)}"
            )
        for name, df in tables.items():
            require_columns(df, (), name)  # (None would empty it)
        frames = {**self._stored(), **tables}
        kept = [name for name in TABLES if name not in tables]
        return EventTables._trusted(_normalize(frames, kept=kept), self.unread)

    def as_dict(self) -> dict[str, pd.DataFrame]:
        """The tables by name, each a fresh copy (as the attributes)."""
        return {name: getattr(self, name) for name in TABLES}

    def _stored(self) -> dict[str, pd.DataFrame]:
        """The frames held, without copies: for code that only reads them
        or hands them to `_trusted()`, which copies."""
        return {name: self.__dict__[name] for name in TABLES}

    def select(self, event_ids) -> EventTables:
        """
        The tables of some of the events.

        Parameters
        ----------
        event_ids : str or iterable of str
            The ``event_id`` of each event to keep (of ``events``).

        Returns
        -------
        EventTables
            New tables with the rows of every table that belong to these
            events, in the tables' order (not that of ``event_ids``).

        Raises
        ------
        ValueError
            For an id that is not an event of the tables.

        Examples
        --------
        ```python
        from seis import examples

        tables = examples.load().catalog
        deep = tables.origins.query("preferred and depth > 5000")["event_id"]
        tables.select(deep)
        ```
        """
        ids = [event_ids] if isinstance(event_ids, str) else list(event_ids)
        wanted = pd.Index(pd.unique(pd.array(ids, dtype="str")))
        unknown = wanted.difference(self.events["event_id"])
        if len(unknown):
            raise ValueError(
                f"{len(unknown)} event id(s) are not events of the tables: "
                + _listed(unknown)
            )
        frames = {
            name: df[df["event_id"].isin(wanted).to_numpy()].reset_index(drop=True)
            for name, df in self.as_dict().items()
        }
        return EventTables._trusted(frames, self.unread)

    def __repr__(self) -> str:
        counts = ", ".join(f"{k}={len(v)}" for k, v in self.as_dict().items())
        unread = f", unread={sorted(self.unread)}" if self.unread else ""
        return f"EventTables({counts}{unread})"


def _listed(ids) -> str:
    """The first five of ``ids``, then "..." if there are more."""
    return ", ".join(map(str, ids[:5])) + (" ..." if len(ids) > 5 else "")


def concat_tables(tables) -> EventTables:
    """
    Event tables of several catalogs or tables, one after the other.

    Parameters
    ----------
    tables : iterable
        Anything `to_tables()` reads, each, such as monthly files.

    Returns
    -------
    EventTables
        New tables with the rows of each table of every input, in order. A
        pick that two inputs hold is there twice: when joining the events
        of two associators, leave out the events of one that the other
        found too.

    Raises
    ------
    ValueError
        For an event id that appears in two inputs (select or rename the
        events first).

    Examples
    --------
    ```python
    from seis import core, examples

    tables = examples.load().catalog
    ids = tables.events["event_id"]
    both = core.concat_tables([tables.select(ids[:6]), tables.select(ids[6:])])
    len(both.events)  # 12
    ```
    """
    parts = [to_tables(t) for t in tables]
    ids = pd.Series(
        np.concatenate(
            [p.events["event_id"].to_numpy(dtype=object) for p in parts]
            or [np.array([], dtype=object)]
        )
    )
    repeated = ids[ids.duplicated()].unique()
    if len(repeated):
        raise ValueError(
            f"{len(repeated)} event id(s) appear in more than one input: "
            f"{_listed(repeated)}; select or rename those events first"
        )
    stored = [p._stored() for p in parts]
    frames = {}
    for name in TABLES:
        given = [df for p in stored if len(df := p[name])]
        frames[name] = (
            pd.concat(given, ignore_index=True) if given else empty_table(name)
        )
    unread = frozenset().union(*(p.unread for p in parts))
    return EventTables._trusted(frames, unread)


# ------------------------------------------------------------ normalization


def _column(kind: str, values, n: int, bad: dict | None = None, name: str = ""):
    """
    A column of ``kind`` from ``values`` (None: all missing). Out-of-range
    times raise, or with a ``bad`` dict become NaT, their mask stored under
    ``name``.
    """
    if kind == "str":
        if values is None:
            return pd.array([""] * n, dtype="str")
        # A binding's text output (pyarrow) is wrapped without a copy.
        s = pd.Series(_arrow_str(values), copy=False)
        if s.dtype != "str" or s.hasnans:
            s = s.astype(object).where(s.notna(), "").astype("str")
        return s.array
    if kind == "float":
        if values is None:
            return np.full(n, np.nan)
        return floats(values)
    if kind == "time":
        if values is None:
            return np.full(n, np.datetime64("NaT", "ns"))
        if bad is None:
            return to_datetime64(values)
        ns, out_of_range = _checked_ns(values)
        if out_of_range.any():
            bad[name] = out_of_range
        return ns.view("datetime64[ns]")
    if kind == "bool":
        if values is None:
            return np.zeros(n, dtype=bool)
        s = pd.Series(values, copy=False)
        # (bool("False") is True)
        if s.dtype.kind == "O" and any(isinstance(v, str) for v in s):
            raise ValueError("must be True or False, got text")
        if s.dtype.kind == "f":  # (an Arrow column's NaN is not its null)
            s = pd.Series(floats(s))
        if s.hasnans:  # (as objects: a column of numbers takes no False)
            s = s.astype(object).where(s.notna(), False)
        if (other := ~s.isin([False, True])).any():  # (0 and 1 are these)
            raise ValueError(f"must be True or False, got {s[other].iloc[0]}")
        return s.to_numpy(dtype=bool)
    if kind == "optional_bool":
        if values is None:
            return pd.array([pd.NA] * n, dtype="boolean")
        return pd.array(pd.Series(values, copy=False).astype(object), dtype="boolean")
    as_tuple = _comment_tuple if kind == "comments" else _object_tuple
    if values is None:
        return np.fromiter((() for _ in range(n)), dtype=object, count=n)
    return np.fromiter((as_tuple(v) for v in values), dtype=object, count=n)


def _arrow_str(values):
    """A pyarrow string array as a pandas ``str`` array (no copy), else as is."""
    if hasattr(values, "__arrow_c_array__") and not isinstance(
        values, pd.Series | pd.Index | pd.api.extensions.ExtensionArray | np.ndarray
    ):
        import pyarrow as pa

        if pa.types.is_string(values.type) or pa.types.is_large_string(values.type):
            return pd.array(values, dtype="str")
    return values


def _object_tuple(value) -> tuple:
    if value is None or (isinstance(value, float) and value != value):
        return ()
    return tuple(value) if isinstance(value, list | tuple) else (value,)


def _comment_tuple(value) -> tuple:
    if isinstance(value, str):
        return (value,) if value else ()
    if value is None or (isinstance(value, float) and value != value):
        return ()
    return tuple(str(v) for v in value)


def conform(
    df: pd.DataFrame | None, name: str, *, _bad: dict | None = None, _given: str = ""
):
    """
    ``df`` with exactly the columns of table ``name``, in schema order and
    with schema dtypes; missing columns are filled with missing values and
    extra columns dropped. Enumerated text columns must hold allowed values,
    and codes and ids must be text (`seis.core._checks.code_text()`);
    times outside the ``datetime64[ns]`` range raise ``ValueError``, which names
    the table (``_given``: that whose columns these are).
    """
    schema, given = SCHEMAS[name], _given or name
    if df is None:
        return empty_table(name)
    n = len(df)
    cols = {}
    for col, kind in schema.items():
        values = df[col] if col in df.columns else None
        if values is not None and isinstance(values, pd.Series):
            values = values.reset_index(drop=True)
        if values is not None and (col in _CODES or col.endswith("_id")):
            values = code_text(values, f"{given}.{col}")
        try:
            cols[col] = _column(kind, values, n, _bad, col)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{given}.{col}: {e}") from e
        if kind == "objects" and values is not None and n:
            cls = OBJECT_CLASSES[col]
            wrong = {type(x).__name__ for v in cols[col] for x in v} - {cls}
            if wrong:
                raise ValueError(f"{given}.{col} holds {sorted(wrong)}, not {cls}")
        allowed = ENUMS.get(col)
        if allowed is not None and values is not None and n:
            bad = sorted(
                set(pd.unique(np.asarray(cols[col], dtype=object)))
                - set(allowed)
                - {""}
            )
            if bad:
                raise ValueError(
                    f"{given}.{col} has values {bad} not in {list(allowed)}"
                )
    return pd.DataFrame(cols)


def _fill_ids(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if "resource_id" not in df.columns:
        return df
    missing = df["resource_id"].to_numpy(dtype=object) == ""
    if missing.any():
        df = df.copy()
        ids = df["resource_id"].to_numpy(dtype=object)
        ids[missing] = new_ids("tables", name.rstrip("s"), int(missing.sum()))
        df["resource_id"] = pd.array(ids, dtype="str")
    return df


def _derive_from_summary(frames: dict) -> dict:
    """
    Origins and magnitudes from an obsplus ``events_to_df`` style events
    table (``time``, ``latitude``, ``longitude``, ``depth``, ``magnitude``
    columns) when no origins (magnitudes) table is given: an origin for each
    event with a time or a coordinate.
    """
    ev = frames.get("events")
    if ev is None or "event_id" not in ev.columns:
        return frames
    frames = dict(frames)
    ids = id_strings(ev["event_id"]).reset_index(drop=True)
    where = [c for c in ("time", "latitude", "longitude") if c in ev.columns]
    if frames.get("origins") is None and where:
        known = ev[where].notna().any(axis=1).to_numpy()
        origin_ids = "smi:local/seis/tables/origin/" + ids
        rename = {"vertical_uncertainty": "depth_uncertainty"}
        cols = [c for c in ev.columns if c in SCHEMAS["origins"] or c in rename]
        origins = ev.loc[known, cols].rename(columns=rename).reset_index(drop=True)
        origins = origins.drop(columns=["resource_id", "preferred"], errors="ignore")
        origins["event_id"] = ids[known].to_numpy()
        origins["resource_id"] = origin_ids[known].to_numpy()
        frames["origins"] = origins
        ev = ev.copy()
        ev["preferred_origin_id"] = origin_ids.where(known, "").to_numpy()
    mag = np.empty(0)
    if frames.get("magnitudes") is None and "magnitude" in ev.columns:
        mag = floats(ev["magnitude"], "events.magnitude")  # (text of a CSV file too)
    if (has := ~np.isnan(mag)).any():
        mags = pd.DataFrame(
            {
                "event_id": ids[has].to_numpy(),
                "resource_id": (
                    "smi:local/seis/tables/magnitude/" + ids[has]
                ).to_numpy(),
                "magnitude": mag[has],
                "magnitude_type": (
                    ev["magnitude_type"].to_numpy()[has]
                    if "magnitude_type" in ev
                    else ""
                ),
            }
        )
        frames["magnitudes"] = mags
        ev = ev.copy()
        pref = np.full(len(ev), "", dtype=object)
        pref[has] = mags["resource_id"].to_numpy()
        ev["preferred_magnitude_id"] = pref
    frames["events"] = ev
    return frames


def _normalize(
    frames: Mapping[str, pd.DataFrame | None],
    kept: Collection[str] = (),
    unread: Collection[str] = (),
) -> dict[str, pd.DataFrame]:
    """The tables of ``frames`` normalized and their links checked; those
    named in ``kept`` already follow the schemas (`EventTables.replace()`)
    and are not conformed again. Those in ``unread`` only name their events."""
    ids = {
        name: pd.DataFrame({"event_id": code_text(df["event_id"], f"{name}.event_id")})
        for name in unread
        if (df := frames.get(name)) is not None and "event_id" in df
    }
    alone = {name for name, df in frames.items() if df is not None} == {"events"}
    frames = {name: df for name, df in frames.items() if name not in unread}
    given = {n: df for n, df in frames.items() if df is not None and n not in kept}
    for name, df in given.items():
        require_columns(df, (), name, _known_columns(name))
        # (arrivals take the event of their origin)
        if len(df) and name != "arrivals" and not alone:
            require_columns(df, ("event_id",), name)
    if alone and "event_id" not in (events := given["events"]):
        numbers = [str(row) for row in range(len(events))]
        frames = {"events": events.assign(event_id=numbers)}
    # The table that has the coordinates.
    places = "events" if frames.get("origins") is None else "origins"
    frames = _derive_from_summary(dict(frames))
    out, bad = {}, {}
    for name in TABLES:
        bad[name] = {}
        if name in kept:
            out[name] = frames[name]
            continue
        table = places if name == "origins" else name
        df = conform(frames.get(name), name, _bad=bad[name], _given=table)
        out[name] = _fill_ids(df, name)
    arrivals = out["arrivals"]
    # Arrivals take the event of their origin when they do not name one.
    if len(arrivals) and (arrivals["event_id"] == "").any():
        out["arrivals"] = _fill_arrival_events(arrivals, [out["origins"]])
    if places not in kept:
        check_latitudes(out["origins"], places, ["event_id"])
    # (First, so an event whose rows are all left out stays an event.)
    out["events"] = _add_missing_events(out | ids, kept)
    out["events"] = _prefer_flagged(
        out, [name for name in PREFERRED if name not in kept], "events" in kept
    )
    out = _finish(out, bad)
    for name, column in PREFERRED.items():
        out[name] = _set_preferred(out[name], out["events"], column)
    plain = {n: df for n, df in given.items() if not _is_own(df, n)}
    _warn_unknown_columns(plain)
    if places in plain:
        warn_km(out["origins"]["depth"].to_numpy(), f"{places}.depth")
    return out


def _is_own(df: pd.DataFrame, name: str) -> bool:
    """Whether seis made the table ``name``: it has every column then (a picker's
    has no ``event_id``), and a user's table does not."""
    return SCHEMAS[name].keys() - {"event_id"} <= set(df.columns)


def _known_columns(name: str) -> tuple[str, ...]:
    """The columns that a user's table ``name`` may have."""
    return (*SCHEMAS[name], *MORE_COLUMNS.get(name, ()))


def _warn_unknown_columns(plain: Mapping[str, pd.DataFrame]) -> None:
    """One warning of the columns of a user's tables that the tables don't have."""
    found = []
    for name, df in plain.items():
        known = _known_columns(name)
        if len(df) and (unknown := [str(c) for c in df.columns if c not in known]):
            found.append(
                f"{name}: columns {unknown} are not columns of this table and are "
                "left out"
            )
    if found:
        _warn.warn(DataSkippedWarning, "; ".join(found))


def _fill_arrival_events(arrivals: pd.DataFrame, origin_frames: list) -> pd.DataFrame:
    """
    Arrivals with a blank ``event_id`` take their origin's event, looked up
    in the origin frames in order. An origin id that several events use is
    ambiguous and raises ``ValueError`` naming them.
    """
    ids = arrivals["event_id"].to_numpy(dtype=object).copy()
    blank = ids == ""
    wanted = arrivals["origin_id"].to_numpy(dtype=object)[blank]
    found = np.full(len(wanted), "", dtype=object)
    for origins in origin_frames:
        pairs = origins[["resource_id", "event_id"]].drop_duplicates()
        # Only the origins still looked for; ids other events repeat are fine.
        pairs = pairs[isin(pairs["resource_id"], wanted[found == ""])]
        shared = pairs[pairs["resource_id"].duplicated(keep=False)]
        if len(shared):
            raise ValueError(
                "arrivals without an event_id name origins that several events "
                f"share; give their event_id. Events: "
                f"{sorted(set(shared['event_id']))[:5]}"
            )
        index = pd.Index(pairs["resource_id"].to_numpy(dtype=object))
        pos = index.get_indexer(wanted)
        take = (found == "") & (pos >= 0)
        found[take] = pairs["event_id"].to_numpy(dtype=object)[pos[take]]
    ids[blank] = found
    arrivals = arrivals.copy()
    arrivals["event_id"] = pd.array(ids, dtype="str")
    return arrivals


#: Tables whose resource ids other rows refer to; an id must name one row
#: per event (the first is kept).
_REFERENCED = ("origins", "picks", "focal_mechanisms", "magnitudes")


def _finish(frames: dict, bad: dict, arrival_origins: np.ndarray | None = None) -> dict:
    """
    ``frames`` without the rows, and events, that cannot be used, with one
    warning of each kind:

    - a resource id repeated within an event's origins, picks, focal
      mechanisms or magnitudes (references to it would be ambiguous): the
      first row is kept, the others are left out
      (`DataSkippedWarning`, naming event, table and id);
    - arrivals of an origin that is not the event's (tables input only):
      the event is left out (`EventSkippedWarning`);
    - a time outside the ``datetime64[ns]`` range, which is missing
      (`AdjustedWarning`): ``bad`` maps table names to {column: mask of the
      rows}.

    ``arrival_origins`` (from the object reader) is the origins-table row
    of each arrival, so that the arrivals of a repeated origin leave with
    it; without it an arrival belongs to the kept origin of its id.

    Rows without an event id, and event ids repeated in the events table,
    raise ``ValueError``: they leave no event to skip. Ids may repeat
    across events (``cat + cat.copy()``, picks shared by events).
    """
    for name in TABLES:
        if (frames[name]["event_id"] == "").any():
            raise ValueError(f"{name} has rows without an event_id")
    events = frames["events"]["event_id"]
    if events.duplicated().any():
        dup = events[events.duplicated()].iloc[:5].tolist()
        raise ValueError(f"events has repeated event ids, e.g. {dup}")
    keep, repeats, out_of_range = {}, [], []
    for name in _REFERENCED:
        df = frames[name]
        again = pd.Series(keys(df, "event_id", "resource_id")).duplicated().to_numpy()
        if again.any():
            keep[name] = ~again
            repeats += _named(name, df[again])
    for name, masks in bad.items():
        for mask in masks.values():
            out_of_range += _named(name, frames[name].iloc[np.flatnonzero(mask)])
    arrivals = frames["arrivals"]
    if arrival_origins is not None and "origins" in keep:
        keep["arrivals"] = keep["origins"][arrival_origins]
    known = set(keys(frames["origins"], "event_id", "resource_id"))
    alien = ~isin(keys(arrivals, "event_id", "origin_id"), known)
    gone = arrivals["event_id"][alien].tolist()
    _warn.warn_events(
        DataSkippedWarning,
        "repeat a resource id within their event; the first of each is kept, "
        "the others are left out of the tables",
        repeats,
        noun="object(s)",
    )
    _warn.warn_events(
        AdjustedWarning,
        "have times outside 1677 to 2262, which count as missing",
        out_of_range,
        noun="object(s)",
    )
    _warn.warn_events(
        EventSkippedWarning,
        "are left out of the tables (arrivals of an origin that is not the event's)",
        gone,
    )
    for name, kept in keep.items():
        frames = {**frames, name: frames[name][kept].reset_index(drop=True)}
    if gone:
        frames = {
            name: df[~isin(df["event_id"], gone)].reset_index(drop=True)
            for name, df in frames.items()
        }
    return frames


def _named(table: str, rows: pd.DataFrame) -> list[str]:
    """``<table> <resource id> (event <event id>)`` of each row."""
    if table == "events":
        return ("events " + rows["event_id"]).tolist()
    return (
        table + " " + rows["resource_id"] + " (event " + rows["event_id"] + ")"
    ).tolist()


def _check_new_links(tables: EventTables, new: dict) -> None:
    """
    New result rows must keep the links of ``tables`` valid: their ids are
    new within their events, and new arrivals belong to origins of their
    own event (``ValueError`` otherwise: results are a program's, so a
    mistake there is a bug, not bad data).
    """
    for name in _REFERENCED:
        df = new.get(name)
        if df is not None and len(df):
            _check_new_ids(name, df, getattr(tables, name))
    arrivals = new.get("arrivals")
    if arrivals is not None and len(arrivals):
        known = set(keys(tables.origins, "event_id", "resource_id"))
        if "origins" in new:
            known.update(keys(new["origins"], "event_id", "resource_id"))
        alien = ~isin(keys(arrivals, "event_id", "origin_id"), known)
        if alien.any():
            rows = arrivals[alien]
            raise ValueError(
                "new arrivals reference origins that are not origins of their "
                f"event: origins {pd.unique(rows['origin_id'])[:5].tolist()} in "
                f"events {pd.unique(rows['event_id'])[:5].tolist()}"
            )


def _check_new_ids(name: str, df: pd.DataFrame, existing: pd.DataFrame) -> None:
    """New ``name`` rows ``df`` repeat no id of ``existing`` (with
    ``event_id`` and ``resource_id``) within an event, nor one another's
    (``ValueError``)."""
    k = keys(df, "event_id", "resource_id")
    taken = set(keys(existing, "event_id", "resource_id"))
    dup = pd.Series(k).duplicated().to_numpy() | isin(k, taken)
    if dup.any():
        raise ValueError(
            f"new {name} repeat resource ids within their events: "
            f"{pd.unique(df.loc[dup, 'resource_id'])[:5].tolist()}"
        )


def _check_unread(source, tables: EventTables, new: dict) -> None:
    """
    New rows of tables that ``tables`` did not read
    (`EventTables.unread`) checked against the source's objects, as
    `_check_new_links()` checks them against read tables: only the
    events that get such rows are read, with the ids the tables would
    have given their objects. A tables source has no objects, and its
    output (built from ``tables``) none of the unread rows to repeat.
    """
    names = [n for n in sorted(tables.unread) if n in new and len(new[n])]
    if not names or object_kind(source) == "tables":
        return
    events = events_of(source)
    event_ids = _objects.event_keys(events)
    wanted = set().union(*(set(new[n]["event_id"]) for n in names))
    at = [i for i, e in enumerate(event_ids) if e in wanted]
    read = _objects.pick_columns([events[i] for i in at], [event_ids[i] for i in at])
    for name in names:
        ids = {c: read[name][c] for c in ("event_id", "resource_id")}
        _check_new_ids(name, new[name], pd.DataFrame(ids, dtype=object))


def _add_missing_events(out: dict, kept: Collection[str]) -> pd.DataFrame:
    """The events table with the events that only other tables name.
    ``ValueError`` for one given that leaves out events of the ``kept`` tables."""
    events = out["events"]
    known = {*events["event_id"], ""}  # (rows without an event raise later)
    ids = {
        name: pd.unique(out[name]["event_id"].to_numpy(dtype=object))
        for name in TABLES[1:]
    }
    held = set().union(*(ids[name] for name in ids if name in kept))
    if "events" not in kept and (lost := held - known):
        raise ValueError(
            f"events: must hold the {len(held)} events of the other tables, got "
            f"{len(held) - len(lost)} of them (tables.select(event_ids) gives the "
            "tables of some events)"
        )
    extra = [
        e for e in dict.fromkeys(np.concatenate([*ids.values()])) if e not in known
    ]
    if not extra:
        return events
    return pd.concat(
        [events, conform(pd.DataFrame({"event_id": extra}), "events")],
        ignore_index=True,
    )


def _prefer_flagged(frames: dict, given: list[str], override: bool) -> pd.DataFrame:
    """
    The events table with the preferred ids that the ``preferred`` flags of the
    ``given`` tables name: of events whose id names no row of their own, or with
    ``override`` (the user gave no events table) of all. ``ValueError`` for more
    than one flagged object an event.
    """
    events = frames["events"]
    for name in given:
        column, df = PREFERRED[name], frames[name]
        flagged = df[df["preferred"].to_numpy() & (df["event_id"] != "").to_numpy()]
        if flagged.empty:
            continue
        # (A row given twice is one object: _finish() leaves the repeat out.)
        flagged = flagged.drop_duplicates(["event_id", "resource_id"])
        twice = flagged["event_id"].duplicated(keep=False)
        if twice.any():
            event = flagged["event_id"][twice].iloc[0]
            n = int((flagged["event_id"] == event).sum())
            raise ValueError(
                f"{name}.preferred: must be True in at most one row an event, got {n} "
                f"for {event!r}"
            )
        chosen = flagged.set_index("event_id")["resource_id"]
        new = events["event_id"].map(chosen)
        change = new.notna().to_numpy()
        if not override:
            own = set(keys(df, "event_id", "resource_id"))
            change = change & ~isin(keys(events, "event_id", column), own)
        if change.any():
            events = events.copy()
            events[column] = events[column].mask(change, new).astype("str")
    return events


def _set_preferred(df: pd.DataFrame, events: pd.DataFrame, column: str) -> pd.DataFrame:
    # An event's preferred id selects only that event's own rows.
    chosen = events[events[column] != ""]
    own = keys(chosen, "event_id", column)
    flags = isin(keys(df, "event_id", "resource_id"), own)
    if not np.array_equal(flags, df["preferred"].to_numpy()):
        df = df.copy()
        df["preferred"] = flags
    return df


# --------------------------------------------------------------- conversion


#: The columns that a table of picks needs to be a catalog by itself.
_PICKS = ("event_id", "station", "phase_hint", "time")


def object_kind(obj) -> str:
    """``"obspy"``, ``"pydantic"`` or ``"tables"``: the kind of an input, which its
    results have too; ``TypeError`` for anything `to_tables()` does not read."""
    if is_obspy(obj, "Catalog", "Event"):
        return "obspy"
    if is_pydantic(obj, "Catalog", "Event"):
        return "pydantic"
    if is_path(obj) or isinstance(obj, EventTables | pd.DataFrame | Mapping):
        return "tables"
    raise TypeError(
        "catalog: must be a path, an ObsPy or pydantic Catalog or Event, EventTables, "
        f"a DataFrame or a mapping of them, got {type(obj).__name__}"
    )


def events_of(obj) -> list:
    """The events of an ObsPy or pydantic catalog, or ``[obj]`` for one event."""
    return [obj] if is_event(obj) else list(obj.events)


#: The tables that ``to_tables(..., read_picks=False)`` leaves empty.
PICK_TABLES = ("picks", "arrivals", "amplitudes")


def to_tables(obj, *, read_picks: bool = True) -> EventTables:
    """
    Event tables of a file, of an ObsPy or pydantic catalog, or of your own tables.

    Events that repeat an event id get unique ids in the tables (``x#2``);
    other ids may repeat across events. Objects without an id get one. A time
    outside 1677 to 2262 counts as missing, with an
    `seis.warnings.AdjustedWarning` that names the objects. Objects that repeat
    an id within an event are left out, with a
    `seis.warnings.DataSkippedWarning`.

    Parameters
    ----------
    obj : path, Catalog, Event, EventTables, pandas.DataFrame or Mapping
        A file, read by `seis.io.read_events()`; an ObsPy or pydantic catalog or
        event; `EventTables`, returned as they are; or tables of your own, which
        `EventTables` checks. A DataFrame with a column ``station`` is one of
        picks, and needs ``event_id``, ``station``, ``phase_hint`` and ``time``. Any
        other is one of events, a row for each: ``time``, ``latitude``,
        ``longitude``, ``depth``, ``magnitude``, or some of them, and ``event_id``,
        without which they are numbered from ``"0"``. Several tables go by their
        names: ``{"events": obsplus.events_to_df(cat), "picks":
        obsplus.picks_to_df(cat)}``.
    read_picks : bool, default True
        False is for programs that read no picks (e.g. ones that take their
        data from differential time tables): the tables ``picks``,
        ``arrivals`` and ``amplitudes`` are left empty, unread (and so
        unchecked), which saves most of the time on catalogs with picks.
        The events that they name are kept. Everything else is read and checked
        as usual, and the partial tables work with `to_catalog()` and
        `to_pydantic()` (events without picks). A file and `EventTables` have
        them all the same.

    Returns
    -------
    EventTables
        The tables of ``obj``.

    Raises
    ------
    TypeError
        If ``obj`` is none of the accepted kinds, or a mapping names unknown
        tables.
    ValueError
        If a table lacks a column, or has one under another name (``lat``).
    """
    if object_kind(obj) != "tables":
        return _read(obj, read_picks=read_picks)
    if is_path(obj):
        from seis.io import read_events  # (which imports this module)

        return read_events(obj)
    if isinstance(obj, EventTables):
        return obj
    if isinstance(obj, pd.DataFrame):
        obj = _by_name(obj)
    if unknown := sorted(set(obj) - set(TABLES)):
        raise TypeError(f"unknown tables {unknown}; known: {list(TABLES)}")
    unread = () if read_picks else PICK_TABLES
    return EventTables._trusted(_normalize(obj, unread=unread), unread)


def _by_name(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """A DataFrame that is a catalog by itself under the name of its table: picks
    if it has a column ``station``, else events."""
    require_columns(table, (), "picks", ("station",))
    name = "picks" if "station" in table else "events"
    known = _known_columns(name)
    require_columns(table, _PICKS if name == "picks" else (), name, known)
    # (the user is told, also if seis made it)
    _warn_unknown_columns({name: table})
    return {name: table.filter(known)}


def _read(obj, brief: bool = False, read_picks: bool = True) -> EventTables:
    """`to_tables()` of objects (``brief``: see ``_objects.read_events``)."""
    with _objects.paused_gc():  # many lists over a large heap of objects
        columns = _objects.read_events(events_of(obj), brief, read_picks)
        return tables_of_columns(columns, read_picks)


def tables_of_columns(columns: dict, read_picks: bool = True) -> EventTables:
    """The tables of the columns of ``_objects.read_events()`` (or columns
    read as it reads them; changed)."""
    bad = {n: cols.pop(_objects.OUT_OF_RANGE, {}) for n, cols in columns.items()}
    arrival_origins = columns["arrivals"].pop(_objects.ORIGIN_ROW)
    frames = {n: _frame(cols, n) for n, cols in columns.items()}
    unread = () if read_picks else PICK_TABLES
    return EventTables._trusted(_finish(frames, bad, arrival_origins), unread)


def _frame(columns: dict, name: str) -> pd.DataFrame:
    """A table from reader columns (already of the right kinds)."""
    import pyarrow as pa

    schema = SCHEMAS[name]
    out = {}
    for col, kind in schema.items():
        v = columns[col]
        if kind == "str":  # (through pyarrow: twice as fast as from the list)
            out[col] = pd.array(pa.array(v, pa.large_string()), dtype="str")
        elif kind == "optional_bool":
            out[col] = pd.array(v, dtype="boolean")
        else:
            out[col] = v
    return pd.DataFrame(out)


def to_catalog(obj):
    """
    An ObsPy catalog of any catalog input.

    The catalog is yours to change: it shares nothing with ``obj``. Tables made
    from it hold what it was then; `to_tables()` of the changed catalog gives
    new ones. For large catalogs use event tables, which are smaller and faster.

    The result holds every field ObsPy holds and is made without validation.
    Event tables are built into objects: only what the tables hold is
    built (see the module docstring).

    Parameters
    ----------
    obj : path, Catalog, Event, EventTables, pandas.DataFrame or Mapping
        Anything `to_tables()` accepts.

    Returns
    -------
    obspy.Catalog or obspy.core.event.Event
        An ObsPy ``Catalog`` (an ``Event`` for one Event).

    Examples
    --------
    ```python
    from seis import core, examples

    cat = core.to_catalog(examples.load().catalog)
    cat[0].picks[0].time += 0.05
    cat.write("catalog.xml", format="QUAKEML")
    ```
    """
    return _converted(obj, "obspy")


def to_pydantic(obj):
    """
    A pydantic catalog of any catalog input.

    Its classes are seis's, with the names and fields of obsplus's (of an
    obsplus catalog they stay obsplus's). It is made without validation.
    Use it, not obsplus's ``Catalog.model_validate(obspy_catalog)``, to
    make a pydantic catalog of an ObsPy one: obsplus's validators write into
    the ObsPy input (``seed_string`` onto every ``WaveformStreamID``, with
    ObsPy's ``Setting attribute "seed_string"`` warning) and reject valid
    QuakeML (None location codes, objects without ids). The result shares
    nothing with an ObsPy input; of a pydantic input it is a shallow copy
    as `output_results()` makes it. Event tables are built into
    objects: only what the tables hold is built (see the module
    docstring).

    Parameters
    ----------
    obj : path, Catalog, Event, EventTables, pandas.DataFrame or Mapping
        Anything `to_tables()` accepts.

    Returns
    -------
    pydantic Catalog or Event
        A pydantic ``Catalog`` (an ``Event`` for one Event).

    Raises
    ------
    ValueError
        If ``obj`` is one Event with an origin without a time.

    Warns
    -----
    EventSkippedWarning
        Events with an origin without a time are left out, with one warning.
    """
    return _converted(obj, "pydantic")


def _converted(obj, kind: str):
    """`to_catalog()` or `to_pydantic()` (``kind``) of ``obj``."""
    if object_kind(obj) == "tables":
        return _objects.build_catalog(to_tables(obj), kind)
    return _output(obj, EventTables._trusted({}), {}, kind)


# ----------------------------------------------------------------- results


def new_ids(program: str, kind: str, n: int) -> list[str]:
    """``n`` new resource ids ``smi:local/seis/<program>/<kind>/<uuid>``."""
    return _objects.new_ids(f"{program}/{kind}", n)


def new_rows(table: str, program: str, **columns) -> pd.DataFrame:
    """
    New rows of ``table`` made by ``program``: the given columns (arrays or
    scalars), new resource ids where none are given, ``method_id``
    ``smi:local/seis/method/<program>`` (tables with a method),
    ``preferred`` True (origins, focal mechanisms and magnitudes, which
    become their events' preferred ones when attached), author
    ``seis/<program>``, the seis version and the current creation time;
    everything else missing.

    A ``comments`` or ``objects`` column (e.g. ``moment_tensor``) takes one
    cell per row as a list, array or Series (a cell is a text or tuple of
    texts, or a tuple of objects); a tuple, text or single object is one
    cell for every row.

    Rows of ``"events"`` add comments and station magnitudes to existing
    events and take only ``event_id``, ``comments`` and
    ``station_magnitudes`` (see `new_station_magnitudes()`).
    """
    schema = SCHEMAS[table]
    allowed = _EVENT_RESULT_COLUMNS if table == "events" else set(schema)
    unknown = sorted(set(columns) - allowed)
    if unknown:
        raise ValueError(f"new {table} rows take no columns {unknown}")
    per_row = {k: _per_row(schema[k], v) for k, v in columns.items()}
    lengths = {len(v) for k, v in columns.items() if per_row[k]}
    if len(lengths) > 1:
        raise ValueError(
            f"columns of new {table} have different lengths {sorted(lengths)}"
        )
    n = lengths.pop() if lengths else 1
    data = {k: (_arrow_str(v) if per_row[k] else [v] * n) for k, v in columns.items()}
    if table == "events":
        return pd.DataFrame(data)
    if "resource_id" in schema and "resource_id" not in data:
        data["resource_id"] = new_ids(program, table.rstrip("s"), n)
    if "method_id" in schema and "method_id" not in data:
        data["method_id"] = [f"smi:local/seis/method/{program}"] * n
    if table in PREFERRED and "preferred" not in data:
        data["preferred"] = [True] * n
    _stamp(data, program, n)
    return conform(pd.DataFrame(data), table)


#: The further columns of `new_station_magnitudes()`, beyond those of a
#: magnitudes row.
_STATION_MAGNITUDE_COLUMNS = (
    "amplitude_id",
    "network",
    "station",
    "location",
    "channel",
    "waveform_resource_uri",
)


def new_station_magnitudes(program: str, **columns) -> pd.DataFrame:
    """
    New station magnitudes made by ``program``, as rows of the ``"events"``
    results of `output_results()`: one row per event, its ``event_id`` and
    a ``station_magnitudes`` cell (a tuple of pydantic
    ``StationMagnitude``), which are appended to the event's station
    magnitudes.

    The columns (arrays or scalars, one value per station magnitude) are
    those of a new magnitudes row (`new_rows()`: ``event_id``,
    ``resource_id``, ``magnitude`` and its errors, ``origin_id``,
    ``method_id``, ``comments``, ...), with ``station_magnitude_type`` for
    ``magnitude_type``, plus ``amplitude_id`` and the waveform id
    (``network``, ``station``, ``location``, ``channel``,
    ``waveform_resource_uri``). Give the ``resource_id`` (e.g. from
    `new_ids()`) to refer to the station magnitudes in
    `magnitude_contributions()`.
    """
    columns = dict(columns)
    extra = {c: columns.pop(c, "") for c in _STATION_MAGNITUDE_COLUMNS}
    if "magnitude_type" in columns:
        raise ValueError("station magnitudes take station_magnitude_type")
    kind = columns.pop("station_magnitude_type", "")
    rows = new_rows("magnitudes", program, magnitude_type=kind, **columns)
    rows = rows.assign(**{c: _text(v, len(rows)) for c, v in extra.items()})
    objs = _objects.build_station_magnitudes(rows, _objects.kit("pydantic"))
    by_event = _objects.group(objs, rows["event_id"].tolist())
    return pd.DataFrame(
        {
            "event_id": list(by_event),
            "station_magnitudes": [tuple(v) for v in by_event.values()],
        }
    )


def _text(values, n: int) -> list:
    """``n`` texts from text ``values`` or one text for every row."""
    if isinstance(values, str):
        return [values] * n
    return ["" if v is None else str(v) for v in values]


def magnitude_contributions(station_magnitude_id, weight=None, residual=None) -> tuple:
    """
    One magnitude's ``station_magnitude_contributions`` cell (a
    magnitudes column of `new_rows()`): a tuple of pydantic
    ``StationMagnitudeContribution``, one per id of
    ``station_magnitude_id``, with its ``weight`` and ``residual`` (arrays
    as long, NaN or None for none).
    """
    k = _objects.kit("pydantic")
    ids = [str(i) for i in station_magnitude_id]

    def values(v):
        if v is None:
            return [None] * len(ids)
        out = np.asarray(v, dtype=np.float64)
        if out.shape != (len(ids),):
            raise ValueError("weight and residual need one value per station magnitude")
        return [None if np.isnan(x) else float(x) for x in out]

    return tuple(
        k.new(
            "StationMagnitudeContribution",
            station_magnitude_id=k.rid(i),
            weight=w,
            residual=r,
        )
        for i, w, r in zip(ids, values(weight), values(residual), strict=True)
    )


def _stamp(data: dict, program: str, n: int) -> None:
    """Author ``seis/<program>``, the seis version and the current
    creation time for ``n`` new rows, where ``data`` has none."""
    data.setdefault("author", [f"seis/{program}"] * n)
    data.setdefault("version", [seis.__version__] * n)
    data.setdefault(
        "creation_time",
        np.full(n, np.datetime64(_dt.datetime.now(_dt.UTC).replace(tzinfo=None), "ns")),
    )


def _ids_of(df: pd.DataFrame, program: str, kind: str) -> np.ndarray:
    """The resource ids of ``df``, new ones of ``program`` where empty."""
    ids = df["resource_id"].to_numpy(dtype=object).copy()
    missing = ids == ""
    ids[missing] = new_ids(program, kind, int(missing.sum()))
    return ids


def _unique(ids: list[str]) -> list[str]:
    """``ids`` with ``#2``, ``#3`` ... appended to repeats."""
    seen: dict[str, int] = {}
    out = []
    for x in ids:
        seen[x] = seen.get(x, 0) + 1
        out.append(x if seen[x] == 1 else f"{x}#{seen[x]}")
    return out


def new_events(
    program: str,
    origins: pd.DataFrame,
    picks: pd.DataFrame | None = None,
    *,
    arrival_origin=(),
    arrival_pick=(),
    **arrival_columns,
) -> EventTables:
    """
    Event tables of new events made by ``program`` (e.g. by an associator
    or a detector), one per row of ``origins`` (new rows, e.g. from
    `new_rows()`, without event ids), which becomes the event's
    preferred origin. Each event gets ``program``'s author, version and
    creation time, and the id ``smi:local/seis/<program>/event/<digest>``:
    16 hex digits of the digest of its picks that `stream_ids()` reads
    (their times, codes and phase hints, not their resource ids), so the
    same picks give the same ids on every run (``#2``, ``#3`` ... after a
    repeat, e.g. of events without picks).

    ``picks`` (a picks table, e.g. ``to_tables(...).picks``; its event ids
    are not read) are linked to the events by arrivals, one per row of
    ``arrival_origin`` (the origin row) and ``arrival_pick`` (the pick
    row), with the further ``arrival_columns`` of `new_rows()` (e.g.
    ``phase``, ``time_residual``). Each event gets a copy of each of its
    picks, which keeps the pick's resource id (picks without one get a new
    one, the same in every event). Combine with `attach()`, or convert
    with `to_catalog()` or `to_pydantic()`, for the output.
    """
    if "event_id" in origins.columns and (origins["event_id"].fillna("") != "").any():
        raise ValueError("new events take origins without event ids")
    n = len(origins)
    o = np.asarray(arrival_origin, dtype=np.int64)
    p = np.asarray(arrival_pick, dtype=np.int64)
    if o.shape != p.shape or o.ndim != 1:
        raise ValueError("arrival_origin and arrival_pick must be 1-D of one length")
    picks = conform(picks, "picks")
    if len(o) and not (
        o.min() >= 0 and o.max() < n and p.min() >= 0 and p.max() < len(picks)
    ):
        raise ValueError(
            "arrival_origin and arrival_pick must be rows of origins and picks"
        )
    pick_ids = _ids_of(picks, program, "pick")
    linked = pd.DataFrame({"o": o, "p": p}).drop_duplicates()
    rows = picks.iloc[linked["p"].to_numpy()].reset_index(drop=True)
    # The digest of the picks each event keeps: EventTables keeps the first
    # of picks with one resource id in an event (and warns).
    first = pd.DataFrame({"o": linked["o"], "id": pick_ids[linked["p"].to_numpy()]})
    kept = ~first.duplicated().to_numpy()
    digests = _pick_digests(rows[kept], linked["o"].to_numpy()[kept], n)
    event_ids = _unique([f"smi:local/seis/{program}/event/{d.hex()}" for d in digests])
    origins = conform(origins.assign(event_id=event_ids), "origins")
    origins["resource_id"] = _ids_of(origins, program, "origin")
    events = {
        "event_id": event_ids,
        "source_id": event_ids,
        "preferred_origin_id": origins["resource_id"].to_numpy(),
    }
    _stamp(events, program, n)
    rows = rows.assign(
        event_id=np.asarray(event_ids, dtype=object)[linked["o"].to_numpy()],
        resource_id=pick_ids[linked["p"].to_numpy()],
    )
    arrivals = new_rows(
        "arrivals",
        program,
        event_id=np.asarray(event_ids, dtype=object)[o],
        origin_id=origins["resource_id"].to_numpy()[o],
        pick_id=pick_ids[p],
        **arrival_columns,
    )
    return EventTables(
        events=pd.DataFrame(events), origins=origins, picks=rows, arrivals=arrivals
    )


def _per_row(kind: str, value) -> bool:
    """Whether ``value`` holds one value per row (else one for every row)."""
    if kind in ("comments", "objects"):
        # Cells are tuples (or texts, or models): only these hold rows.
        return isinstance(value, list | np.ndarray | pd.Series | pd.Index)
    return np.ndim(value) == 1


#: The columns of events results, which add comments and station
#: magnitudes to existing events.
_EVENT_RESULT_COLUMNS = {"event_id", "comments", "station_magnitudes"}


def _normalize_results(results: Mapping[str, pd.DataFrame], tables) -> dict:
    """
    Result rows in schema form with resource ids filled in (once, so every
    output path sees the same ids); ``preferred`` is True where not given;
    arrivals without an event take their origin's (a new origin first).
    """
    unknown = sorted(set(results) - set(TABLES))
    if unknown:
        raise ValueError(f"results for unknown tables {unknown}; known: {list(TABLES)}")
    out = {}
    for name, df in results.items():
        if name == "events":
            extra = sorted(set(df.columns) - _EVENT_RESULT_COLUMNS)
            if extra:
                raise ValueError(
                    "events results add comments and station magnitudes to "
                    "existing events and take only event_id, comments and "
                    f"station_magnitudes, not {extra}"
                )
            out[name] = conform(df, name)
            continue
        if name in PREFERRED and "preferred" not in df.columns:
            df = df.assign(preferred=True)
        out[name] = _fill_ids(conform(df, name), name)
    arrivals = out.get("arrivals")
    if arrivals is not None and (arrivals["event_id"] == "").any():
        origins = [out["origins"]] if "origins" in out else []
        out["arrivals"] = _fill_arrival_events(arrivals, [*origins, tables.origins])
    return out


def attach(tables: EventTables, results: Mapping[str, pd.DataFrame]) -> EventTables:
    """
    ``tables`` with the rows of ``results`` (a mapping of table names to
    new rows, e.g. from `new_rows()`) appended. In origins, focal
    mechanisms and magnitudes the last new row of each event with
    ``preferred`` True (every row when the column is not given) becomes the
    event's preferred one; rows with ``preferred=False`` keep the old
    preference. Rows of ``"events"`` append their comments to their
    events' comments, and their station magnitudes to the events' station
    magnitudes. Unchanged tables are shared, not copied; ``tables`` itself
    is not changed.
    """
    return _attach(tables, _normalize_results(results, tables))


def _attach(tables: EventTables, new: dict) -> EventTables:
    """`attach()` of results already through `_normalize_results()`."""
    frames = tables._stored()  # read only: `_trusted()` copies them
    known = pd.Index(frames["events"]["event_id"])
    known_set = set(known)
    for name, df in new.items():
        unknown_events = ~isin(df["event_id"], known_set)
        if unknown_events.any():
            bad = df.loc[unknown_events, "event_id"].unique()[:5].tolist()
            raise ValueError(f"{name} results for unknown events {bad}")
    events = given = frames["events"]
    notes = new.get("events")
    if notes is not None and len(notes):
        events = events.copy()
        pos = known.get_indexer(notes["event_id"])
        for column in ("comments", "station_magnitudes"):
            values = events[column].to_numpy(dtype=object).copy()
            for p, more in zip(pos, notes[column].tolist(), strict=True):
                values[p] = values[p] + more
            events[column] = values
    for name, df in new.items():
        if name == "events" or not len(df):
            continue
        frames[name] = pd.concat([frames[name], df], ignore_index=True)
        if name not in PREFERRED:
            continue
        flagged = df[df["preferred"].to_numpy()].drop_duplicates(
            "event_id", keep="last"
        )
        if len(flagged):
            column = PREFERRED[name]
            if events is frames["events"]:
                events = events.copy()
            pos = known.get_indexer(flagged["event_id"])
            values = events[column].to_numpy(dtype=object).copy()
            values[pos] = flagged["resource_id"].to_numpy(dtype=object)
            events[column] = pd.array(values, dtype="str")
    frames["events"] = events
    _check_new_links(tables, new)
    for name, column in PREFERRED.items():
        if name in new or events is not given:
            frames[name] = _set_preferred(frames[name], events, column)
    return EventTables._trusted(frames, tables.unread)


def output_results(
    source,
    tables: EventTables,
    results: Mapping[str, pd.DataFrame],
):
    """
    The result of a catalog API: ``tables`` (from ``source``) with
    ``results`` attached, of the kind of ``source`` (see
    `object_kind()`).

    An ObsPy result is a copy of the input, which shares nothing with it. A
    pydantic result has shallow copies of the input's events, with lists of
    their own, sharing the unchanged objects (deepcopy it to edit them). The
    input is never changed. Objects without a resource id carry the id the
    tables gave them in the result, so new objects can refer to them. A tables
    input gives tables. A single input
    Event gives an Event, of either object kind.
    """
    kind = object_kind(source)
    return _output(source, tables, results, kind)


def update_children(source, name: str, changes: Mapping[str, Mapping[str, Callable]]):
    """
    A catalog with some objects of its events changed, for results that
    annotate objects (a pick's polarity) instead of adding new ones
    (`output_results()`).

    Parameters
    ----------
    source : Catalog or Event
        An ObsPy or pydantic catalog or event, which is not changed.
    name : str
        The list of the events the objects are in (``"picks"``, ...).
    changes : mapping
        For each event id and resource id, as `to_tables()` gives them, a
        function of the object that returns its new attributes (a dict).
        Of objects that repeat an id, the first is changed: the one the
        tables hold.

    Returns
    -------
    Catalog or Event
        Of the kind of ``source``, copied as the results of
        `output_results()` are.
    """
    if object_kind(source) == "obspy":
        from seis.core import _obspy

        source = _obspy.copied(source)
    events = events_of(source)
    out = []
    for event, key in zip(events, _objects.event_keys(events), strict=True):
        objects = list(getattr(event, name))
        wanted = dict(changes.get(key, {}))
        ids = _objects.child_ids(objects, key, _objects.KINDS[name])
        for i, rid in enumerate(ids):
            if rid in wanted:
                old, new = objects[i], wanted.pop(rid)(objects[i])
                objects[i] = _objects.updated(old, _objects.own_lists(old, new))
        lists = _objects.own_lists(event, {name: objects})
        out.append(_objects.updated(event, lists))
    if len(events) == 1 and events[0] is source:
        return out[0]
    return _objects.updated(source, _objects.own_lists(source, {"events": out}))


def _output(source, tables: EventTables, results, output: str):
    """
    `output_results()` as ``output`` (``"obspy"``, ``"pydantic"`` or
    ``"tables"``): an object input of the other object kind is first
    copied into the output kind, so the output shares nothing with it (and
    an ObsPy input loses in pydantic the fields obsplus cannot hold). A
    tables ``source`` gives tables (`to_catalog()` and `to_pydantic()`
    build objects of tables themselves).
    """
    # The collector's passes over a large catalog would take most of the time.
    with _objects.paused_gc():
        results = _normalize_results(results, tables)
        _check_unread(source, tables, results)
        origins = results.get("origins")
        if (
            output == "pydantic"
            and origins is not None
            and origins["time"].isna().any()
        ):
            raise ValueError(
                "new origins without a time cannot be pydantic origins, "
                "which require one; pass an ObsPy catalog or EventTables"
            )
        combined = _attach(tables, results)
        if output == "tables":
            return combined
        return _attach_objects(source, combined, results, output)


def _attach_objects(source, combined: EventTables, results, output: str):
    """
    The object output of `_output()`. The caller's objects are never
    changed: ObsPy events, and events converted from the other object kind,
    are copies, and of pydantic ones the changed events and objects are
    shallow copies.
    """
    converted = False
    new = {name: df for name, df in results.items() if len(df)}
    if "arrivals" in new:
        origins = new.get("origins", combined.origins.iloc[:0])
        known = keys(origins, "event_id", "resource_id")
        orphans = ~isin(keys(new["arrivals"], "event_id", "origin_id"), known)
        if orphans.any():
            raise ValueError(
                "new arrivals must belong to new origins (an origin's arrivals "
                "are its own); arrivals of other origins: "
                f"{new['arrivals'].loc[orphans, 'resource_id'].iloc[:5].tolist()}"
            )
    k = _objects.kit(output, source)
    children = _objects.build_children(
        EventTables._trusted({n: df for n, df in new.items() if n != "events"}), k
    )
    single = is_event(source)
    if output == "obspy":
        from seis.core import _obspy

        if object_kind(source) == "obspy":
            source = _obspy.copied(source)
    events = events_of(source)
    event_keys = _objects.event_keys(events)
    if object_kind(source) != output:
        # A copy of the other kind, which the new objects then join.
        events, event_keys, skipped = _objects.convert_events(events, event_keys, k)
        if single and not events:
            raise ValueError(
                "the event has an origin without a time, which pydantic "
                "origins require; use to_catalog or to_tables"
            )
        _objects.warn_untimed(skipped)
        attributes = None if single else _objects.catalog_attributes(source, k)
        source, converted = None, True
    notes, station_mags = {}, {}
    if "events" in new:
        for eid, texts, mags in zip(
            new["events"]["event_id"],
            new["events"]["comments"],
            new["events"]["station_magnitudes"],
            strict=True,
        ):
            if texts:
                notes.setdefault(eid, []).extend(texts)
            if mags:
                station_mags.setdefault(eid, []).extend(mags)
    affected = set(notes).union(
        station_mags, *(set(by_event) for by_event in children.values())
    )
    ev = combined.events
    rows = ev[isin(ev["event_id"], affected)]
    preferred = {
        name: dict(
            zip(
                rows["event_id"].to_numpy(dtype=object),
                rows[column].to_numpy(dtype=object),
                strict=True,
            )
        )
        for name, column in PREFERRED.items()
    }
    out_events = []
    for event, key in zip(events, event_keys, strict=True):
        # (Every event, with results or not, carries the ids of its tables.)
        lacks = _objects.lacks_ids(event)
        updates = _objects.with_ids(event, key, k) if lacks or key in affected else {}
        if key not in affected and not updates:
            out_events.append(
                event
                if converted or output == "obspy"
                else _objects.updated(event, _objects.own_lists(event))
            )
            continue
        added = {
            n: by_event[key] for n, by_event in children.items() if key in by_event
        }
        if key in station_mags:
            added["station_magnitudes"] = k.models(tuple(station_mags[key]))
        for n, v in added.items():
            updates[n] = updates.get(n, list(getattr(event, n))) + v
        if key in notes:
            updates["comments"] = _comments(event, key, notes[key], k)
        for name, column in PREFERRED.items():
            if name in added and preferred[name][key]:
                updates[column] = k.rid(preferred[name][key])
        target = _objects.updated(event, _objects.own_lists(event, updates))
        if output == "obspy":  # (references to the new ids, or of the new objects)
            new_objects = [o for objects in added.values() for o in objects]
            _obspy.scope_references(target, None if lacks else new_objects)
        out_events.append(target)
    if single:
        return out_events[0]
    if source is None:  # converted
        assert attributes is not None  # converted and not single
        return k.catalog(out_events, **attributes)
    return _objects.updated(source, _objects.own_lists(source, {"events": out_events}))


def _comments(event, key: str, texts: list, k) -> list:
    """
    The event's comments followed by new ones of ``texts``, with ids under
    the event's id in the tables (``key``), numbered on from the highest.
    """
    old = list(event.comments)
    start = f"{key}/comment/"
    ids = [id_string(c.resource_id) for c in old]
    numbers = [i.removeprefix(start) for i in ids if i.startswith(start)]
    first = max((int(n) + 1 for n in numbers if n.isdecimal()), default=0)
    return old + [
        k.new("Comment", resource_id=k.rid(f"{start}{first + i}"), text=t)
        for i, t in enumerate(texts)
    ]


# ----------------------------------------------------------------- helpers


#: What identifies a pick in `_pick_digests()`: its time (to the
#: microsecond), SEED codes and phase hint, never its resource id.
_PICK_KEY = ("network", "station", "location", "channel", "phase_hint")
_MISSING_NS = np.iinfo(np.int64).min


def _pick_digests(picks: pd.DataFrame, groups, n: int) -> list[bytes]:
    """
    An 8-byte BLAKE2b digest of each group ``0 .. n - 1`` of ``picks`` (a
    picks table; ``groups`` holds the group of each row, -1 for none): of
    the sorted keys of its picks, each the pick's time in microseconds
    since 1970 (rounded half up, as `to_pydantic()` rounds, so an ObsPy
    event and the pydantic copy it makes agree; empty for a missing
    time), network, station, location and channel codes and phase hint.
    Resource ids, the order of the picks and the other groups do not
    enter it; a group without picks gets the digest of no picks.
    """
    groups = np.asarray(groups, dtype=np.int64)
    ns = _checked_ns(picks["time"])[0]
    us = ns // 1000 + (ns % 1000 >= 500)
    key = pd.Series(np.where(ns == _MISSING_NS, "", us.astype(str)), dtype=object)
    for col in _PICK_KEY:
        key = key + "\x1f" + picks[col].fillna("").astype(str).to_numpy(dtype=object)
    frame = pd.DataFrame({"group": groups, "key": key.to_numpy(dtype=object)})
    joined = (
        frame[frame["group"] >= 0]
        .sort_values(["group", "key"])
        .groupby("group")["key"]
        .agg("\x1e".join)
    )
    texts = joined.reindex(range(n), fill_value="").tolist()
    return [hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest() for t in texts]


def stream_ids(tables: EventTables) -> np.ndarray:
    """
    The random stream of each event of ``tables`` (int64, one per row of
    ``tables.events``), from the event's picks alone: the 8-byte BLAKE2b
    digest of their sorted times (to the microsecond), SEED codes and
    phase hints, read as a little-endian signed integer.

    Programs with random steps (`seis.source.hash.focal_mechanisms()`,
    `seis.locate.nonlinloc.locate()`) draw each event's random numbers
    from their ``seed`` and this stream, so an event's random draws
    depend only on its picks and ``seed``: not on resource ids (ObsPy and
    associators make random ones), the event's position, the other
    events or the thread count. Its result also depends on what the call
    resolves from the whole input, such as the stations (NonLinLoc places
    a station at the receiver of its first pick). An event keeps its stream through
    location and relocation, which leave its picks as they are, and an
    event and its copy share one.

    Parameters
    ----------
    tables : seis.core.EventTables
        Event tables (`seis.core.to_tables()`); each event's picks are the
        rows of ``tables.picks`` with its ``event_id``.

    Returns
    -------
    numpy.ndarray
        The stream of each event (int64), in the order of
        ``tables.events``; events without picks share the stream of no
        picks.

    Examples
    --------
    ```python
    from seis import examples
    from seis.core import tables

    tables.stream_ids(examples.load().catalog)[:2]
    ```
    """
    events, picks = tables.events, tables.picks
    position = pd.Index(events["event_id"]).get_indexer(picks["event_id"])
    digests = _pick_digests(picks, position, len(events))
    return np.array(
        [int.from_bytes(d, "little", signed=True) for d in digests], dtype=np.int64
    )


__all__ = [
    "EventTables",
    "attach",
    "concat_tables",
    "conform",
    "events_of",
    "magnitude_contributions",
    "new_events",
    "new_ids",
    "new_rows",
    "new_station_magnitudes",
    "object_kind",
    "output_results",
    "stream_ids",
    "to_catalog",
    "to_pydantic",
    "to_tables",
    "update_children",
]
