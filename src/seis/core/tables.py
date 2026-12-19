"""
Columnar event tables: the internal representation of catalogs.

Every catalog API converts its input once with `to_tables()`, reads
columns from the tables (numpy views go to Rust), writes its results as
new rows (`new_rows()`) and returns them with `output_results()`,
which returns the kind of catalog it was given in every program::

    from seis.core import tables as T

    def locate(catalog, stations, **params):
        T.check_input(catalog)  # fail fast
        tables = T.to_tables(catalog)
        ...  # read tables.picks, tables.origins; run Rust
        origins = T.new_rows("origins", "hypoinverse", event_id=..., time=..., ...)
        arrivals = T.new_rows("arrivals", "hypoinverse", origin_id=..., ...)
        return T.output_results(
            catalog, tables, {"origins": origins, "arrivals": arrivals}
        )

Kinds: ObsPy (a ``Catalog`` or ``Event``), obsplus pydantic (a
``schema.Catalog``, or a ``schema.Event`` for one Event) or tables
(`EventTables`). A catalog API returns the kind it was given:
ObsPy in, ObsPy out; pydantic in, pydantic out; tables in, tables out.
`to_catalog()`, `to_pydantic()` and `to_tables()` convert
between them. Released obsplus (0.3.5) gives its pydantic ``Catalog`` no
sequence behaviour, so use ``catalog.events`` for its length, indexing
and iteration (``len(cat.events)``, ``cat.events[0]``).

ObsPy outputs are immutable (`seis.core._frozen`): frozen subclasses of
ObsPy's classes, with lists that refuse changes. An ordinary ObsPy input
is frozen first (copied; frozen objects within it are shared), and the
output shares every unchanged object with the frozen input, the
unchanged events themselves included; changed events and the catalog
are new. `to_obspy()` gives an ordinary, mutable copy instead.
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

The tables hold every field of the obsplus pydantic schema except those in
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
  ``DuplicateWarning`` naming event, kind and id;
- a pick or origin time outside 1677-09-21 to 2262-04-11: that pick or
  origin (with the arrivals that name it) is left out of the tables, with
  one ``TimeOutOfRangeWarning``; other times out of range are stored as
  missing;
- the whole event is left out (``EventSkippedWarning``) only when its
  reference origin (the preferred one, else the last) cannot be read and
  the program needs it (``to_tables(..., need_origin=True)``, the
  default), or, for tables input, when arrivals name an origin the event
  does not have;
- `to_pydantic()` leaves out events with an origin without a time
  (which obsplus requires), with one warning too.

Objects left out of the tables stay in an object output (it is made from
the input's objects).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import warnings
from collections.abc import Callable, Collection, Mapping
from typing import Any, NoReturn, overload

import numpy as np
import pandas as pd
from obspy.core import event as _ev

import seis
from seis.core import _frozen, _objects, _warn
from seis.core._keys import id_string, id_strings, is_pydantic, isin, keys
from seis.core._schema import (
    ENUMS,
    OBJECT_CLASSES,
    SCHEMAS,
    TABLES,
    empty_table,
)
from seis.core.times import _checked_ns, to_datetime64
from seis.warnings import DuplicateWarning, EventSkippedWarning, TimeOutOfRangeWarning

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
      ``preferred_origin_id``, ``preferred_focal_mechanism_id``.
    - ``origins``, one per origin: ``event_id``, ``resource_id``,
      ``preferred``, ``time`` (UTC), ``latitude`` and ``longitude``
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
      seis's own ``quality`` (a grade, "A" best), ``probability`` and
      ``n_acceptable`` (HASH's). QuakeML's principal axes need the T and P
      axes, each with its length: objects hold the axes there when they
      are complete, otherwise (HASH's, which have no length) as seis's own
      fields, so that written QuakeML stays valid.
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
    it), obsplus pydantic objects as a comment ``"seis:<name>=<value>"``.
    Names follow obsplus (``picks_to_df``, ``arrivals_to_df``,
    ``events_to_df``), and ``seis.core.tables.SCHEMAS`` lists every column
    of every table.

    ``unread`` names the tables that were not read (``to_tables(...,
    read_picks=False)``: `PICK_TABLES`), so that they are not taken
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
        columns) also gives the origins and magnitudes when those tables are
        not given.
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
        If a column cannot take its schema dtype or an enumerated column holds
        a value that is not allowed.

    Examples
    --------
    ```python
    import seis.locate.hypoinverse as hypo
    from seis import core, examples

    ex = examples.load()
    tables = core.to_tables(ex.catalog)
    located = hypo.locate(tables, ex.inventory, ex.model)  # EventTables too
    origins = located.origins.query("preferred")
    print(origins[["event_id", "latitude", "longitude", "depth"]].head(2))
    ```

    Your own picks need only an events table of ids:

    ```python
    import pandas as pd

    picks = tables.picks[["event_id", "network", "station", "phase_hint", "time"]]
    events = pd.DataFrame({"event_id": picks["event_id"].unique()})
    own = core.EventTables(events=events, picks=picks)
    located = hypo.locate(own, ex.inventory, ex.model)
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
        arrivals lost their origin, say), and the ``preferred`` flags
        follow the events table. Otherwise the other tables are kept as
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
            without an ``event_id``.

        Examples
        --------
        Edit a table with pandas, then make tables with it:

        ```python
        from seis import core, examples

        tables = core.to_tables(examples.load().catalog)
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
            if not isinstance(df, pd.DataFrame):  # (None would empty it)
                raise TypeError(
                    f"{name} must be a DataFrame, not {type(df).__name__} "
                    "(an empty DataFrame empties a table)"
                )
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

    def copy(self) -> EventTables:
        """A new container of copies of the DataFrames.

        The copies are cheap: pandas copies on write, so they share the
        data until one of them is changed, and changing one leaves the
        other as it was.
        """
        return EventTables._trusted(self._stored(), self.unread)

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
        from seis import core, examples

        tables = core.to_tables(examples.load().catalog)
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
        Anything `to_tables()` reads, each (`EventTables`, ObsPy or obsplus
        pydantic catalogs), such as the catalogs of monthly files. Catalogs
        are read with ``need_origin=False``: an event keeps its usable rows
        when its preferred origin is left out.

    Returns
    -------
    EventTables
        New tables with the rows of each table of every input, in order.

    Raises
    ------
    ValueError
        For an event id that appears in two inputs (select or rename the
        events first).

    Examples
    --------
    ```python
    from seis import core, examples

    cat = examples.load().catalog
    both = core.concat_tables([cat[:6], core.to_tables(cat[6:])])
    len(both.events)  # 12
    ```
    """
    parts = [
        t if isinstance(t, EventTables) else to_tables(t, need_origin=False)
        for t in tables
    ]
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
        return pd.to_numeric(pd.Series(values, copy=False), errors="raise").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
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
        return pd.Series(values, copy=False).fillna(False).to_numpy(dtype=bool)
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


def conform(df: pd.DataFrame | None, name: str, *, _bad: dict | None = None):
    """
    ``df`` with exactly the columns of table ``name``, in schema order and
    with schema dtypes; missing columns are filled with missing values and
    extra columns dropped. Enumerated text columns must hold allowed values;
    times outside the ``datetime64[ns]`` range raise ``ValueError``.
    """
    schema = SCHEMAS[name]
    if df is None:
        return empty_table(name)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a DataFrame, not {type(df).__name__}")
    n = len(df)
    cols = {}
    for col, kind in schema.items():
        values = df[col] if col in df.columns else None
        if values is not None and isinstance(values, pd.Series):
            values = values.reset_index(drop=True)
        try:
            cols[col] = _column(kind, values, n, _bad, col)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{name}.{col}: {e}") from e
        if kind == "objects" and values is not None and n:
            cls = OBJECT_CLASSES[col]
            wrong = {type(x).__name__ for v in cols[col] for x in v} - {cls}
            if wrong:
                raise ValueError(f"{name}.{col} holds {sorted(wrong)}, not {cls}")
        allowed = ENUMS.get(col)
        if allowed is not None and values is not None and n:
            bad = sorted(
                set(pd.unique(np.asarray(cols[col], dtype=object)))
                - set(allowed)
                - {""}
            )
            if bad:
                raise ValueError(
                    f"{name}.{col} has values {bad} not in {list(allowed)}"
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
    columns) when no origins (magnitudes) table is given.
    """
    ev = frames.get("events")
    if ev is None or "event_id" not in ev.columns:
        return frames
    frames = dict(frames)
    ids = id_strings(ev["event_id"]).reset_index(drop=True)
    if frames.get("origins") is None and {"time", "latitude", "longitude"} <= set(
        ev.columns
    ):
        origin_ids = "smi:local/seis/tables/origin/" + ids
        rename = {"vertical_uncertainty": "depth_uncertainty"}
        cols = [c for c in ev.columns if c in SCHEMAS["origins"] or c in rename]
        origins = ev[cols].rename(columns=rename).reset_index(drop=True)
        origins = origins.drop(columns=["resource_id", "preferred"], errors="ignore")
        origins["event_id"] = ids
        origins["resource_id"] = origin_ids
        frames["origins"] = origins
        ev = ev.copy()
        ev["preferred_origin_id"] = origin_ids.to_numpy()
    if (
        frames.get("magnitudes") is None
        and "magnitude" in ev.columns
        and ev["magnitude"].notna().any()
    ):
        has = ev["magnitude"].notna().to_numpy()
        mags = pd.DataFrame(
            {
                "event_id": ids[has].to_numpy(),
                "resource_id": (
                    "smi:local/seis/tables/magnitude/" + ids[has]
                ).to_numpy(),
                "mag": ev["magnitude"].to_numpy()[has],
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
    need_origin: bool = True,
    kept: Collection[str] = (),
) -> dict[str, pd.DataFrame]:
    """The tables of ``frames`` normalized and their links checked; those
    named in ``kept`` already follow the schemas (`EventTables.replace()`)
    and are not conformed again."""
    frames = _derive_from_summary(dict(frames))
    out, bad = {}, {}
    for name in TABLES:
        bad[name] = {}
        if name in kept:
            out[name] = frames[name]
            continue
        out[name] = _fill_ids(conform(frames.get(name), name, _bad=bad[name]), name)
    arrivals = out["arrivals"]
    # Arrivals take the event of their origin when they do not name one.
    if len(arrivals) and (arrivals["event_id"] == "").any():
        out["arrivals"] = _fill_arrival_events(arrivals, [out["origins"]])
    # (First, so an event whose rows are all left out stays an event.)
    out["events"] = _add_missing_events(out)
    out = _finish(out, bad, need_origin=need_origin)
    for name, column in PREFERRED.items():
        out[name] = _set_preferred(out[name], out["events"], column)
    return out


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


ESSENTIAL_TIMES = {"origins": "time", "picks": "time"}
"""
Time columns without which a row cannot be used: a pick or origin with
one outside the ``datetime64[ns]`` range is left out of the tables (and
an event whose reference origin it is).
"""

#: Tables whose resource ids other rows refer to; an id must name one row
#: per event (the first is kept).
_REFERENCED = ("origins", "picks", "focal_mechanisms", "magnitudes")

_RANGE_TEXT = "1677-09-21 to 2262-04-11 (datetime64[ns])"


def _finish(
    frames: dict,
    bad: dict,
    arrival_origins: np.ndarray | None = None,
    need_origin: bool = True,
) -> dict:
    """
    ``frames`` without the rows, and events, that cannot be used, with one
    warning of each kind:

    - a resource id repeated within an event's origins, picks, focal
      mechanisms or magnitudes (references to it would be ambiguous): the
      first row is kept, the others are left out
      (`DuplicateWarning`, naming event, table and id);
    - a pick or origin time outside the ``datetime64[ns]`` range: that row
      is left out (`TimeOutOfRangeWarning`) with the arrivals of
      that origin or pick, and, with ``need_origin``, the whole event
      (`EventSkippedWarning`) when the origin is its reference
      origin (its preferred one, else its last); without, an event whose
      preferred origin is left out has no preferred origin;
    - arrivals of an origin that is not the event's (tables input only):
      the event is left out (`EventSkippedWarning`).

    Other out-of-range times are already NaT; the same
    `TimeOutOfRangeWarning` names the events kept that have them.
    ``bad`` maps table names to {column: mask of out-of-range rows}.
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
    keep = {name: None for name in TABLES}  # row masks; None keeps all
    repeats = []  # (event, text) of each row left out as a repeat
    for name in _REFERENCED:
        df = frames[name]
        if not len(df):
            continue
        again = pd.Series(keys(df, "event_id", "resource_id")).duplicated()
        again = again.to_numpy()
        if again.any():
            keep[name] = ~again
            repeats += _named(name, df[again])
    out_of_range = []  # (event, text) of each row left out for its time
    reasons: dict[str, list] = {}  # events left out, by reason
    blanked: dict[str, list] = {}
    for name, masks in bad.items():
        ids = frames[name]["event_id"].to_numpy(dtype=object)
        for column, mask in masks.items():
            if ESSENTIAL_TIMES.get(name) != column:
                if mask.any():
                    blanked[f"{name}.{column}"] = ids[mask].tolist()
                continue
            kept = _all(keep[name], len(mask))
            dropped = mask & kept
            if name == "origins" and need_origin:
                reference = _reference_origins(frames, kept)
                lost = dropped & reference
                reasons.setdefault(
                    f"a reference origin time outside {_RANGE_TEXT}", []
                ).extend(ids[lost])
                dropped &= ~reference
            keep[name] = kept & ~mask
            out_of_range += _named(name, frames[name][dropped])
    frames = dict(frames)
    origins, picks = frames["origins"], frames["picks"]
    arrivals = frames["arrivals"]
    if len(arrivals):
        kept_origins = _all(keep["origins"], len(origins))
        orphan = np.zeros(len(arrivals), dtype=bool)  # of an origin left out
        if keep["origins"] is not None:
            if arrival_origins is not None:
                orphan = ~kept_origins[arrival_origins]
            else:  # an arrival belongs to the kept origin of its id, if any
                orphan = isin(
                    keys(arrivals, "event_id", "origin_id"),
                    _lost_ids(origins, kept_origins),
                )
        # (Before arrivals of picks left out go: their origin counts too.)
        known = set(keys(origins[kept_origins], "event_id", "resource_id"))
        alien = ~orphan & ~isin(keys(arrivals, "event_id", "origin_id"), known)
        if alien.any():
            reasons["arrivals of an origin that is not the event's"] = arrivals.loc[
                alien, "event_id"
            ].tolist()
        if keep["picks"] is not None:  # (a repeat's id stays, with the first)
            orphan |= isin(
                keys(arrivals, "event_id", "pick_id"), _lost_ids(picks, keep["picks"])
            )
        if orphan.any():
            keep["arrivals"] = ~orphan
    if keep["origins"] is not None:
        # A preferred origin left out (need_origin=False) leaves none.
        events = frames["events"]
        lost = _lost_ids(origins, keep["origins"])
        gone_pref = isin(keys(events, "event_id", "preferred_origin_id"), lost)
        if gone_pref.any():
            events = events.copy()
            values = events["preferred_origin_id"].to_numpy(dtype=object).copy()
            values[gone_pref] = ""
            events["preferred_origin_id"] = pd.array(values, dtype="str")
            frames["events"] = events
    frames = {
        name: df if keep[name] is None else df[keep[name]].reset_index(drop=True)
        for name, df in frames.items()
    }
    gone = set().union(*reasons.values())
    # (Events left out are named once, as left out.)
    repeats = [text for e, text in repeats if e not in gone]
    out_of_range = [text for e, text in out_of_range if e not in gone]
    if repeats:
        _warn.warn_events(
            DuplicateWarning,
            "repeat a resource id within their event; the first of each is kept, "
            "the others are left out of the tables",
            repeats,
            noun="object(s)",
        )
    if gone:
        _warn.warn_events(
            EventSkippedWarning,
            f"are left out of the tables ({'; '.join(reasons)})",
            [e for ids in reasons.values() for e in ids],
        )
        frames = {
            name: df[~isin(df["event_id"], gone)].reset_index(drop=True)
            for name, df in frames.items()
        }
    blanked = {c: [e for e in ids if e not in gone] for c, ids in blanked.items()}
    blanked = {c: ids for c, ids in blanked.items() if ids}
    parts = []
    if out_of_range:
        parts.append(
            _warn.warning_message(
                f"have times outside {_RANGE_TEXT} and are left out of the tables",
                out_of_range,
                noun="pick(s) or origin(s)",
            )
        )
    if blanked:
        parts.append(
            _warn.warning_message(
                f"have times ({', '.join(blanked)}) outside {_RANGE_TEXT}, stored "
                "as missing",
                [e for ids in blanked.values() for e in ids],
            )
        )
    if parts:
        _warn.warn(TimeOutOfRangeWarning, "; ".join(parts))
    return frames


def _lost_ids(df: pd.DataFrame, kept: np.ndarray) -> set:
    """The (event, resource id) keys of the rows left out that no kept row has."""
    k = keys(df, "event_id", "resource_id")
    return set(k[~kept]) - set(k[kept])


def _named(table: str, rows: pd.DataFrame) -> list[tuple[str, str]]:
    """``(event id, "<table> <resource id> (event <event id>)")`` of each row."""
    return [
        (event, table + " " + obj + " (event " + event + ")")
        for event, obj in zip(rows["event_id"], rows["resource_id"], strict=True)
    ]


def _all(mask: np.ndarray | None, n: int) -> np.ndarray:
    """``mask``, or all True for None."""
    return np.ones(n, dtype=bool) if mask is None else mask


def _reference_origins(frames: dict, kept: np.ndarray) -> np.ndarray:
    """
    Whether each origins row is its event's reference origin among the
    ``kept`` rows: the one the events table prefers, else the event's last.
    """
    origins = frames["origins"]
    preferred = frames["events"]
    preferred = preferred[preferred["preferred_origin_id"] != ""]
    k = keys(origins, "event_id", "resource_id")
    flagged = kept & isin(k, set(keys(preferred, "event_id", "preferred_origin_id")))
    ids = origins["event_id"].to_numpy(dtype=object)
    has_flag = isin(ids, set(ids[flagged]))
    rows = pd.Series(np.arange(len(origins)))[kept]
    last = np.zeros(len(origins), dtype=bool)
    last[rows.groupby(ids[kept]).max().to_numpy()] = True
    return flagged | (last & ~has_flag)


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


def _add_missing_events(out: dict) -> pd.DataFrame:
    events = out["events"]
    known = set(events["event_id"])
    extra = []
    for name in TABLES[1:]:
        for e in pd.unique(out[name]["event_id"].to_numpy(dtype=object)):
            if e not in known and e != "":  # (rows without one raise later)
                known.add(e)
                extra.append(e)
    if not extra:
        return events
    return pd.concat(
        [events, conform(pd.DataFrame({"event_id": extra}), "events")],
        ignore_index=True,
    )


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


def object_kind(obj) -> str:
    """``"obspy"``, ``"pydantic"`` or ``"tables"``: the kind of an input."""
    if isinstance(obj, _ev.Catalog | _ev.Event):
        return "obspy"
    if is_pydantic(obj, "Catalog", "Event"):
        return "pydantic"
    if isinstance(obj, EventTables | Mapping):
        return "tables"
    raise TypeError(
        "expected an ObsPy or obsplus pydantic Catalog or Event, EventTables, or a "
        f"mapping of DataFrames, not {type(obj).__name__}"
    )


def events_of(obj) -> list:
    """The events of an ObsPy or pydantic catalog, or ``[obj]`` for one event."""
    single = isinstance(obj, _ev.Event) or is_pydantic(obj, "Event")
    return [obj] if single else list(obj.events)


PICK_TABLES = ("picks", "arrivals", "amplitudes")
"""The tables that ``to_tables(..., read_picks=False)`` leaves empty."""


def to_tables(obj, *, need_origin: bool = True, read_picks: bool = True) -> EventTables:
    """
    Event tables of an ObsPy or pydantic catalog, or of a mapping of tables.

    Events that repeat an event id get unique ids in the tables (``x#2``,
    see `seis.core._schema.EVENT_SCHEMA`); other ids may repeat across
    events. Objects without an id get one. Objects (and, rarely, events)
    that cannot be used are left out, and times out of range stored as NaT,
    with warnings (see the module docstring).

    Parameters
    ----------
    obj : EventTables, Mapping, or an ObsPy or obsplus pydantic Catalog or Event
        `EventTables` (returned as is, whatever the options), a mapping of
        table names to DataFrames (normalized; e.g. ``{"events":
        obsplus.events_to_df(cat), "picks": obsplus.picks_to_df(cat)}``, where
        an ``events_to_df``-style events table also gives the origins and
        magnitudes), an obsplus pydantic Catalog or Event, or an ObsPy Catalog
        or Event (read directly, without obsplus extractors; the input is
        never modified).
    need_origin : bool, default True
        For programs that read the event's reference origin (its preferred
        one, else its last): an event whose reference origin time cannot be
        held is left out whole. A program that never reads it (e.g. one that
        locates from the picks alone) passes False: that origin is left out
        like any other (with a ``TimeOutOfRangeWarning``), the event is kept,
        and its preferred origin id is cleared if it named that origin.
    read_picks : bool, default True
        False is for programs that read no picks (e.g. ones that take their
        data from differential time tables): the tables of `PICK_TABLES` are
        left empty, unread (and so unchecked), which saves most of the time on
        catalogs with picks. Everything else is read and checked as usual, and
        the partial tables work with `output_results()` (the source's picks
        stay in an object output) and `to_catalog()` and `to_pydantic()` (events
        without picks).

    Returns
    -------
    EventTables
        The tables of ``obj``.

    Raises
    ------
    TypeError
        If ``obj`` is none of the accepted kinds, or a mapping names unknown
        tables.
    """
    kind = object_kind(obj)
    if kind == "tables":
        if isinstance(obj, EventTables):
            return obj
        unknown = sorted(set(obj) - set(TABLES))
        if unknown:
            raise TypeError(f"unknown tables {unknown}; known: {list(TABLES)}")
        frames = dict(obj)
        if not read_picks:
            frames = {n: df for n, df in frames.items() if n not in PICK_TABLES}
        unread = () if read_picks else PICK_TABLES
        return EventTables._trusted(_normalize(frames, need_origin), unread)
    return _read(obj, need_origin=need_origin, read_picks=read_picks)


def _read(
    obj, brief: bool = False, need_origin: bool = True, read_picks: bool = True
) -> EventTables:
    """`to_tables()` of objects (``brief``: see ``_objects.read_events``)."""
    with _objects.paused_gc():  # many lists over a large heap of objects
        columns = _objects.read_events(events_of(obj), brief, read_picks)
        return tables_of_columns(columns, need_origin, read_picks)


def tables_of_columns(
    columns: dict, need_origin: bool = True, read_picks: bool = True
) -> EventTables:
    """The tables of the columns of ``_objects.read_events()`` (or columns
    read as it reads them; changed)."""
    bad = {n: cols.pop(_objects.OUT_OF_RANGE, {}) for n, cols in columns.items()}
    arrival_origins = columns["arrivals"].pop(_objects.ORIGIN_ROW)
    frames = {n: _frame(cols, n) for n, cols in columns.items()}
    unread = () if read_picks else PICK_TABLES
    return EventTables._trusted(
        _finish(frames, bad, arrival_origins, need_origin), unread
    )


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
    An immutable ObsPy catalog of any catalog input: what seis returns.

    The catalog and its objects are ObsPy's classes (subclasses of them),
    so ObsPy's methods work (``write``, ``filter``, ``plot``, ...), but
    nothing in it can be changed: setting an attribute raises, and its
    lists (``events``, ``picks``, ``arrivals``, ...) refuse changes. Each
    object's ``replace(**changes)`` returns a new object with some
    attributes changed, sharing the others; ``substitute(old, new)`` of a
    catalog or event replaces one object at any depth. Since nothing
    changes, catalogs share their unchanged objects safely: the frozen
    objects of an ObsPy input are shared, not copied. `to_obspy()` gives
    an ordinary, mutable copy for code that changes catalogs in place.

    The result holds every field ObsPy holds and is made without
    validation. It shares nothing with a pydantic input or with the
    ordinary objects of an ObsPy input (it holds frozen copies of them).
    Event tables are built into objects: only what the tables hold is
    built (see the module docstring).

    Parameters
    ----------
    obj : EventTables, Mapping, or an ObsPy or obsplus pydantic Catalog or Event
        Anything `to_tables()` accepts.

    Returns
    -------
    obspy.Catalog or obspy.core.event.Event
        An immutable ObsPy ``Catalog`` (an ``Event`` for one Event).

    Examples
    --------
    ```python
    from seis import core, examples

    cat = core.to_catalog(core.to_tables(examples.load().catalog))
    event = cat[0]
    first = event.picks[0]
    cat2 = cat.substitute(first, first.replace(time=first.time + 0.05))
    cat2.write("catalog.xml", format="QUAKEML")
    ```
    """
    return _converted(obj, "obspy")


def to_obspy(obj):
    """
    An ordinary, mutable ObsPy catalog of any catalog input.

    For code that changes catalogs in place, as ObsPy's own code and
    other packages do; seis's catalogs are immutable (`to_catalog()`).
    The cost is a copy of every object: the result shares no object with
    ``obj`` (its ordinary ObsPy classes, lists and ``extra`` included).

    Parameters
    ----------
    obj : EventTables, Mapping, or an ObsPy or obsplus pydantic Catalog or Event
        Anything `to_tables()` accepts.

    Returns
    -------
    obspy.Catalog or obspy.core.event.Event
        An ordinary ObsPy ``Catalog`` (an ``Event`` for one Event).
    """
    if type(obj) is _frozen.Catalog:
        return _frozen.thaw(obj)  # (what `to_catalog()` returns: not converted)
    return _frozen.thaw(_converted(obj, "obspy"))


def to_pydantic(obj):
    """
    An obsplus pydantic catalog of any catalog input.

    The result holds every field obsplus holds and is made without validation.
    Use it, not ``obsplus.events.schema.Catalog.model_validate(obspy_catalog)``,
    to make a pydantic catalog of an ObsPy one: obsplus's validators write into
    the ObsPy input (``seed_string`` onto every ``WaveformStreamID``, with
    ObsPy's ``Setting attribute "seed_string"`` warning) and reject valid
    QuakeML (None location codes, objects without ids). The result shares
    nothing with an ObsPy input; of a pydantic input it is a shallow copy
    as `output_results()` makes it. Event tables are built into
    objects: only what the tables hold is built (see the module
    docstring).

    Parameters
    ----------
    obj : EventTables, Mapping, or an ObsPy or obsplus pydantic Catalog or Event
        Anything `to_tables()` accepts.

    Returns
    -------
    obsplus pydantic Catalog or Event
        An obsplus pydantic ``Catalog`` (an ``Event`` for one Event).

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


def check_input(source) -> str:
    """
    The kind of a catalog input (`object_kind()`), checked before any
    work: ``TypeError`` for anything `to_tables()` does not read.
    """
    return object_kind(source)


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
    a ``station_magnitudes`` cell (a tuple of obsplus pydantic
    ``StationMagnitude``), which are appended to the event's station
    magnitudes.

    The columns (arrays or scalars, one value per station magnitude) are
    those of a new magnitudes row (`new_rows()`: ``event_id``,
    ``resource_id``, ``mag`` and its errors, ``origin_id``,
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
    magnitudes column of `new_rows()`): a tuple of obsplus pydantic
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
    `check_input()`).

    An ObsPy result is frozen (`seis.core._frozen`): the new objects are
    attached to new events that share the unchanged objects of a frozen
    input, whose unchanged events are shared as they are; an ordinary ObsPy
    input is frozen (copied) first. A pydantic result has shallow copies of
    the input's events, with lists of their own, sharing the unchanged
    objects (deepcopy it to edit them). The input is never changed.
    Objects of a changed event that had no resource id are replaced by
    copies carrying the id the tables gave them, so new objects can refer
    to them. A tables input gives tables. A single input
    Event gives an Event, of either object kind.
    """
    kind = check_input(source)
    return _output(source, tables, results, kind)


def update_children(source, name: str, changes: Mapping[str, Mapping[str, Callable]]):
    """
    A catalog with some objects of its events changed, for results that
    annotate objects (a pick's polarity) instead of adding new ones
    (`output_results()`).

    Parameters
    ----------
    source : Catalog or Event
        An ObsPy or obsplus pydantic catalog or event, which is not changed.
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
        Of the kind of ``source``, sharing the unchanged objects as the
        results of `output_results()` do: frozen for ObsPy, shallow copies
        with lists of their own for pydantic.
    """
    obspy = object_kind(source) == "obspy"
    if obspy:
        source = _frozen.freeze(source)
    events = events_of(source)
    out = []
    for event, key in zip(events, _objects.event_keys(events), strict=True):
        objects = list(getattr(event, name))
        wanted = dict(changes.get(key, {}))
        ids = _objects.child_ids(objects, key, _objects.KINDS[name])
        for i, rid in enumerate(ids):
            if rid in wanted:
                old, new = objects[i], wanted.pop(rid)(objects[i])
                objects[i] = (
                    old.replace(**new)
                    if obspy
                    else _objects.updated(old, _objects.own_lists(old, new))
                )
        if not obspy:
            lists = _objects.own_lists(event, {name: objects})
            out.append(_objects.updated(event, lists))
        else:
            out.append(event.replace(**{name: objects}) if key in changes else event)
    if len(events) == 1 and events[0] is source:
        return out[0]
    if obspy:
        return source.replace(events=out)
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
                "new origins without a time cannot be obsplus pydantic origins, "
                "which require one; pass an ObsPy catalog or EventTables"
            )
        combined = _attach(tables, results)
        if output == "tables":
            return combined
        return _attach_objects(source, combined, results, output)


def _attach_objects(source, combined: EventTables, results, output: str):
    """
    The object output of `_output()`. The caller's objects are never
    changed: changed events and objects are shallow copies. Events
    converted from the other object kind are this call's own copies, so
    an unchanged one is not copied again.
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
    single = isinstance(source, _ev.Event) or is_pydantic(source, "Event")
    if output == "obspy" and object_kind(source) == "obspy":
        # Frozen (ordinary objects copied, frozen ones shared): unchanged
        # objects are then the output's as they are.
        source = _frozen.freeze(source)
    events = events_of(source)
    event_keys = _objects.event_keys(events)
    if object_kind(source) != output:
        # A copy of the other kind, which the new objects then join.
        events, event_keys, skipped = _objects.convert_events(events, event_keys, k)
        if single and not events:
            raise ValueError(
                "the event has an origin without a time, which obsplus pydantic "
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
    # Objects without an id get copies carrying their ids of the tables
    # (also an origin whose arrivals lack one, which keeps its id):
    # references to them are bound to the copies, and the caller's
    # references, in every event (objects may be shared), are bound first.
    lacking = [_objects.lacks_ids(e) for e in events]  # (before any is given)
    relinking = output == "obspy" and any(lacking)
    if relinking:
        for event in events:
            _pin_references(event)
    out_events = []
    for event, key, lacks in zip(events, event_keys, lacking, strict=True):
        # (Every event, with results or not, carries the ids of its tables.)
        updates = _objects.with_ids(event, key, k) if lacks or key in affected else {}
        if key not in affected and not updates:
            # (Frozen, or converted: our own; else a copy with lists of its
            # own.)
            out_events.append(
                event
                if converted or output == "obspy"
                else _objects.updated(event, _objects.own_lists(event))
            )
            continue
        if relinking:
            _relink(event, updates)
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
            elif name in updates and output == "obspy":
                # The list holds copies (ids given): the preferred id, a new
                # object, is bound to the copy (not the caller's object).
                current = id_string(getattr(event, column))
                if current:
                    updates[column] = k.rid(current)
        target = _objects.updated(event, _objects.own_lists(event, updates))
        if output == "obspy":
            _bind_references(target, updates, added)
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
    the event's id in the tables (``key``).
    """
    old = list(event.comments)
    return old + [
        k.new("Comment", resource_id=k.rid(f"{key}/comment/{len(old) + i}"), text=t)
        for i, t in enumerate(texts)
    ]


#: Reference attributes of ObsPy objects and the event list they name.
_REFERENCE_TARGETS = {
    "pick_id": "picks",
    "amplitude_id": "amplitudes",
    "origin_id": "origins",
    "triggering_origin_id": "origins",
    "derived_origin_id": "origins",
    "magnitude_id": "magnitudes",
    "moment_magnitude_id": "magnitudes",
    "station_magnitude_id": "station_magnitudes",
}

_PLANS: dict = {}


def _plan(cls, _outer: tuple = ()) -> tuple:
    """
    (reference attributes, nested attributes that may hold references,
    containers) of an ObsPy event class, worked out once per class. A plan
    is published to the cache only when complete, so a call from another
    thread meanwhile works out its own instead of reading a partial one.
    """
    plan = _PLANS.get(cls)
    if plan is None:
        # QuakeML types nest as a tree; a cycle would recurse forever.
        assert cls not in _outer, f"recursive ObsPy event type {cls.__name__}"
        outer = (*_outer, cls)
        refs = tuple(n for n, _ in cls._properties if n in _REFERENCE_TARGETS)
        nested = tuple(
            n
            for n, t in cls._properties
            if isinstance(t, type)
            and hasattr(t, "_properties")
            and any(_plan(t, outer))
        )
        plan = (refs, nested, tuple(cls._containers))
        _PLANS[cls] = plan
    return plan


def _parts(obj):
    """
    ``(attribute, index, object)`` for each object nested in an ObsPy
    ``obj`` that may hold references (``index`` None for a nested
    attribute, else the position in a container): the one traversal that
    walking, sharing and relinking all follow (see `_plan()`).
    """
    _, nested, containers = _plan(type(obj))
    d = obj.__dict__
    for name in nested:
        value = d.get(name)
        if value is not None:
            yield name, None, value
    for name in containers:
        for i, value in enumerate(d.get(name) or ()):
            if hasattr(value, "_properties"):
                yield name, i, value


def _walk_references(obj, bind) -> None:
    """``bind(rid, event list)`` for every reference within ``obj``."""
    d = obj.__dict__
    for name in _plan(type(obj))[0]:
        bind(d.get(name), _REFERENCE_TARGETS[name])
    for _, _, part in _parts(obj):
        _walk_references(part, bind)


def _event_references(event, visit) -> None:
    """``visit(rid, event list)`` for every reference within an ObsPy
    event's objects and its preferred ids."""
    for attr in _RELINK_ORDER:
        for obj in getattr(event, attr):
            _walk_references(obj, visit)
    for name, column in PREFERRED.items():
        visit(getattr(event, column), name)


def _scope_references(event) -> None:
    """Bind the references within ``event`` (arrivals' picks, preferred
    ids, ...) to its objects of their ids, the last of those that repeat an
    id, as ObsPy's ``Event.scope_resource_ids`` scopes them, so that they
    never resolve to an object of another catalog."""
    lookup: dict = {}

    def bind(rid, attr):
        if rid is None:
            return
        table = lookup.get(attr)
        if table is None:
            table = lookup[attr] = {
                o.resource_id.id: o for o in getattr(event, attr) if o.resource_id
            }
        obj = table.get(rid.id)
        if obj is not None:
            _objects.obspy_bind(rid, obj)

    _event_references(event, bind)


def _pin_references(event) -> None:
    """
    Bind each reference of the caller's ObsPy ``event`` to the object it
    resolves to now, before copies with the same ids are made: an unbound
    reference resolves to the newest object with its id, which would
    otherwise become the output's copy.
    """

    def pin(rid, attr):
        if rid is not None:
            rid.get_referred_object()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (ObsPy's "object no longer exists")
        _event_references(event, pin)


#: The event lists in an order in which objects refer only to objects of
#: earlier lists (arrivals, held by origins, to picks; station magnitudes
#: to origins and amplitudes; magnitudes to origins and station
#: magnitudes; focal mechanisms to origins and magnitudes).
_RELINK_ORDER = (
    "picks",
    "amplitudes",
    "origins",
    "station_magnitudes",
    "magnitudes",
    "focal_mechanisms",
)


def _relinked(obj, lookup: dict):
    """
    ``obj`` with its references to ids of ``lookup`` (event list name to
    {id: object}) that resolve to another object replaced by new resource
    ids bound to the object of ``lookup``, on a shallow copy (with copies
    of the nested objects on the way); ``obj`` itself is not changed.
    """
    d = obj.__dict__
    changes: dict[str, Any] = {}
    for name in _plan(type(obj))[0]:
        rid = d.get(name)
        target = None if rid is None else lookup[_REFERENCE_TARGETS[name]].get(rid.id)
        if target is not None and rid.get_referred_object() is not target:
            changes[name] = _objects.rid_for(obj, rid.id)
            _objects.obspy_bind(changes[name], target)
    for name, i, part in _parts(obj):
        new = _relinked(part, lookup)
        if new is part:
            continue
        if i is None:
            changes[name] = new
        else:
            if name not in changes:
                changes[name] = list(d[name])
            changes[name][i] = new
    if not changes:
        return obj
    return _objects.updated(obj, changes)


def _relink(event, updates: dict, force: bool = False) -> None:
    """
    Make the output's references name the output's objects: where
    ``updates`` (from `seis.core._objects.with_ids()`) replace objects
    of the caller's ObsPy ``event`` by copies, every reference to an id of
    the event's objects that resolves to another object than the first
    with that id in the output (the one the tables keep) is bound to that
    object, list by list, on copies of the objects holding them, so the
    caller's objects keep their own references. With ``force``, the
    references of objects that ``updates`` does not replace are checked
    too (an event whose objects were replaced by its ``replace()``).
    """
    if not force and not any(
        any(
            a is not b for a, b in zip(updates[attr], getattr(event, attr), strict=True)
        )
        for attr in _RELINK_ORDER
        if attr in updates
    ):
        return  # (nothing copied: the references stand)
    lookup = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (ObsPy's "object no longer exists")
        for attr in _RELINK_ORDER:
            current = updates.get(attr, getattr(event, attr))
            new = [_relinked(o, lookup) for o in current]
            if any(a is not b for a, b in zip(new, current, strict=True)):
                updates[attr] = new
            lookup[attr] = _first_by_id(o for o in new if o.resource_id is not None)


def _first_by_id(objs) -> dict:
    """
    {id: object} of ``objs``, the first of those that repeat an id: the one
    the tables keep (see `_finish()`).
    """
    out = {}
    for o in objs:
        out.setdefault(o.resource_id.id, o)
    return out


def _bind_references(event, updates: dict, added: dict) -> None:
    """
    Bind every reference within the new ObsPy objects (arrivals' picks, a
    moment tensor's origin, ...) and the new preferred ids to the objects
    of ``event`` they name, so that they never resolve to an object of
    another catalog with the same id.
    """
    lookup = {}

    def bind(rid, attr):
        if rid is None:
            return
        table = lookup.get(attr)
        if table is None:
            table = lookup[attr] = _first_by_id(
                o for o in getattr(event, attr) if o.resource_id
            )
        obj = table.get(rid.id)
        if obj is not None:
            _objects.obspy_bind(rid, obj)

    for objs in added.values():
        for obj in objs:
            _walk_references(obj, bind)
    for name, column in PREFERRED.items():
        if column in updates:
            bind(updates[column], name)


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
    event and its copy share one. Pass it as ``stream=`` to a program's
    ``_arrays`` function to draw as the program does from event tables.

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
    from seis import core, examples
    from seis.core import tables

    t = core.to_tables(examples.load().catalog)
    tables.stream_ids(t)[:2]
    ```
    """
    events, picks = tables.events, tables.picks
    position = pd.Index(events["event_id"]).get_indexer(picks["event_id"])
    digests = _pick_digests(picks, position, len(events))
    return np.array(
        [int.from_bytes(d, "little", signed=True) for d in digests], dtype=np.int64
    )


__all__ = [
    "ESSENTIAL_TIMES",
    "PICK_TABLES",
    "EventTables",
    "attach",
    "check_input",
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
    "to_obspy",
    "to_pydantic",
    "to_tables",
    "update_children",
]
