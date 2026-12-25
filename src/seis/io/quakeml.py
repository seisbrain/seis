"""
QuakeML 1.2 event files, read and written by seis's Rust reader and
writer (`seis._seis.quakeml`).

`read_quakeml()` returns the catalog ObsPy's ``obspy.read_events`` reads,
as an ObsPy catalog: every element and attribute of
QuakeML's basic event description, the elements and attributes of other
namespaces in ``extra`` (as ObsPy keeps them). ``sio.read_events`` (into event
tables) uses the same reader, and ``sio.write_events`` writes what ObsPy's
writer writes. Only an ObsPy catalog, as input or result, needs ObsPy.
The few differences from ObsPy are listed in the I/O About note.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping
from uuid import uuid4

import numpy as np

from seis._optional import import_obspy
from seis._seis import quakeml as _q
from seis.core import _objects, _warn
from seis.core._keys import is_obspy
from seis.core._objects import kit, paused_gc
from seis.core.times import _NAT, ExactTime, text_ns
from seis.io._format import Format
from seis.io._source import Source, open_source, write_bytes
from seis.warnings import AdjustedWarning

__all__ = ["read_quakeml"]

#: The classes of the store, in the order the reader builds them (children
#: first): ``(key, ObsPy class, has extra, columns)``, each column
#: ``(attribute, conversion, child class index, element name)``.
_SCHEMA = _q.SCHEMA
_INDEX = {key: i for i, (key, *_) in enumerate(_SCHEMA)}
_CATALOG = _INDEX["Catalog"]
_EVENT = _INDEX["Event"]
_ERRORS = {_INDEX["Error"], _INDEX["IntError"]}
_I64 = (-(2**63), 2**63 - 1)


def _resolve(store: dict) -> None:
    """Read the times that the reader left as text, and those beyond 64-bit
    nanoseconds (the ``deferred`` dicts of the columns, in place), and name the
    values that are none, as the format does not allow them."""
    tables = store["tables"]
    for (_, _, _, cols), t in zip(_SCHEMA, tables, strict=True):
        for deferred in (t[a][2] for a, conv, _, _ in cols if conv == "time"):
            for r, v in (deferred or {}).items():
                ns = v if type(v) is int else text_ns(v)
                deferred[r] = None if ns is None else ExactTime(ns)
    bad = [
        f"{name} {value!r}" + (f" of {of}" if of else "")
        for name, value, of, time in store["noted"]
        if time is None or tables[time[0]][time[1]][2][time[2]] is None
    ]
    _warn.warn_events(
        AdjustedWarning,
        "are not what the file format allows and are read as missing",
        bad,
        noun="value(s)",
    )


def _rows_of(t: dict, cols, rows: list[int]) -> dict:
    """The rows ``rows`` of a store table (`_SCHEMA` columns ``cols``)."""
    at = np.array(rows, dtype=np.int64)
    out = {"__rows__": len(rows), "__extra__": [t["__extra__"][r] for r in rows]}
    for attr, conv, _, _ in cols:
        col = t[attr]
        if conv in ("text", "bool", "rid"):
            out[attr] = [col[r] for r in rows]
        elif conv == "child":
            out[attr] = col[at]
        elif conv == "list":
            out[attr] = (col[0][at], col[1][at])
        else:
            values, missing, deferred = col
            if deferred:
                pos = {r: p for p, r in enumerate(rows)}
                deferred = {pos[r]: v for r, v in deferred.items() if r in pos}
            out[attr] = (values[at], missing[at], deferred or None)
    return out


class _Builder:
    """The objects of a store, class by class: ObsPy objects
    (``kind`` "obspy") or plain ones (`seis.core._objects.PlainKit`)."""

    def __init__(self, store: dict, kind: str):
        self.k = kit(kind)
        self.store = store
        self.objects: list[list] = [[] for _ in _SCHEMA]
        e = store["extras"]
        self.ex = (
            e["name"],
            e["namespace"],
            e["attribute"],
            e["text"],
            e["nested"],
            e["attrib"],
        )

    def extra(self, start: int, n: int):
        """The ``extra`` of items ``start`` to ``start + n``."""
        names, namespaces, attribute, text, nested, attrib = self.ex
        new = self.k.attribs
        out = {}
        for i in range(start, start + n):
            item = {"value": text[i], "namespace": namespaces[i]}
            if attribute[i]:
                item["type"] = "attribute"
            else:
                if nested[i] is not None:
                    item["value"] = self.extra(*nested[i])
                if attrib[i] is not None:
                    item["attrib"] = new(**dict(attrib[i]))
            out[names[i]] = new(**item)
        return new(**out)

    def column(self, attr: str, conv: str, child, values) -> list:
        """A reader column (`seis._seis.quakeml`, deferred values
        `_resolve()`) as the values of the objects' attribute ``attr``."""
        if conv == "rid":
            return self.k.rids(values)
        if conv == "child":
            objs = self.objects[child]
            return [None if v < 0 else objs[v] for v in values.tolist()]
        if conv == "list":
            objs = self.objects[child]
            starts, counts = values
            return [
                objs[s : s + n]
                for s, n in zip(starts.tolist(), counts.tolist(), strict=True)
            ]
        if conv in ("text", "bool"):
            return values
        array, missing, deferred = values
        out: list
        if missing.all():
            out = [None] * len(array)
        else:
            out = array.tolist()
            if conv == "time":
                out = [self.k.exact(v) for v in out]
            if missing.any():
                for i in np.flatnonzero(missing).tolist():
                    out[i] = None
        if deferred:
            for i, v in deferred.items():
                out[i] = self.k.exact(v.ns) if type(v) is ExactTime else v
        return out

    def build(self, i: int, rows: list[int] | None = None) -> None:
        """Build the objects of class ``i`` (its children built), or of its
        ``rows`` only (the others None)."""
        _key, name, has_extra, cols = _SCHEMA[i]
        t = self.store["tables"][i]
        if not t["__rows__"]:
            return
        if rows is not None:
            t = _rows_of(t, cols, rows)
        columns = {a: self.column(a, c, ch, t[a]) for a, c, ch, _ in cols}
        if i in _ERRORS:
            error, names = self.k.error, tuple(columns)
            objs = [
                error(**dict(zip(names, row, strict=True)))
                for row in zip(*columns.values(), strict=True)
            ]
        else:
            objs = self.k.new_each(name, columns)
        if has_extra:
            for obj, r in zip(objs, t["__extra__"], strict=True):
                if r is not None:
                    obj.__dict__["extra"] = self.extra(*r)
        if i == _EVENT:
            for event in objs:
                event.__dict__["_format"] = "QUAKEML"  # (as obspy.read_events)
                self.k.finish_event(event)
        if rows is not None:  # (beside those built before)
            held: list = self.objects[i] or [None] * self.store["tables"][i]["__rows__"]
            for r, o in zip(rows, objs, strict=True):
                held[r] = o
            objs = held
        self.objects[i] = objs

    def events(self) -> list:
        """The events of the catalog."""
        for i in range(len(_SCHEMA)):
            if i != _CATALOG:
                self.build(i)
        return self.objects[_EVENT]

    def catalog(self):
        """The ObsPy catalog, built as ObsPy's reader builds it."""
        from obspy.core.event import Catalog, ResourceIdentifier

        from seis.core._obspy import obspy_bind, obspy_rid

        self.events()
        _, _, _, cols = _SCHEMA[_CATALOG]
        t = self.store["tables"][_CATALOG]
        values = {a: self.column(a, c, ch, t[a])[0] for a, c, ch, _ in cols}
        rid = values.pop("resource_id")
        if rid is None:  # (ObsPy's Catalog makes one)
            rid = obspy_rid(ResourceIdentifier().id)
        if values.get("creation_info") is None:
            values["creation_info"] = self.k.new("CreationInfo")
        cat = Catalog.__new__(Catalog)
        d = cat.__dict__
        d["resource_id"] = rid
        d.update(values)
        d["nsmap"] = {p or None: uri for p, uri in self.store["nsmap"]}
        r = t["__extra__"][0]
        if r is not None:
            d["extra"] = self.extra(*r)
        obspy_bind(rid, cat)
        return cat


class _View:
    """
    Objects of one class of a builder's store, not built: the rows of its table
    (-1: none), whose attributes `seis.core._objects.read_events()` reads as
    columns.
    """

    def __init__(self, builder: _Builder, cls: int, rows: np.ndarray):
        self.b, self.cls, self.rows = builder, cls, rows
        self.t = builder.store["tables"][cls]
        self.kinds = {a: (conv, ch) for a, conv, ch, _ in _SCHEMA[cls][3]}

    def __len__(self) -> int:
        return len(self.rows)

    def items(self, attr: str) -> tuple[_View, np.ndarray]:
        """The objects of a list attribute (of rows that are there), and how many
        each object holds."""
        starts, counts = self.t[attr]
        s, n = starts[self.rows], counts[self.rows]
        rows = np.repeat(s - np.cumsum(n) + n, n) + np.arange(n.sum())
        return _View(self.b, self.kinds[attr][1], rows), n

    def get(self, attr: str):
        """The attribute of each object: a list, an array, or the view of a
        child."""
        conv, child = self.kinds[attr]
        if conv == "list":
            objs, n = self.items(attr)
            return _objects.cut(objs.objects(), n)
        if not self.t["__rows__"]:
            none = [None] * len(self)
            return _View(self.b, child, self.rows) if conv == "child" else none
        col, none = self.t[attr], self.rows < 0
        if conv == "child":
            return _View(self.b, child, np.where(none, -1, col[self.rows]))
        if conv not in ("rid", "text", "bool"):
            values, missing, deferred = col
            values, gone = values[self.rows], missing[self.rows] | none
            if conv != "time":
                return np.where(gone, np.nan, values.astype(np.float64))
            if not deferred and not (values[~gone] == _NAT).any():
                return np.where(gone, _NAT, values).view("datetime64[ns]")
            col = self.b.column(attr, conv, child, col)
        if np.array_equal(self.rows, np.arange(len(col))):  # (mostly)
            return col
        return [None if r < 0 else col[r] for r in self.rows.tolist()]

    def extras(self) -> list:
        """The ``extra`` of each object (None for none)."""
        found = [self.t["__extra__"][r] for r in self.rows.tolist()]
        return [None if x is None else self.b.extra(*x) for x in found]

    def objects(self) -> list:
        """The objects themselves, built with their children."""
        rows = self.rows[self.rows >= 0]
        if len(rows):
            held = _View(self.b, self.cls, rows)
            for attr, (conv, _) in self.kinds.items():
                if conv == "child":
                    held.get(attr).objects()
                elif conv == "list":
                    held.items(attr)[0].objects()
            self.b.build(self.cls, rows.tolist())
        made = self.b.objects[self.cls]
        return [None if r < 0 else made[r] for r in self.rows.tolist()]


def _obspy_read(src: Source):
    import io

    return import_obspy().read_events(io.BytesIO(src.data()), "QUAKEML")


def _read_catalog(src: Source):
    store = _store(src)
    if store is None:
        return _obspy_read(src)
    with paused_gc():
        return _Builder(store, "obspy").catalog()


def read_quakeml(path=None, *, text=None):
    """
    Read a QuakeML 1.2 file as an ObsPy catalog.

    The objects, ``extra``, resource ids and references are those of
    ``obspy.read_events(path)``, but for two differences. Values that the
    format does not allow (a latitude of ``35,1``, an event type of ``quarry``)
    are read as missing, and one `seis.warnings.AdjustedWarning` names them. A
    time with a space and a time zone (``2020-01-01 12:00:00-05:00``), which
    ObsPy drops or reads wrongly, is the time it says. Events are read in
    parallel for large files.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a binary file object (compressed or not).
    text : str, optional
        QuakeML text to read instead of ``path``.

    Returns
    -------
    obspy.core.event.Catalog
        An ObsPy catalog.

    Raises
    ------
    ValueError
        If the content is not well-formed XML, not QuakeML, or holds two
        creation infos.

    Examples
    --------
    ```python
    from seis.io.quakeml import read_quakeml

    cat = read_quakeml("events.xml")
    ```
    """
    return _read_catalog(open_source(path, text=text))


#: A QuakeML resource id (ObsPy's check of one,
#: ``ResourceIdentifier.get_quakeml_uri_str``).
_URI = re.compile(
    r"^(smi|quakeml):[\w\d][\w\d\-\.\*\(\)_~']{2,}/"
    r"[\w\d\-\.\*\(\)_~'][\w\d\-\.\*\(\)\+\?_~'=,;#/&]*$"
)


def _uri(rid: str) -> str | None:
    """The QuakeML resource id ObsPy writes for the id ``rid``: ``rid``, or
    ``smi:local/<rid>`` (a new random id for a blank one); None if neither is
    one."""
    if not rid.strip():
        rid = str(uuid4())
    return next((x for x in (rid, f"smi:local/{rid}") if _URI.match(x)), None)


class _Store:
    """A store (`seis._seis.quakeml`) of ObsPy or plain objects, filled object
    by object as ObsPy's writer walks them."""

    def __init__(self):
        self.tables = [
            {**{a: [] for a, *_ in cols}, "__extra__": []} for _, _, _, cols in _SCHEMA
        ]
        self.items = {
            k: []
            for k in ("name", "namespace", "attribute", "text", "nested", "attrib")
        }
        self._ids: dict[str, str] = {}
        self._plans = [
            [
                (a, self._converter(a, conv, ch), self.tables[i][a])
                for a, conv, ch, _ in cols
            ]
            for i, (_, _, _, cols) in enumerate(_SCHEMA)
        ]

    def uri(self, rid) -> str:
        """ObsPy's writer's text of a resource id (``Pickler._id``), with
        its warning for an id that is not a QuakeML URI (each time, as
        ObsPy warns)."""
        key = rid.id
        out = self._ids.get(key)
        if out is None:
            out = _uri(key)
            if out is None:
                warnings.warn(
                    f"'{key}' is not a valid QuakeML URI. It will be in the final "
                    "file but note that the file will not be a valid QuakeML file.",
                    stacklevel=2,
                )
                return key
            if key:  # (an empty id gets a new random one each time)
                self._ids[key] = out
        return out

    def _converter(self, attr: str, conv: str, child):
        """The function giving the store's value of a column's value (not
        None)."""
        uri, add = self.uri, self.add
        if conv == "rid":
            if attr == "station_magnitude_id":
                return lambda v: v.id  # (ObsPy writes the id as it is)
            text = lambda v: uri(v) if hasattr(v, "id") else str(v)  # noqa: E731
            if attr == "resource_uri":
                return lambda v: text(v) if getattr(v, "id", v) else None
            return text
        if conv == "child":
            return lambda v: add(child, v)
        if conv == "list":
            return lambda v: self._list(child, v)
        # (Values the store's columns do not hold, such as an integer in a
        # float column or an integer beyond 64 bits, are written as the text
        # ObsPy writes, ``str(value)``.)
        if conv in ("float", "setter_float"):
            return lambda v: v if type(v) is float else str(v)
        if conv in ("int", "plane"):
            return lambda v: v if type(v) is int and _I64[0] <= v <= _I64[1] else str(v)
        if conv == "time":
            return lambda v: (v.ns, v.precision) if 0 <= v.precision <= 9 else str(v)
        if conv == "bool":
            return bool
        return format

    def _list(self, child: int, v) -> tuple[int, int]:
        rows = [self.add(child, x) for x in v]
        if not rows:
            return (0, 0)
        assert rows == list(range(rows[0], rows[0] + len(rows)))
        return (rows[0], len(rows))

    def add(self, i: int, obj) -> int:
        """Add ``obj`` of class ``i`` (its children first); its row."""
        get = obj.__dict__.get
        plan = self._plans[i]
        values = []
        for a, fn, _ in plan:
            v = get(a)
            values.append(None if v is None else fn(v))
        extra = get("extra")
        r = self.extra(extra) if extra else None
        t = self.tables[i]
        row = len(t["__extra__"])
        for (_, _, col), v in zip(plan, values, strict=True):
            col.append(v)
        t["__extra__"].append(r)
        return row

    def extra(self, extra: Mapping):
        """Add the items of an ``extra`` (consecutive, nested ones after);
        their range."""
        it = self.items
        start = len(it["name"])
        entries = list(extra.items())
        for col in it.values():
            col.extend([None] * len(entries))
        for j, (key, item) in enumerate(entries):
            i = start + j
            value = item["value"]
            kind = item.get("type", "element")
            it["name"][i] = key
            it["namespace"][i] = "{}".format(item["namespace"])
            attrib = item.get("attrib") or {}
            it["attrib"][i] = (
                [(str(a), str(b)) for a, b in attrib.items()] if attrib else None
            )
            if kind.lower() in ("attribute", "attrib"):
                it["attribute"][i] = True
                it["text"][i] = str(value)
                continue
            if kind.lower() != "element":
                raise ValueError(
                    f"Invalid 'type' for custom QuakeML item: '{kind}'. Should be "
                    "either 'element' or 'attribute' or left empty."
                )
            it["attribute"][i] = False
            if isinstance(value, Mapping):
                it["nested"][i] = self.extra(value)
            elif isinstance(value, bool):
                it["text"][i] = str(value).lower()
            elif value is not None:
                it["text"][i] = f"{value}"
        return (start, len(entries))

    def store(self, catalog) -> dict:
        self.add(_CATALOG, catalog)
        nsmap = dict(getattr(catalog, "nsmap", None) or {})
        return {
            "tables": self.tables,
            "extras": self.items,
            "nsmap": [("" if p is None else p, uri) for p, uri in nsmap.items()],
            "warnings": [],
        }


def quakeml_bytes(catalog) -> bytes:
    """The QuakeML file of an ObsPy catalog or event, or of event tables (of the
    objects `seis.core.to_catalog()` makes of them, without ObsPy), as ObsPy's
    writer writes it."""
    from seis.core.tables import to_tables

    with paused_gc():
        if is_obspy(catalog, "Event"):  # (as ObsPy's Event.write)
            from obspy.core.event import Catalog

            catalog = Catalog(events=[catalog])
        elif not is_obspy(catalog, "Catalog"):
            catalog = _objects.build_catalog(to_tables(catalog), "plain")
        return _q.write(_Store().store(catalog))


def _store(src: Source):
    """The store of a QuakeML source, its deferred values resolved, or None
    for a document the Rust reader leaves to ObsPy (an error if it is not
    installed)."""
    from seis.io._obspy import require

    try:
        store = _q.read(src.data())
    except ValueError as e:
        if str(e).startswith("unsupported QuakeML"):
            require(f"{src.name}: {e}")
            return None
        raise ValueError(f"{src.name}: not readable as QuakeML: {e}") from None
    _resolve(store)
    return store


def read_tables(src: Source):
    """
    The event tables of a QuakeML source: those of
    ``to_tables(read_quakeml(src))``, read from the store's arrays without
    ObsPy and without building objects (except those of the ``objects``
    columns).
    """
    from seis.core.tables import tables_of_columns, to_tables

    store = _store(src)
    if store is None:
        return to_tables(_obspy_read(src))
    with paused_gc():
        catalog = _View(_Builder(store, "plain"), _CATALOG, np.zeros(1, np.int64))
        try:
            columns = _objects.read_events(catalog.items("events")[0])
        except ValueError as e:  # (an object without a resource id)
            raise ValueError(f"{src.name}: {e}") from None
        return tables_of_columns(columns)


def _read(src: Source, kind: str):
    return read_tables(src)


def _write(data, dest, kind: str) -> None:
    write_bytes(dest, quakeml_bytes(data))


def _sniff(src: Source) -> bool:
    from seis.io._obspy import xml_root

    return xml_root(src) == "quakeml"


_FORMATS = (
    Format(
        name="quakeml",
        description="QuakeML 1.2 event files",
        reads=("events",),
        writes=("events",),
        read=_read,
        write=_write,
        sniff=_sniff,
        extensions=(".xml", ".qml", ".quakeml"),
    ),
)
