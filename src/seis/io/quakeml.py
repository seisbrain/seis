"""
QuakeML 1.2 event files, read and written by seis's Rust reader and
writer (`seis._seis.quakeml`).

`read_quakeml()` returns the catalog ObsPy's ``obspy.read_events`` reads,
as a frozen ObsPy catalog (`seis.core`): every element and attribute of
QuakeML's basic event description, the elements and attributes of other
namespaces in ``extra`` (as ObsPy keeps them), ObsPy's warnings and its
errors. `write_quakeml()` writes the QuakeML ObsPy's writer writes, of an
ObsPy catalog, event tables or a pydantic catalog. ``sio.read_events``
(into event tables) and ``sio.write_events`` read and write QuakeML with the
same reader and writer. Only an ObsPy catalog, as input or result, and
``legacy_obspy=True``, which runs ObsPy's own reader or writer, need ObsPy.
The few differences from ObsPy are listed in the I/O About note.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping
from uuid import uuid4

import numpy as np

from seis._seis import quakeml as _q
from seis.core import _objects
from seis.core._keys import is_event, is_obspy
from seis.core._objects import kit, paused_gc
from seis.core._optional import import_obspy
from seis.core.times import ExactTime, text_ns
from seis.io._format import Format
from seis.io._source import Source, open_source, write_bytes

__all__ = ["read_quakeml", "write_quakeml"]

#: The classes of the store, in the order the reader builds them (children
#: first): ``(key, ObsPy class, has extra, columns)``, each column
#: ``(attribute, conversion, child class index, element name)``.
_SCHEMA = _q.SCHEMA
_INDEX = {key: i for i, (key, *_) in enumerate(_SCHEMA)}
_CATALOG = _INDEX["Catalog"]
_EVENT = _INDEX["Event"]
_ERRORS = {_INDEX["Error"], _INDEX["IntError"]}
_I64 = (-(2**63), 2**63 - 1)


def _not_converted(text, to) -> None:
    warnings.warn(
        f"Could not convert {text} to type {to}. Returning None.", stacklevel=2
    )


def _float(text: str, cls: str, attr: str, setter: bool = False):
    """``float()`` of text the Rust reader left to Python, as ObsPy
    converts it (``setter``: in the attribute's setter, which raises)."""
    try:
        value = float(text)
    except ValueError:
        if setter:
            raise
        _not_converted(text, float)
        return None
    if cls != "QuantityError" and (value != value or abs(value) == float("inf")):
        # (A setter's check; a QuantityError holds any float.)
        raise ValueError(
            f"On {cls} object: Value '{value}' for '{attr}' is not a finite "
            "floating point value."
        )
    return value


def _int(text: str):
    try:
        return int(text)
    except ValueError:
        _not_converted(text, int)
        return None


def _plane(text: str):
    try:
        return int(text)
    except ValueError:
        return None


def _time(text: str) -> ExactTime | None:
    ns = text_ns(text)
    if ns is None:
        _not_converted(text, "<class 'obspy.core.utcdatetime.UTCDateTime'>")
        return None
    return ExactTime(ns)


def _enum_text(enum: str) -> str:
    """ObsPy's text of an enumeration: its values, those in the middle left
    out of a long one."""
    values = [f'"{v.lower()}"' for v in _q.ENUMERATIONS[enum]]
    text, n = ", ".join(values), len(values)
    while len(text) > 100:
        n -= 1
        text = ", ".join([*values[:n], "...", *values[-n:]])
    return f"Enum([{text}])"


def _warn_enum(attr: str, value: str, enum: str) -> None:
    warnings.warn(
        f'Setting attribute "{attr}" failed. Value "{value}" could not be '
        f'converted to type "{_enum_text(enum)}". The attribute '
        f'"{attr}" will not be set and will be missing in the resulting '
        "object.",
        stacklevel=3,
    )


def _warn_event_type(value: str) -> None:
    warnings.warn(
        f"Event type '{value}' does not comply with QuakeML standard -- "
        "event will be ignored.",
        UserWarning,
        stacklevel=3,
    )


#: The converters of deferred text by column conversion: ObsPy's (with
#: its warnings, or its errors for a setter's conversion).
_CONVERTERS = {
    "float": lambda v, cls, attr: _float(v, cls, attr),
    "setter_float": lambda v, cls, attr: _float(v, cls, attr, setter=True),
    "int": lambda v, cls, attr: _int(v),
    "plane": lambda v, cls, attr: _plane(v),
    "time": lambda v, cls, attr: ExactTime(v) if type(v) is int else _time(v),
}
_CONVS = [{a: conv for a, conv, _, _ in cols} for _, _, _, cols in _SCHEMA]


def _resolve(store: dict) -> None:
    """
    Give the reader's warnings and convert the text it left to Python (each
    column's ``deferred`` dict, in place) as ObsPy converts it, with its
    warnings and errors, in document order; then the times beyond 64-bit
    nanoseconds.
    """
    tables = store["tables"]
    for w in store["warnings"]:
        kind = w[0]
        if kind == "deferred":
            _, i, attr, row = w
            deferred = tables[i][attr][2]
            deferred[row] = _CONVERTERS[_CONVS[i][attr]](
                deferred[row], _SCHEMA[i][1], attr
            )
        elif kind == "enum":
            _warn_enum(*w[1:])
        else:
            _warn_event_type(w[1])
    for (_, _, _, cols), t in zip(_SCHEMA, tables, strict=True):
        for attr, conv, _, _ in cols:
            if conv == "time" and t[attr][2]:
                deferred = t[attr][2]
                for r, v in deferred.items():
                    if type(v) is int:
                        deferred[r] = ExactTime(v)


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
    """The objects of a store, class by class: frozen ObsPy objects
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
        if rows is not None:
            out: list = [None] * self.store["tables"][i]["__rows__"]
            for r, o in zip(rows, objs, strict=True):
                out[r] = o
            objs = out
        self.objects[i] = objs

    def events(self) -> list:
        """The events of the catalog."""
        for i in range(len(_SCHEMA)):
            if i != _CATALOG:
                self.build(i)
        return self.objects[_EVENT]

    def catalog(self):
        """The ObsPy catalog, built as ObsPy's reader builds it."""
        from obspy.core.event import ResourceIdentifier

        from seis.core import _frozen
        from seis.core._obspy import frozen_rids, obspy_bind, obspy_rid

        self.events()
        _, _, _, cols = _SCHEMA[_CATALOG]
        t = self.store["tables"][_CATALOG]
        values = {a: self.column(a, c, ch, t[a])[0] for a, c, ch, _ in cols}
        rid = values.pop("resource_id")
        if rid is None:  # (ObsPy's Catalog makes one)
            rid = frozen_rids([obspy_rid(ResourceIdentifier().id)])[0]
        if values.get("creation_info") is None:
            values["creation_info"] = self.k.new("CreationInfo")
        nsmap = {p or None: uri for p, uri in self.store["nsmap"]}
        cat = _frozen.Catalog.__new__(_frozen.Catalog)
        d = cat.__dict__
        d["events"] = _frozen.FrozenList(values.pop("events"))
        d["comments"] = _frozen.FrozenList(values.pop("comments"))
        d["resource_id"] = rid
        d.update(values)
        d["nsmap"] = _frozen.freeze(nsmap)
        r = t["__extra__"][0]
        if r is not None:
            d["extra"] = self.extra(*r)
        obspy_bind(rid, cat)
        return cat


def _obspy_read(src: Source):
    import io

    from seis.core import _frozen

    data = io.BytesIO(src.data())
    return _frozen.freeze(import_obspy().read_events(data, "QUAKEML"))


def _read_catalog(src: Source, legacy_obspy: bool = False):
    store = None if legacy_obspy else _store(src)
    if store is None:
        return _obspy_read(src)
    with paused_gc():
        return _Builder(store, "obspy").catalog()


def read_quakeml(source=None, *, text=None, legacy_obspy: bool = False):
    """
    Read a QuakeML 1.2 file as the catalog ObsPy reads.

    The catalog equals ``obspy.read_events(source)``'s, frozen (see
    `seis.core`): the same objects, ``extra``, resource ids, references
    and warnings. One difference: a time with a space and a time zone
    (``2020-01-01 12:00:00-05:00``), which ObsPy drops or reads wrongly, is
    the time it says. Events are read in parallel for large files.

    Parameters
    ----------
    source : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a binary file object (compressed or not).
    text : str, optional
        QuakeML text to read instead of ``source``.
    legacy_obspy : bool, default False
        Read with ObsPy's reader instead (the frozen form of its catalog).

    Returns
    -------
    obspy.core.event.Catalog
        A frozen ObsPy catalog.

    Raises
    ------
    ValueError
        If the content is not well-formed XML, not QuakeML, or holds a
        value ObsPy refuses (a non-finite number, two creation infos).

    Examples
    --------
    ```python
    from seis.io.quakeml import read_quakeml

    catalog = read_quakeml("events.xml")
    ```
    """
    return _read_catalog(open_source(source, text=text), legacy_obspy)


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


def _plain_catalog(obj):
    """The plain catalog (`seis.core._objects.PlainKit`) of event tables or a
    pydantic catalog or event: the objects `seis.core.to_catalog()` makes of
    it, without ObsPy."""
    from seis.core.tables import events_of, object_kind, to_tables

    k = kit("plain")
    if object_kind(obj) == "tables":
        return _objects.build_catalog(to_tables(obj), "plain")
    events = events_of(obj)
    events, _, _ = _objects.convert_events(events, _objects.event_keys(events), k)
    attributes = {} if is_event(obj) else _objects.catalog_attributes(obj, k)
    return k.catalog(events, **attributes)


def quakeml_bytes(catalog, legacy_obspy: bool = False) -> bytes:
    """The QuakeML file of an ObsPy catalog (frozen or not), event tables or a
    pydantic catalog or event, as ObsPy's writer writes it."""
    if legacy_obspy:
        from seis.core import _frozen
        from seis.core.tables import to_obspy
        from seis.io._obspy import obspy_bytes

        given = is_obspy(catalog, "Catalog", "Event")
        copy = _frozen.thaw(catalog) if given else to_obspy(catalog)
        return obspy_bytes(copy, "QUAKEML", "events", {})
    with paused_gc():
        if is_obspy(catalog, "Event"):  # (as ObsPy's Event.write)
            from obspy.core.event import Catalog

            catalog = Catalog(events=[catalog])
        elif not is_obspy(catalog, "Catalog"):
            catalog = _plain_catalog(catalog)
        return _q.write(_Store().store(catalog))


def write_quakeml(catalog, path, *, legacy_obspy: bool = False) -> None:
    """
    Write events as QuakeML 1.2, as ObsPy's writer writes them.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        An ObsPy catalog or event (frozen or not), event tables or a
        pydantic catalog or event. Only the first kind needs ObsPy.
    path : str, os.PathLike or file object
        A path, written atomically and compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix, or a binary file object.
    legacy_obspy : bool, default False
        Write with ObsPy's writer instead.

    Raises
    ------
    ValueError
        If the catalog holds text XML cannot hold, or an ``extra`` item
        with a bad name or namespace.
    """
    write_bytes(path, quakeml_bytes(catalog, legacy_obspy))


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


def read_tables(src: Source, legacy_obspy: bool = False):
    """
    The event tables of a QuakeML source: those of
    ``to_tables(read_quakeml(src), need_origin=False)``, read from the
    store's arrays without ObsPy and without building objects (except those
    of the ``objects`` columns, and every event when one has no resource
    id).
    """
    from seis.core.tables import tables_of_columns, to_tables
    from seis.io._quakeml_tables import tables_columns

    store = None if legacy_obspy else _store(src)
    if store is None:
        return to_tables(_obspy_read(src), need_origin=False)
    with paused_gc():
        builder = _Builder(store, "plain")
        columns = tables_columns(store, _SCHEMA, builder)
        if columns is None:
            columns = _objects.read_events(builder.events())
        return tables_of_columns(columns, need_origin=False)


def _read(src: Source, kind: str, legacy_obspy: bool = False):
    return read_tables(src, legacy_obspy)


def _write(data, dest, kind: str, legacy_obspy: bool = False) -> None:
    write_quakeml(data, dest, legacy_obspy=legacy_obspy)


def _sniff(src: Source, kind: str | None) -> bool:
    from seis.io._obspy import xml_root

    return xml_root(src) == "quakeml"


_FORMATS = (
    Format(
        name="quakeml",
        module="seis.io.quakeml",
        description="QuakeML 1.2 event files",
        reads=("events",),
        writes=("events",),
        read=_read,
        write=_write,
        sniff=_sniff,
        extensions=(".xml", ".qml", ".quakeml"),
        read_options=("legacy_obspy",),
        write_options=("legacy_obspy",),
    ),
)
