"""
QuakeML 1.2 event files, read and written by seis's Rust reader and
writer (`seis._seis.quakeml`).

`read_quakeml()` returns the catalog ObsPy's ``obspy.read_events`` reads,
as a frozen ObsPy catalog (`seis.core`): every element and attribute of
QuakeML's basic event description, the elements and attributes of other
namespaces in ``extra`` (as ObsPy keeps them), ObsPy's warnings and its
errors. `write_quakeml()` writes the QuakeML ObsPy's writer writes.
``sio.read_events`` and ``sio.write_events`` read and write QuakeML
through them. ``legacy_obspy=True`` runs ObsPy's own reader or writer
instead. The few differences from ObsPy are listed in the I/O About note.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping

from obspy import UTCDateTime
from obspy.core.event import ResourceIdentifier as _RID
from obspy.core.event import header as _header

from seis._seis import quakeml as _q
from seis.core import _frozen
from seis.core._objects import frozen_rids, kit, obspy_bind, obspy_rid, paused_gc
from seis.io._format import Format
from seis.io._source import Source, open_source, write_bytes

#: The classes of the store, in the order the reader builds them (children
#: first): ``(key, ObsPy class, has extra, columns)``, each column
#: ``(attribute, conversion, child class index, element name)``.
_SCHEMA = _q.SCHEMA
_INDEX = {key: i for i, (key, *_) in enumerate(_SCHEMA)}
_CATALOG = _INDEX["Catalog"]
_EVENT = _INDEX["Event"]
_ERRORS = {_INDEX["Error"], _INDEX["IntError"]}


def _not_converted(text, to) -> None:
    warnings.warn(f"Could not convert {text} to type {to}. Returning None.")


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
    if value != value or value in (float("inf"), float("-inf")):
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


def _time(text: str):
    try:
        return UTCDateTime(text)
    except Exception:  # (UTCDateTime raises several kinds)
        _not_converted(text, UTCDateTime)
        return None


def _warn(found: list) -> None:
    """ObsPy's warnings of the values its reader drops."""
    for w in found:
        if w[0] == "enum":
            _, attr, value, enum = w
            warnings.warn(
                f'Setting attribute "{attr}" failed. Value "{value}" could not be '
                f'converted to type "{getattr(_header, enum)}". The attribute '
                f'"{attr}" will not be set and will be missing in the resulting '
                "object."
            )
        else:
            warnings.warn(
                f"Event type '{w[1]}' does not comply with QuakeML standard -- "
                "event will be ignored.",
                UserWarning,
            )


class _Builder:
    """Frozen ObsPy objects of a store, class by class."""

    def __init__(self, store: dict):
        self.k = kit("obspy")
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
        self.attribs = self.k._attribs

    def extra(self, start: int, n: int):
        """The ``extra`` of items ``start`` to ``start + n``."""
        names, namespaces, attribute, text, nested, attrib = self.ex
        new = self.attribs
        out = new()
        d = out.__dict__
        for i in range(start, start + n):
            if attribute[i]:
                d[names[i]] = new(
                    value=text[i], namespace=namespaces[i], type="attribute"
                )
                continue
            sub = nested[i]
            value = text[i] if sub is None else self.extra(*sub)
            item = new(value=value, namespace=namespaces[i])
            if attrib[i] is not None:
                item.__dict__["attrib"] = new(**dict(attrib[i]))
            d[names[i]] = item
        return out

    def column(self, cls: str, attr: str, conv: str, child, values: list) -> list:
        k = self.k
        if conv == "rid":
            return k.rids(values)
        if conv == "child":
            objs = self.objects[child]
            return [None if v is None else objs[v] for v in values]
        if conv == "list":
            objs = self.objects[child]
            frozen, empty = _frozen.FrozenList, _frozen.EMPTY
            return [frozen(objs[s : s + n]) if n else empty for s, n in values]
        if conv == "time":
            return [
                v
                if v is None
                else _time(v)
                if type(v) is str
                else UTCDateTime(ns=v)
                for v in values
            ]
        if conv in ("float", "setter_float"):
            setter = conv == "setter_float"
            return [
                _float(v, cls, attr, setter) if type(v) is str else v for v in values
            ]
        if conv == "int":
            return [_int(v) if type(v) is str else v for v in values]
        if conv == "plane":
            return [_plane(v) if type(v) is str else v for v in values]
        return values  # (text, bool)

    def build(self, i: int) -> None:
        key, name, has_extra, cols = _SCHEMA[i]
        t = self.store["tables"][i]
        if not t["__rows__"]:
            return
        columns = {a: self.column(name, a, c, ch, t[a]) for a, c, ch, _ in cols}
        if i in _ERRORS:
            error, names = self.k._error, tuple(columns)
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
        self.objects[i] = objs

    def catalog(self):
        """The catalog, built as ObsPy's reader builds it."""
        for i in range(len(_SCHEMA)):
            if i != _CATALOG:
                self.build(i)
        _, _, _, cols = _SCHEMA[_CATALOG]
        t = self.store["tables"][_CATALOG]
        values = {
            a: self.column("Catalog", a, c, ch, t[a])[0] for a, c, ch, _ in cols
        }
        rid = values.pop("resource_id")
        if rid is None:  # (ObsPy's Catalog makes one)
            rid = frozen_rids([obspy_rid(_RID().id)])[0]
        if values.get("creation_info") is None:
            values["creation_info"] = self.k.new("CreationInfo")
        nsmap = {p or None: uri for p, uri in self.store["nsmap"]}
        cat = _frozen.Catalog.__new__(_frozen.Catalog)
        d = cat.__dict__
        d["events"] = values.pop("events")
        d["comments"] = values.pop("comments")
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

    import obspy

    return _frozen.freeze(obspy.read_events(io.BytesIO(src.data()), "QUAKEML"))


def _read_catalog(src: Source, legacy_obspy: bool = False):
    if legacy_obspy:
        return _obspy_read(src)
    try:
        store = _q.read(src.data())
    except ValueError as e:
        if str(e).startswith("unsupported QuakeML"):
            return _obspy_read(src)
        raise ValueError(f"{src.name}: {e}") from None
    _warn(store["warnings"])
    with paused_gc():
        return _Builder(store).catalog()


def read_quakeml(source=None, *, text=None, legacy_obspy: bool = False):
    """
    Read a QuakeML 1.2 file as the catalog ObsPy reads.

    The catalog equals ``obspy.read_events(source)``'s, frozen (see
    `seis.core`): the same objects, ``extra``, resource ids, references
    and warnings. Events are read in parallel for large files.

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


class _Store:
    """A store (`seis._seis.quakeml`) of ObsPy objects, filled object by
    object as ObsPy's writer walks them."""

    def __init__(self):
        self.tables = [
            {**{a: [] for a, *_ in cols}, "__extra__": []}
            for _, _, _, cols in _SCHEMA
        ]
        self.items = {
            k: [] for k in ("name", "namespace", "attribute", "text", "nested", "attrib")
        }
        self._ids: dict[str, str] = {}
        self._plans = [
            [(a, conv, ch, self.tables[i][a]) for a, conv, ch, _ in cols]
            for i, (_, _, _, cols) in enumerate(_SCHEMA)
        ]

    def uri(self, rid) -> str:
        """ObsPy's writer's text of a resource id (``Pickler._id``)."""
        key = rid.id
        out = self._ids.get(key)
        if out is None:
            try:
                out = rid.get_quakeml_uri_str()
            except Exception:  # (ObsPy's check raises several kinds)
                warnings.warn(
                    f"'{key}' is not a valid QuakeML URI. It will be in the final "
                    "file but note that the file will not be a valid QuakeML file."
                )
                out = key
            self._ids[key] = out
        return out

    def value(self, attr: str, conv: str, child, v):
        if v is None:
            return None
        if conv == "rid":
            if attr == "station_magnitude_id":
                return v.id  # (ObsPy writes the id as it is)
            if attr == "resource_uri" and v == "":
                return None
            return self.uri(v) if isinstance(v, _RID) else str(v)
        if conv == "child":
            return self.add(child, v)
        if conv == "list":
            rows = [self.add(child, x) for x in v]
            if not rows:
                return (0, 0)
            assert rows == list(range(rows[0], rows[0] + len(rows)))
            return (rows[0], len(rows))
        if conv in ("float", "setter_float"):
            return float(v)
        if conv in ("int", "plane"):
            return int(v)
        if conv == "time":
            return (v.ns, v.precision)
        if conv == "bool":
            return bool(v)
        return "%s" % (v,)

    def add(self, i: int, obj) -> int:
        """Add ``obj`` of class ``i`` (its children first); its row."""
        d = obj.__dict__
        values = [
            (col, self.value(a, conv, ch, d.get(a)))
            for a, conv, ch, col in self._plans[i]
        ]
        extra = d.get("extra")
        r = self.extra(extra) if extra else None
        t = self.tables[i]
        row = len(t["__extra__"])
        for col, v in values:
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
            it["namespace"][i] = "%s" % (item["namespace"],)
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
                it["text"][i] = "%s" % (value,)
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


def quakeml_bytes(catalog, legacy_obspy: bool = False) -> bytes:
    """The QuakeML file of an ObsPy catalog (frozen or not), as ObsPy's
    writer writes it."""
    if legacy_obspy:
        from seis.io._obspy import obspy_bytes

        return obspy_bytes(_frozen.thaw(catalog), "QUAKEML", "events", {})
    return _q.write(_Store().store(catalog))


def write_quakeml(catalog, path, *, legacy_obspy: bool = False) -> None:
    """
    Write events as QuakeML 1.2, as ObsPy's writer writes them.

    Parameters
    ----------
    catalog : Catalog or EventTables
        An ObsPy catalog (frozen or not), event tables or an obsplus
        pydantic catalog.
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
    from obspy.core.event import Catalog

    if not isinstance(catalog, Catalog):
        from seis.core.tables import to_obspy

        catalog = to_obspy(catalog)
    write_bytes(path, quakeml_bytes(catalog, legacy_obspy))


def _read(src: Source, kind: str, legacy_obspy: bool = False):
    from seis.core.tables import to_tables

    return to_tables(_read_catalog(src, legacy_obspy), need_origin=False)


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
