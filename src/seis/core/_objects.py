"""
Event objects to columns, columns to obsplus pydantic or ObsPy objects,
and objects of one kind to the other.

The reader walks ObsPy and obsplus pydantic objects the same way (both
keep their attributes in ``__dict__``, resource ids have ``.id``) and
gathers one list per column, so no ObsPy property or setter runs per
value. The builders make objects without validation (pydantic's
``model_construct``, ObsPy's ``__new__`` with the attributes ``__init__``
would set); the table normalization in `seis.core.tables` keeps the
values valid (enumerations, types). `Converter` copies objects of
either kind into either kind the same way, never through obsplus's
validators (which write into ObsPy inputs and reject valid QuakeML).

An object without a resource id gets `generated_id()`, made from its
parent's id and its position (made unique among its siblings by
`child_ids()`), so every reading of the same objects gives the same
ids, and outputs can carry them. An event without one gets an id from its
content (`content_digest()`), not its position.
"""

from __future__ import annotations

import datetime as _dt
import gc
import hashlib
import os
import re
from collections.abc import Mapping
from contextlib import contextmanager
from itertools import repeat
from operator import index, is_, is_not, itemgetter
from typing import Any

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.core import event as _ev
from obspy.core.event import resourceid as _resourceid
from obspy.core.util import AttribDict

from seis.core import _frozen, _warn
from seis.core._keys import isin, pydantic_schema
from seis.core._schema import (
    _ELLIPSOID,
    _QUALITY_COUNTS,
    _QUALITY_OTHER,
    _UNCERTAINTY,
    AXIS_FIELDS,
    NAMESPACE,
    OBJECT_CLASSES,
    ORIGIN_SCHEMA,
    OWN_FIELD_CLASSES,
    OWN_FIELD_TAG,
    OWN_FIELDS,
    SCHEMAS,
)
from seis.core.times import (
    _checked_ns,
    _from_ints,
    _scalar_ns,
    pydatetime,
    to_pydatetimes,
    to_utcdatetimes,
)
from seis.exceptions import MissingOriginTimeError
from seis.warnings import EventSkippedWarning

# ---------------------------------------------------------------- reading


def _rid(x) -> str:
    return "" if x is None else x.id


def _nothing(values: list) -> bool:
    """
    Whether every value is None (by identity, at C speed:
    ``list.count(None)`` would call ObsPy's slow ``__eq__`` on every
    object).
    """
    return all(map(is_, values, repeat(None)))


def _rids(values) -> list[str]:
    """`_rid()` of each value."""
    if _nothing(values):
        return [""] * len(values)
    return ["" if x is None else x.id for x in values]


def _text(x) -> str:
    return "" if x is None else str(x)


def _texts(values) -> list[str]:
    """`_text()` of each value (in one comprehension: no call per value)."""
    if _nothing(values):
        return [""] * len(values)
    return ["" if x is None else x if type(x) is str else str(x) for x in values]


def _fields(objs, *attrs: str) -> list[list]:
    """
    One list per attribute of ``attrs``: its value on each object (None
    for a None object or a missing attribute). Read from the instance
    dicts, where ObsPy and pydantic both keep their fields, one object at
    a time (``itemgetter`` and ``zip`` do the rest in C), not through
    ObsPy's attribute machinery.
    """
    n = len(objs)
    if _nothing(objs):  # (also no objects)
        return [[None] * n for _ in attrs]
    blank = dict.fromkeys(attrs)
    get = itemgetter(*attrs)
    try:
        rows = [get(blank if o is None else o.__dict__) for o in objs]
    except KeyError:  # an attribute not set on some object
        rows = [get({**blank, **(o.__dict__ if o is not None else {})}) for o in objs]
    if len(attrs) == 1:
        return [rows]
    return [list(c) for c in zip(*rows, strict=True)]


def _get(objs, attr) -> list:
    """The attribute ``attr`` of each object (see `_fields()`)."""
    return _fields(objs, attr)[0]


def _times(values, out: dict, name: str) -> None:
    """A time column, with the rows out of the datetime64[ns] range noted."""
    if _nothing(values):
        out[name] = np.full(len(values), np.datetime64("NaT", "ns"))
        return
    if all(type(v) is UTCDateTime or v is None for v in values):
        # ObsPy times: their integer nanoseconds, range-checked as ints.
        ns, bad = _from_ints([None if v is None else v.ns for v in values])
    else:
        ns, bad = _checked_ns(values)
    out[name] = ns.view("datetime64[ns]")
    if bad.any():
        out.setdefault(OUT_OF_RANGE, {})[name] = bad


#: Key of the reader's columns that maps time columns to the masks of their
#: rows outside the ``datetime64[ns]`` range (stored as NaT).
OUT_OF_RANGE = "__out_of_range__"


def _models(values, column: str, parents: list) -> np.ndarray:
    """
    An ``objects`` column: per row a tuple of obsplus pydantic objects of
    the column's class, from lists, single objects or None, converted (or
    copied) by `Converter`, so the tables never share them with the
    input; ``parents`` are the ids of the objects holding them.
    """
    if not any(values):
        return np.fromiter((() for _ in values), dtype=object, count=len(values))
    name = OBJECT_CLASSES[column]
    to_pydantic = Converter(kit("pydantic")).value

    def row(v, parent):
        if not v:
            return ()
        items = v if isinstance(v, list | tuple) else (v,)
        for x in items:
            if type(x).__name__ != name:
                raise TypeError(f"{column} holds {type(x).__name__}, not {name}")
        # (as a list: siblings get their ids from child_ids)
        return tuple(to_pydantic(list(items), parent))

    return np.fromiter(
        (row(v, p) for v, p in zip(values, parents, strict=True)),
        dtype=object,
        count=len(values),
    )


def _floats(values) -> np.ndarray:
    n = len(values)
    if _nothing(values):  # most columns of real catalogs
        return np.full(n, np.nan)
    return np.array(values, dtype=np.float64)


def _comments(objs) -> np.ndarray:
    return np.fromiter(
        (
            (tuple(_text(c.text) for c in o.comments) if o.comments else ())
            for o in objs
        ),
        dtype=object,
        count=len(objs),
    )


_CREATION_TEXT = ("author", "agency_id", "version")
_CREATION_IDS = ("author_uri", "agency_uri")


def _creation(objs, out: dict, infos=None) -> None:
    if infos is None:
        infos = _get(objs, "creation_info")
    time, *values = _fields(infos, "creation_time", *_CREATION_TEXT, *_CREATION_IDS)
    _times(time, out, "creation_time")
    for name, v in zip(_CREATION_TEXT + _CREATION_IDS, values, strict=True):
        out[name] = _texts(v) if name in _CREATION_TEXT else _rids(v)
    out["comments"] = _comments(objs)


_ERROR_PARTS = (
    "uncertainty",
    "lower_uncertainty",
    "upper_uncertainty",
    "confidence_level",
)


def _errors(objs, attr: str, prefix: str = "", errs=None) -> dict:
    if errs is None:
        errs = _get(objs, attr)
    return {
        f"{prefix}{name}": _floats(v)
        for name, v in zip(_ERROR_PARTS, _fields(errs, *_ERROR_PARTS), strict=True)
    }


def _nslc(objs, out: dict, wids=None) -> None:
    if wids is None:
        wids = _get(objs, "waveform_id")
    *codes, uris = _fields(
        wids,
        "network_code",
        "station_code",
        "location_code",
        "channel_code",
        "resource_uri",
    )
    for name, v in zip(
        ("network", "station", "location", "channel"), codes, strict=True
    ):
        out[name] = _texts(v)
    out["waveform_resource_uri"] = _rids(uris)


#: The prefix of the key of an event without a resource id, followed by
#: 16 hex digits of `content_digest()`.
CONTENT_KEY_PREFIX = "smi:local/seis/tables/event/"


def _us(t) -> int | None:
    """Microseconds since 1970 of a time of either kind, rounded as
    `seis.core.times.pydatetime()` rounds (so both kinds agree)."""
    ns = _scalar_ns(t)
    return None if ns is None else ns // 1000 + (ns % 1000 >= 500)


def _float(x) -> float | None:
    return None if x is None else float(x)


def content_digest(event) -> str:
    """
    16 hex digits of a BLAKE2b digest (``digest_size=8``) of an event's
    content: the resource id, time (to the microsecond), latitude,
    longitude and depth of each origin; the resource id, time, network,
    station, location and channel codes and phase hint of each pick; the
    resource id, value and type of each magnitude; in their order. It
    depends on nothing else (not the event's position, the rest of the
    catalog or the object kind): an ObsPy event and a pydantic copy with
    times rounded to the microsecond as seis rounds them (half up) get the
    same digest. (obsplus itself refuses an event without a resource id.)
    """
    parts = []
    for o in event.origins:
        parts.append(
            (
                "o",
                _rid(o.resource_id),
                _us(o.time),
                _float(o.latitude),
                _float(o.longitude),
                _float(o.depth),
            )
        )
    for p in event.picks:
        w = p.waveform_id
        codes = (
            ("", "", "", "")
            if w is None
            else tuple(
                _text(getattr(w, f"{c}_code"))
                for c in ("network", "station", "location", "channel")
            )
        )
        parts.append(
            ("p", _rid(p.resource_id), _us(p.time), *codes, _text(p.phase_hint))
        )
    for m in event.magnitudes:
        parts.append(("m", _rid(m.resource_id), _float(m.mag), _text(m.magnitude_type)))
    data = repr(parts).encode("utf-8")
    return hashlib.blake2b(data, digest_size=8).hexdigest()


def event_keys(events) -> list[str]:
    """
    The event id of each event in the tables: its resource id, made unique
    where events repeat one (``cat + cat.copy()``): the second event with
    id ``x`` becomes ``x#2``, the third ``x#3`` (skipping ids in use). An
    event without an id gets ``smi:local/seis/tables/event/<content_digest>``
    (`content_digest()`), which does not depend on its position.
    """
    return unique_keys(
        [_rid(e.resource_id) or CONTENT_KEY_PREFIX + content_digest(e) for e in events]
    )


def unique_keys(ids: list[str]) -> list[str]:
    """`event_keys()` of events of resource ids ``ids`` (none empty)."""
    if len(set(ids)) == len(ids):
        return ids
    used, seen, out = set(ids), {}, []
    for base in ids:
        n = seen.get(base, 0) + 1
        seen[base] = n
        key = base
        if n > 1:
            while key in used:
                key = f"{base}#{n}"
                n += 1
            seen[base] = n - 1
            used.add(key)
        out.append(key)
    return out


def generated_id(parent: str, kind: str, i: int) -> str:
    """
    The resource id of the ``i``-th ``kind`` object (``"pick"``,
    ``"arrival"``, ...) of a parent (an event id of the tables, or the id
    of the object holding it) that has none: ``<parent>/<kind>/<i>``
    (`child_ids()` makes it unique among its siblings).
    """
    return f"{parent}/{kind}/{i}"


def child_ids(objs, parent: str, kind: str) -> list[str]:
    """
    The resource id of each of a list of sibling objects (an event's picks,
    an origin's arrivals, ...): its own, else `generated_id()`, or,
    when a sibling already has that id, the generated id with ``#2``
    (``#3``, ...) appended. The reader, the converter and the output all
    use this, so they give the same ids.
    """
    return sibling_ids(
        [_rid(o.__dict__.get("resource_id")) for o in objs], parent, kind
    )


def sibling_ids(ids: list[str], parent: str, kind: str) -> list[str]:
    """`child_ids()` of siblings of resource ids ``ids`` ("" for none;
    the list is changed)."""
    if all(ids):
        return ids
    used = set(ids)
    for i, rid in enumerate(ids):
        if not rid:
            rid = base = generated_id(parent, kind, i)
            n = 2
            while rid in used:
                rid = f"{base}#{n}"
                n += 1
            used.add(rid)
            ids[i] = rid
    return ids


def _flatten(events, keys, attr):
    """Children of the events, the event key of each, and their ids."""
    objs, ids, rids = [], [], []
    kind = KINDS[attr]
    for e, key in zip(events, keys, strict=True):
        children = getattr(e, attr)
        if children:
            objs.extend(children)
            ids.extend([key] * len(children))
            rids.extend(child_ids(children, key, kind))
    return objs, ids, rids


#: The kind of each child list of an event (and of an origin's arrivals),
#: as named in generated ids.
KINDS = {
    "picks": "pick",
    "amplitudes": "amplitude",
    "focal_mechanisms": "focal_mechanism",
    "origins": "origin",
    "magnitudes": "magnitude",
    "station_magnitudes": "station_magnitude",
    "arrivals": "arrival",
}


def read_events(
    events: list, brief: bool = False, read_picks: bool = True
) -> dict[str, dict]:
    """
    Columns of every table of a list of ObsPy or pydantic events. A table's
    ``OUT_OF_RANGE`` entry, when present, maps time columns to the rows
    whose times lie outside the ``datetime64[ns]`` range (stored as NaT);
    the arrivals' ``ORIGIN_ROW`` entry is the origins row of each arrival.
    With ``brief``, pick columns that `seis.test.reference._events.pick_table()`
    does not use are left blank (an internal shortcut: the ids, and so the
    checks of `seis.core.tables.to_tables()`, are complete). Without
    ``read_picks``, the picks, arrivals and amplitudes are left unread
    (empty columns).
    """
    keys = event_keys(events)
    # (The pick tables of no events: empty columns of the right kinds.)
    phases, phase_keys = (events, keys) if read_picks else ([], [])
    return {
        "events": _event_columns(events, keys),
        "origins": _origin_columns(events, keys),
        **pick_columns(phases, phase_keys, brief),
        "focal_mechanisms": _focal_mechanism_columns(events, keys),
        "magnitudes": _magnitude_columns(events, keys),
    }


def pick_columns(events: list, keys: list, brief: bool = False) -> dict[str, dict]:
    """
    The picks, arrivals and amplitudes columns of `read_events()` for
    ``events`` with event ids ``keys`` (their `event_keys()` in the
    whole list, so some of a list's events can be read alone).
    """
    return {
        "picks": _pick_columns(events, keys, brief),
        "arrivals": _arrival_columns(events, keys),
        "amplitudes": _amplitude_columns(events, keys),
    }


def _event_columns(events, keys) -> dict:
    out = {
        "event_id": keys,
        "source_id": [_rid(e.resource_id) for e in events],
        "event_type": [_text(e.event_type) for e in events],
        "event_type_certainty": [_text(e.event_type_certainty) for e in events],
        "event_description": [
            _text(e.event_descriptions[0].text) if e.event_descriptions else ""
            for e in events
        ],
        "event_description_type": [
            _text(e.event_descriptions[0].type) if e.event_descriptions else ""
            for e in events
        ],
        "other_event_descriptions": _models(
            [e.event_descriptions[1:] for e in events], "other_event_descriptions", keys
        ),
        "station_magnitudes": _models(
            [e.station_magnitudes for e in events], "station_magnitudes", keys
        ),
        "preferred_origin_id": [_rid(e.preferred_origin_id) for e in events],
        "preferred_magnitude_id": [_rid(e.preferred_magnitude_id) for e in events],
        "preferred_focal_mechanism_id": [
            _rid(e.preferred_focal_mechanism_id) for e in events
        ],
    }
    _creation(events, out)
    return out


def _preferred(rids, ids, events, keys, attr) -> np.ndarray:
    preferred = {
        key: _rid(getattr(e, attr)) for e, key in zip(events, keys, strict=True)
    }
    return np.array(
        [
            preferred[i] != "" and r == preferred[i]
            for r, i in zip(rids, ids, strict=True)
        ],
        dtype=bool,
    )


def _origin_columns(events, keys) -> dict:
    objs, ids, rids = _flatten(events, keys, "origins")
    out = {
        "event_id": ids,
        "resource_id": rids,
        "preferred": _preferred(rids, ids, events, keys, "preferred_origin_id"),
        "latitude": _floats(_get(objs, "latitude")),
        "longitude": _floats(_get(objs, "longitude")),
        "depth": _floats(_get(objs, "depth")),
    }
    _times(_get(objs, "time"), out, "time")
    for name in ("time", "latitude", "longitude", "depth"):
        out.update(_errors(objs, f"{name}_errors", f"{name}_"))
    out["depth_type"] = _texts(_get(objs, "depth_type"))
    out["time_fixed"] = _get(objs, "time_fixed")
    out["epicenter_fixed"] = _get(objs, "epicenter_fixed")
    out["reference_system_id"] = _rids(_get(objs, "reference_system_id"))
    out["method_id"] = _rids(_get(objs, "method_id"))
    out["earth_model_id"] = _rids(_get(objs, "earth_model_id"))
    for name in ("origin_type", "region", "evaluation_mode", "evaluation_status"):
        out[name] = _texts(_get(objs, name))
    unc = _get(objs, "origin_uncertainty")
    for parent, names in (
        (_get(objs, "quality"), _QUALITY_COUNTS + _QUALITY_OTHER),
        (unc, _UNCERTAINTY),
        (_get(unc, "confidence_ellipsoid"), _ELLIPSOID),
    ):
        for name in names:
            values = _get(parent, name)
            text = ORIGIN_SCHEMA[name] == "str"
            out[name] = _texts(values) if text else _floats(values)
    out["composite_times"] = _models(
        _get(objs, "composite_times"), "composite_times", rids
    )
    _creation(objs, out)
    out.update(_own_fields(objs, out["comments"], "origins"))
    return out


_PICK_TEXT = ("phase_hint", "polarity", "onset", "evaluation_mode", "evaluation_status")
_PICK_IDS = ("slowness_method_id", "method_id", "filter_id")
_PICK_FLOATS = ("backazimuth", "horizontal_slowness")
_PICK_ATTRS = (
    "time",
    "waveform_id",
    "time_errors",
    "creation_info",
    *_PICK_TEXT,
    *_PICK_IDS,
    *_PICK_FLOATS,
    *(f"{n}_errors" for n in _PICK_FLOATS),
)
#: What `seis.test.reference._events.pick_table()` reads (``brief``).
_PICK_BRIEF = ("time", "waveform_id", "time_errors", "phase_hint", "polarity", "onset")


def _pick_columns(events, keys, brief: bool = False) -> dict:
    objs, ids, rids = _flatten(events, keys, "picks")
    out = {"event_id": ids, "resource_id": rids}
    attrs = _PICK_BRIEF if brief else _PICK_ATTRS
    v = dict(zip(attrs, _fields(objs, *attrs), strict=True))
    _times(v["time"], out, "time")
    _nslc(objs, out, v["waveform_id"])
    out.update(_errors(objs, "", errs=v["time_errors"]))
    for name in _PICK_TEXT:
        out[name] = _texts(v[name]) if name in v else None
    if brief:  # the other columns blank
        n = len(objs)
        for name, kind in SCHEMAS["picks"].items():
            if out.get(name) is None:
                out[name] = _blank(kind, n)
        return out
    for name in _PICK_FLOATS:
        out[name] = _floats(v[name])
        out.update(_errors(objs, "", f"{name}_", v[f"{name}_errors"]))
    for name in _PICK_IDS:
        out[name] = _rids(v[name])
    _creation(objs, out, v["creation_info"])
    return out


def _blank(kind: str, n: int):
    """A column of ``n`` missing values of a schema kind (see ``_frame``)."""
    if kind == "str":
        return [""] * n
    if kind == "float":
        return np.full(n, np.nan)
    if kind == "time":
        return np.full(n, np.datetime64("NaT", "ns"))
    assert kind == "comments", kind
    return np.fromiter(((),) * n, dtype=object, count=n)


#: Key of the reader's arrival columns that holds the origins-table row of
#: each arrival's origin (origin ids may repeat within an event).
ORIGIN_ROW = "__origin_row__"


def _arrival_columns(events, keys) -> dict:
    objs, ids, origin_ids, rids, rows = [], [], [], [], []
    row = 0  # of the origin in the origins table
    for e, eid in zip(events, keys, strict=True):
        if not any(o.arrivals for o in e.origins):
            row += len(e.origins)
            continue
        # The origins' ids as the origins table holds them.
        for o, oid in zip(e.origins, child_ids(e.origins, eid, "origin"), strict=True):
            arrivals = o.arrivals
            if arrivals:
                objs.extend(arrivals)
                ids.extend([eid] * len(arrivals))
                origin_ids.extend([oid] * len(arrivals))
                rids.extend(child_ids(arrivals, oid, "arrival"))
                rows.extend([row] * len(arrivals))
            row += 1
    # (All fields in one pass over the arrivals.)
    v = dict(zip(_ARRIVAL_ATTRS, _fields(objs, *_ARRIVAL_ATTRS), strict=True))
    out = {
        ORIGIN_ROW: np.array(rows, dtype=np.int64),
        "event_id": ids,
        "origin_id": origin_ids,
        "resource_id": rids,
        "pick_id": _rids(v["pick_id"]),
        "phase": _texts(v["phase"]),
    }
    for name in ("time_correction", "azimuth", "distance", "takeoff_angle"):
        out[name] = _floats(v[name])
    out.update(_errors(objs, "", "takeoff_angle_", v["takeoff_angle_errors"]))
    for name in _ARRIVAL_FLOATS:
        out[name] = _floats(v[name])
    out["earth_model_id"] = _rids(v["earth_model_id"])
    _creation(objs, out, v["creation_info"])
    out.update(_own_fields(objs, out["comments"], "arrivals"))
    return out


def _own_kind(table: str, name: str) -> str:
    """The schema kind of one of seis's own fields: "float" or "str"."""
    return SCHEMAS[table][name]


def _own_value(value, kind: str):
    """A value of one of seis's own fields as its kind: a float (NaN if it
    is none) or text ("" if none)."""
    if kind == "str":
        return "" if value is None else str(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _missing(value) -> bool:
    """Whether a value of an own field is missing (NaN or "")."""
    return value == "" if isinstance(value, str) else bool(np.isnan(value))


def _extra_fields(extra, table: str) -> dict:
    """seis's own fields of ``table`` (`OWN_FIELDS`) in an ObsPy
    ``extra``: those in seis's `NAMESPACE`."""
    out = {}
    for name in OWN_FIELDS[table]:
        item = extra.get(name)
        if isinstance(item, Mapping) and item.get("namespace") == NAMESPACE:
            out[name] = _own_value(item.get("value"), _own_kind(table, name))
    return out


def _tagged(text: str, table: str) -> tuple[str, Any] | None:
    """The field and value of a comment text holding one of seis's own
    fields of ``table`` (``"seis:<name>=<value>"``, a number for a number
    field), else None (a comment like any other)."""
    if not text.startswith(OWN_FIELD_TAG):
        return None
    name, sep, value = text[len(OWN_FIELD_TAG) :].partition("=")
    if not sep or name not in OWN_FIELDS[table]:
        return None
    if _own_kind(table, name) == "str":
        return name, value
    try:
        return name, float(value)
    except ValueError:
        return None


def _comment_fields(texts, table: str) -> tuple[list[bool], dict]:
    """Which comment ``texts`` hold one of seis's own fields of ``table``
    (`_tagged()`), and the fields' values: the first that is not missing
    of each."""
    tags = [_tagged(t or "", table) for t in texts]
    values: dict = {}
    for tag in tags:
        if tag is not None and (tag[0] not in values or _missing(values[tag[0]])):
            values[tag[0]] = tag[1]
    return [t is not None for t in tags], values


def _fill(own: dict, values: dict) -> None:
    """Fill the fields of ``own`` that are missing from ``values``: an
    ObsPy ``extra`` first, then a comment."""
    for name, value in values.items():
        if name not in own or _missing(own[name]):
            own[name] = value


def own_text(name: str, value) -> str:
    """The comment text that holds one of seis's own fields in a pydantic
    object."""
    if not isinstance(value, str):
        value = repr(float(value))
    return f"{OWN_FIELD_TAG}{name}={value}"


def _own_fields(objs, comments, table: str) -> dict[str, Any]:
    """
    seis's own fields of ``table`` (`OWN_FIELDS`) of ``objs``: from an
    ObsPy ``extra`` in seis's `NAMESPACE`, else from a comment
    ``"seis:<name>=<value>"`` (an obsplus pydantic object's), which
    ``comments`` (the objects' comment texts, changed in place) then
    loses. NaN (a number) or "" (text) where an object has none.
    """
    return own_fields([o.__dict__.get("extra") for o in objs], comments, table)


def own_fields(extras: list, comments, table: str) -> dict[str, Any]:
    """`_own_fields()` of objects of ``extras`` (an ObsPy ``extra``, a
    mapping of items, or None, per object)."""
    n = len(extras)
    names = OWN_FIELDS[table]
    out: dict[str, Any] = {
        name: [""] * n if _own_kind(table, name) == "str" else np.full(n, np.nan)
        for name in names
    }
    for i in [i for i, x in enumerate(extras) if x]:
        for name, value in _extra_fields(extras[i], table).items():
            out[name][i] = value
    for i in [i for i, texts in enumerate(comments) if texts]:
        tagged, values = _comment_fields(comments[i], table)
        if values:
            comments[i] = tuple(
                t for t, x in zip(comments[i], tagged, strict=True) if not x
            )
            own = {name: out[name][i] for name in names}
            _fill(own, values)
            for name, value in own.items():
                out[name][i] = value
    return out


_ARRIVAL_FLOATS = (
    "time_residual",
    "horizontal_slowness_residual",
    "backazimuth_residual",
    "time_weight",
    "horizontal_slowness_weight",
    "backazimuth_weight",
)
_ARRIVAL_ATTRS = (
    "pick_id",
    "phase",
    "time_correction",
    "azimuth",
    "distance",
    "takeoff_angle",
    "takeoff_angle_errors",
    *_ARRIVAL_FLOATS,
    "earth_model_id",
    "creation_info",
)


def _amplitude_columns(events, keys) -> dict:
    objs, ids, rids = _flatten(events, keys, "amplitudes")
    out = {
        "event_id": ids,
        "resource_id": rids,
        "generic_amplitude": _floats(_get(objs, "generic_amplitude")),
    }
    out.update(_errors(objs, "generic_amplitude_errors"))
    for name in ("type", "category", "unit"):
        out[name] = _texts(_get(objs, name))
    out["period"] = _floats(_get(objs, "period"))
    out.update(_errors(objs, "period_errors", "period_"))
    out["snr"] = _floats(_get(objs, "snr"))
    windows = _get(objs, "time_window")
    _times(_get(windows, "reference"), out, "reference")
    out["time_begin"] = _floats(_get(windows, "begin"))
    out["time_end"] = _floats(_get(windows, "end"))
    _times(_get(objs, "scaling_time"), out, "scaling_time")
    out.update(_errors(objs, "scaling_time_errors", "scaling_time_"))
    out["pick_id"] = _rids(_get(objs, "pick_id"))
    _nslc(objs, out)
    out["magnitude_hint"] = _texts(_get(objs, "magnitude_hint"))
    out["method_id"] = _rids(_get(objs, "method_id"))
    out["filter_id"] = _rids(_get(objs, "filter_id"))
    for name in ("evaluation_mode", "evaluation_status"):
        out[name] = _texts(_get(objs, name))
    _creation(objs, out)
    return out


def _focal_mechanism_columns(events, keys) -> dict:
    objs, ids, rids = _flatten(events, keys, "focal_mechanisms")
    out = {
        "event_id": ids,
        "resource_id": rids,
        "preferred": _preferred(
            rids, ids, events, keys, "preferred_focal_mechanism_id"
        ),
        "triggering_origin_id": _rids(_get(objs, "triggering_origin_id")),
    }
    planes = _get(objs, "nodal_planes")
    for k in (1, 2):
        plane = _get(planes, f"nodal_plane_{k}")
        for name in ("strike", "dip", "rake"):
            out[f"{name}_{k}"] = _floats(_get(plane, name))
    out["preferred_plane"] = _floats(_get(planes, "preferred_plane"))
    axes = _get(objs, "principal_axes")
    for k in ("t", "p", "n"):
        axis = _get(axes, f"{k}_axis")
        for name in ("azimuth", "plunge", "length"):
            out[f"{k}_{name}"] = _floats(_get(axis, name))
    for name in (
        "azimuthal_gap",
        "station_polarity_count",
        "misfit",
        "station_distribution_ratio",
    ):
        out[name] = _floats(_get(objs, name))
    out["method_id"] = _rids(_get(objs, "method_id"))
    for name in ("evaluation_mode", "evaluation_status"):
        out[name] = _texts(_get(objs, name))
    out["moment_tensor"] = _models(_get(objs, "moment_tensor"), "moment_tensor", rids)
    out["waveform_ids"] = _models(_get(objs, "waveform_id"), "waveform_ids", rids)
    _creation(objs, out)
    own = _own_fields(objs, out["comments"], "focal_mechanisms")
    # Axes that QuakeML could not hold are own fields (`AXIS_FIELDS`).
    for name in AXIS_FIELDS:
        value = own.pop(name)
        out[name] = np.where(np.isnan(out[name]), value, out[name])
    out.update(own)
    return out


def _magnitude_columns(events, keys) -> dict:
    objs, ids, rids = _flatten(events, keys, "magnitudes")
    out = {
        "event_id": ids,
        "resource_id": rids,
        "preferred": _preferred(rids, ids, events, keys, "preferred_magnitude_id"),
        "mag": _floats(_get(objs, "mag")),
        **_errors(objs, "mag_errors", "mag_"),
        "magnitude_type": _texts(_get(objs, "magnitude_type")),
        "origin_id": _rids(_get(objs, "origin_id")),
        "method_id": _rids(_get(objs, "method_id")),
        "station_count": _floats(_get(objs, "station_count")),
        "azimuthal_gap": _floats(_get(objs, "azimuthal_gap")),
        "station_magnitude_contributions": _models(
            _get(objs, "station_magnitude_contributions"),
            "station_magnitude_contributions",
            rids,
        ),
    }
    for name in ("evaluation_mode", "evaluation_status"):
        out[name] = _texts(_get(objs, name))
    _creation(objs, out)
    return out


# ---------------------------------------------------------------- building


_setattr = object.__setattr__


def _model(cls, data: dict, fields_set: set):
    """A pydantic model of ``data`` without validation (``model_construct``)."""
    obj = cls.__new__(cls)
    _setattr(obj, "__dict__", data)
    _setattr(obj, "__pydantic_fields_set__", fields_set)
    _setattr(obj, "__pydantic_extra__", None)
    _setattr(obj, "__pydantic_private__", None)
    return obj


class PydanticKit:
    """
    Makes the pydantic objects of the module ``schema`` (seis's or
    obsplus's) as ``model_construct`` does (no validation), with each
    class's defaults looked up once.
    """

    kind = "pydantic"

    def __init__(self, schema):
        self._sc = sc = schema
        self._specs = {}
        self._rid_cls = sc.ResourceIdentifier
        # rid() builds ResourceIdentifiers directly from their one field.
        assert set(sc.ResourceIdentifier.model_fields) == {"id"}

    def fields(self, name: str) -> tuple:
        """The fields of class ``name``."""
        return tuple(getattr(self._sc, name).model_fields)

    def _spec(self, name):
        spec = self._specs.get(name)
        if spec is None:
            cls = getattr(self._sc, name)
            assert not (
                cls.__pydantic_post_init__
                or cls.__private_attributes__
                or cls.__pydantic_root_model__
                or cls.model_config.get("extra") == "allow"
            ), f"{name} needs model_construct"
            static, factories = {}, []
            for field, info in cls.model_fields.items():
                if info.default_factory is not None:
                    factories.append((field, info.default_factory))
                elif isinstance(info.default, list | dict):
                    factories.append((field, type(info.default)))
                else:
                    static[field] = info.default
            required = tuple(f for f, i in cls.model_fields.items() if i.is_required())
            spec = self._specs[name] = (
                cls,
                static,
                tuple(factories),
                frozenset(cls.model_fields),
                required,
            )
        return spec

    def new(self, name: str, **values):
        # The hot path of every pydantic build: keep it lean.
        spec = self._specs.get(name) or self._spec(name)
        cls, static, factories, known, required = spec
        assert known.issuperset(values), set(values) - known
        # (Origin.time: the callers leave out or refuse origins without it.)
        assert all(values.get(f) is not None for f in required), (name, required)
        data = static.copy()
        for field, factory in factories:
            if field not in values:
                data[field] = factory()
        data.update(values)
        return _model(cls, data, set(values))

    def new_each(self, name: str, columns: dict[str, list]) -> list:
        """`new()` of each row of ``columns`` (lists of one length)."""
        names, new = tuple(columns), self.new
        return [
            new(name, **dict(zip(names, row, strict=True)))
            for row in zip(*columns.values(), strict=True)
        ]

    def rid(self, rid: str):
        return _model(self._rid_cls, {"id": rid}, {"id"})

    def rids(self, values: list) -> list:
        """`rid()` of each id string (None stays None)."""
        rid = self.rid
        return [None if v is None else rid(v) for v in values]

    def times(self, values: np.ndarray) -> list:
        return to_pydatetimes(values)

    def time(self, value):
        """A time of either kind as this kind's."""
        if isinstance(value, UTCDateTime):
            return pydatetime(value.ns)
        return value

    def waveform_id(self, net, sta, loc, cha, uri):
        return self.new(
            "WaveformStreamID",
            network_code=net,
            station_code=sta,
            location_code=loc,
            channel_code=cha,
            resource_uri=uri,
            seed_string=f"{net}.{sta}.{loc}.{cha}",
        )

    def finish_event(self, event):
        return event

    def set_own(self, obj, name: str, value) -> None:
        """Give ``obj`` one of seis's own fields: a pydantic object has no
        ``extra``, so a comment ``"seis:<name>=<value>"`` (replacing one
        the object has)."""
        comments = obj.__dict__["comments"]
        table = OWN_FIELD_CLASSES[type(obj).__name__]
        comments[:] = [
            c for c in comments if (_tagged(c.text or "", table) or ("",))[0] != name
        ]
        rid = self.rid(f"{obj.resource_id.id}/{name}")
        comments.append(
            self.new("Comment", resource_id=rid, text=own_text(name, value))
        )

    def models(self, values: tuple) -> list:
        """Copies of the objects of an ``objects`` cell."""
        to_kind = Converter(self).obj
        return [to_kind(v, "", 0) for v in values]

    def catalog(self, events: list, **attributes):
        attributes.setdefault("resource_id", self.rid(new_ids("tables/catalog", 1)[0]))
        return self.new("Catalog", events=events, **attributes)


# ------------------------------------------- ObsPy resource ids and errors
#
# ObsPy's ResourceIdentifier runs a property, two descriptors and several
# lookups in its registry per id, and QuantityError and AttribDict a
# setter per field: most of the time of building large catalogs. The
# makers below give the objects the same state (``__dict__`` and registry
# entries) directly. `_agree()` checks once, on probe objects, that they
# agree with ObsPy's own code; otherwise (another ObsPy) ObsPy's is used.

_RID = _ev.ResourceIdentifier
_QE = _ev.QuantityError


def _obspy_rid(rid: str):
    """``ResourceIdentifier(rid)``, made directly for an id string."""
    return _obspy_rids([rid])[0] if type(rid) is str else _RID(rid)


def _obspy_rids(values: list) -> list:
    """`_obspy_rid()` of each id string (None stays None; anything else
    goes to ObsPy's constructor, which checks it)."""
    key_class = _resourceid._ResourceKey
    keys = key_class._singleton_cache  # (id string: its key, the singleton)
    get, make = keys.get, _RID.__new__
    out = []
    for v in values:
        if v is None:
            out.append(None)
            continue
        if type(v) is not str:
            out.append(_RID(v))
            continue
        key = get(v)
        if key is None:
            key = keys[v] = key_class()
        obj = make(_RID)
        obj.__dict__.update(fixed=True, id=v, _resource_key__=key)
        out.append(obj)
    return out


def _obspy_bind(rid, obj) -> None:
    """``rid.set_referred_object(obj, warn=False)``."""
    d = rid.__dict__
    if d.get("_parent_key__") is not None or "id" not in d:
        # (Scoped to a parent, or an id made of a prefix and a uuid.)
        _slow_bind(rid, obj)
        return
    key = (id(obj), d["id"])
    d["_object_id"] = key[0]
    _RID._id_object_map[key] = obj
    order = _RID._id_order
    resource_key = d["_resource_key__"]
    keys = order.get(resource_key)
    if keys is None:
        keys = order[resource_key] = []
    keys.append(key)


def _obspy_error(
    uncertainty=None,
    lower_uncertainty=None,
    upper_uncertainty=None,
    confidence_level=None,
):
    """``QuantityError(...)`` of floats (or None)."""
    obj = _QE.__new__(_QE)
    obj.__dict__.update(
        uncertainty=uncertainty,
        lower_uncertainty=lower_uncertainty,
        upper_uncertainty=upper_uncertainty,
        confidence_level=confidence_level,
    )
    return obj


def _obspy_attribs(**values):
    """``AttribDict(values)`` of plain values (no mappings)."""
    obj = AttribDict.__new__(AttribDict)
    obj.__dict__.update(values)
    return obj


def _agree(
    make=_obspy_rid,
    bind=_obspy_bind,
    error=_obspy_error,
    attribs=_obspy_attribs,
    each=_obspy_rids,
) -> bool:
    """
    Whether the makers give the objects and registry entries of ObsPy's
    own code, on probe objects.
    """

    class Probe:
        pass

    first, second = Probe(), Probe()
    s = f"smi:local/seis/probe/{os.urandom(16).hex()}"
    try:
        ours, theirs = make(s), _RID(s)
        (again,) = each([s])
        theirs.set_referred_object(first, warn=False)
        bind(ours, second)
        return (
            ours.__dict__ == {**theirs.__dict__, "_object_id": id(second)}
            and again.__dict__ == _RID(s).__dict__
            and ours.get_referred_object() is second
            and theirs.get_referred_object() is first
            and _RID(s).get_referred_object() is second  # (the newest)
            and error(0.5, None, 1.0, None).__dict__
            == _QE(0.5, None, 1.0, None).__dict__
            and attribs(value=1.0, namespace="x").__dict__
            == AttribDict({"value": 1.0, "namespace": "x"}).__dict__
        )
    except Exception:
        return False


def _slow_rids(values: list) -> list:
    return [None if v is None else _RID(v) for v in values]


def _slow_bind(rid, obj) -> None:
    token = _frozen.BINDING.set(True)  # (a frozen id too)
    try:
        rid.set_referred_object(obj, warn=False)
    finally:
        _frozen.BINDING.reset(token)


def _makers(fast: bool) -> tuple:
    """The makers of resource ids, bindings, errors and attribute dicts:
    ours if ``fast``, else ObsPy's own."""
    if fast:
        return _obspy_rid, _obspy_rids, _obspy_bind, _obspy_error, _obspy_attribs
    return _RID, _slow_rids, _slow_bind, _QE, AttribDict


#: The makers used: ours where they agree with ObsPy's, else ObsPy's.
obspy_rid, obspy_rids, obspy_bind, obspy_error, obspy_attribs = _makers(_agree())


def frozen_rids(rids: list) -> list:
    """The new resource ids ``rids`` (None stays None) made frozen
    (`seis.core._frozen.ResourceIdentifier`), for frozen objects."""
    cls = _frozen.ResourceIdentifier
    for rid in rids:
        if rid is not None:
            rid.__class__ = cls
    return rids


def rid_for(obj, rid: str):
    """A new resource id ``rid`` for (a copy of) ``obj``: frozen for a
    frozen object."""
    out = obspy_rid(rid)
    if _frozen.is_frozen(obj):
        out.__class__ = _frozen.ResourceIdentifier
    return out


def _frozen_maker(make, name: str):
    """A maker of objects of the frozen class ``name`` with the attributes
    ``make`` (one of the makers above) gives: set directly as ours set
    them, else copied from ObsPy's object."""
    cls = getattr(_frozen, name)
    new = cls.__new__
    if make is _obspy_error:

        def frozen(
            uncertainty=None,
            lower_uncertainty=None,
            upper_uncertainty=None,
            confidence_level=None,
        ):
            obj = new(cls)
            obj.__dict__.update(
                uncertainty=uncertainty,
                lower_uncertainty=lower_uncertainty,
                upper_uncertainty=upper_uncertainty,
                confidence_level=confidence_level,
            )
            return obj

    elif make is _obspy_attribs:

        def frozen(**values):
            obj = new(cls)
            obj.__dict__.update(values)
            return obj

    else:

        def frozen(**values):
            obj = new(cls)
            obj.__dict__.update(make(**values).__dict__)
            return obj

    return frozen


class ObsPyKit:
    """
    Makes frozen ObsPy event objects (`seis.core._frozen`) with the
    attributes their ``__init__`` would set (every property, empty
    containers, ``QuantityError`` for errors, the resource id bound to its
    object), from values of the right types; lists become `FrozenList`.
    """

    kind = "obspy"

    def __init__(self):
        self._ev = _frozen
        self._specs = {}
        self._error = _frozen_maker(obspy_error, "QuantityError")
        self._attribs = _frozen_maker(obspy_attribs, "AttribDict")

    def fields(self, name: str) -> tuple:
        """The attributes of class ``name`` (its properties and containers)."""
        cls = getattr(_ev, name)
        if not hasattr(cls, "_properties"):  # QuantityError, an AttribDict
            return _ERROR_FIELDS
        return tuple(k for k, _ in cls._properties) + tuple(cls._containers)

    def _spec(self, name):
        spec = self._specs.get(name)
        if spec is None:
            cls = getattr(self._ev, name)
            if not hasattr(cls, "_properties"):  # e.g. QuantityError, an AttribDict
                spec = self._specs[name] = (cls, None, (), (), None)
                return spec
            props = [k for k, _ in cls._properties]
            errors = [k for k in props if k.endswith("_errors")]
            spec = self._specs[name] = (
                cls,
                dict.fromkeys(props),
                tuple(cls._containers),
                tuple(errors),
                frozenset(props) | frozenset(cls._containers),
            )
        return spec

    def new(self, name: str, **values):
        cls, static, containers, errors, known = self._spec(name)
        if static is None:
            return self._error(**values) if name == "QuantityError" else cls(**values)
        assert known.issuperset(values), set(values) - known
        data = dict(static)
        for field in containers:
            data[field] = _frozen.EMPTY
        data.update(values)
        for field in containers:
            v = data[field]
            if type(v) is not _frozen.FrozenList:
                data[field] = _frozen.FrozenList(v) if v else _frozen.EMPTY
        for field in errors:
            if data[field] is None:
                data[field] = self._error()
        obj = cls.__new__(cls)
        obj.__dict__.update(data)
        rid = data.get("resource_id")
        if rid is not None:
            obspy_bind(rid, obj)
        return obj

    def new_each(self, name: str, columns: dict[str, list]) -> list:
        """
        `new()` of each row of ``columns`` (lists of one length): the same
        objects, without a call per object.
        """
        cls, static, containers, errors, known = self._spec(name)
        assert static is not None and known.issuperset(columns), name
        base = dict(static)
        base.update(dict.fromkeys(containers))  # (in `new()`'s key order)
        names = tuple(columns)
        given = tuple(f for f in containers if f in columns)
        for field in containers:
            if field not in columns:
                base[field] = _frozen.EMPTY
        bound = "resource_id" in base
        make, update, error = cls.__new__, base.copy, self._error
        frozen, empty = _frozen.FrozenList, _frozen.EMPTY
        out = []
        for row in zip(*columns.values(), strict=True):
            data = update()
            data.update(zip(names, row, strict=True))
            for field in given:
                v = data[field]
                if type(v) is not frozen:
                    data[field] = frozen(v) if v else empty
            for field in errors:
                if data[field] is None:
                    data[field] = error()
            obj = make(cls)
            obj.__dict__.update(data)
            if bound and data["resource_id"] is not None:
                obspy_bind(data["resource_id"], obj)
            out.append(obj)
        return out

    def rid(self, rid: str):
        return frozen_rids([obspy_rid(rid)])[0]

    def rids(self, values: list) -> list:
        """`rid()` of each id string (None stays None)."""
        return frozen_rids(obspy_rids(values))

    def times(self, values: np.ndarray) -> list:
        return to_utcdatetimes(values)

    def time(self, value):
        """A time of either kind as this kind's (a new object; a UTCDateTime
        copies its nanoseconds)."""
        return UTCDateTime(value)

    def waveform_id(self, net, sta, loc, cha, uri):
        return self.new(
            "WaveformStreamID",
            network_code=net,
            station_code=sta,
            location_code=loc,
            channel_code=cha,
            resource_uri=uri,
        )

    def finish_event(self, event):
        # (Not ObsPy's ``scope_resource_ids()``, which cannot change a
        # frozen event's ids: its references are bound to its objects.)
        from seis.core.tables import _scope_references

        _scope_references(event)
        return event

    def set_own(self, obj, name: str, value) -> None:
        """Give ``obj`` one of seis's own fields, in its ``extra`` under
        seis's `NAMESPACE`."""
        # (On an object this kit has just made: written directly.)
        extra = obj.__dict__.get("extra")
        if extra is None:
            extra = obj.__dict__["extra"] = self._attribs()
        if not isinstance(value, str):
            value = float(value)
        extra.__dict__[name] = self._attribs(value=value, namespace=NAMESPACE)

    def models(self, values: tuple) -> list:
        """ObsPy objects of an ``objects`` cell."""
        to_kind = Converter(self).obj
        return [to_kind(v, "", 0) for v in values]

    def catalog(self, events: list, **attributes):
        attributes.setdefault("resource_id", self.rid(new_ids("tables/catalog", 1)[0]))
        if attributes.get("comments") is None:
            attributes["comments"] = []  # (QuakeML writing iterates them)
        return self._ev.Catalog(events=events, **attributes)


_ERROR_FIELDS = (
    "uncertainty",
    "lower_uncertainty",
    "upper_uncertainty",
    "confidence_level",
)

_PLAIN = frozenset({str, float, int, bool})


class Converter:
    """
    Copies of ObsPy or obsplus pydantic event objects as objects of the
    kind of kit ``k``, made as the kit makes them (no validation, no ObsPy
    setters) and sharing nothing mutable with the source.

    Fields the target class lacks are dropped (ObsPy-only fields such as
    nodal-plane errors and ``extra`` going to pydantic, ``seed_string``
    going to ObsPy, where it is derived); pydantic waveform ids get
    ``seed_string`` from their codes. Times convert exactly to ObsPy and
    to the nearest microsecond to pydantic. An object without a resource
    id gets `generated_id()` from the id of the object holding it, as
    the reader gives it. A pydantic origin needs a time
    (`MissingOriginTimeError`).
    """

    def __init__(self, k):
        self.k = k
        self.new = k.new
        self.rid = k.rid
        self.to_pydantic = k.kind == "pydantic"
        self._plans: dict = {}

    def _plan(self, name: str) -> tuple:
        plan = self._plans.get(name)
        if plan is None:
            fields = self.k.fields(name)
            plan = self._plans[name] = (
                tuple(f for f in fields if f != "resource_id"),
                "resource_id" in fields,
                _snake(name),
            )
        return plan

    def obj(
        self, x, parent: str, i: int, rid: str | None = None, key: str | None = None
    ):
        """
        ``x`` as the target kind; ``parent`` and ``i`` make its id when it
        has none (``rid`` overrides it; a list's items get theirs from
        `child_ids()`). The ids made for its children start with its
        id, or with ``key`` when given (an event's id in the tables, ``x#2``
        for a copy, as the reader makes them).
        """
        name = type(x).__name__
        if name == "ResourceIdentifier":
            return self.rid(x.id)
        fields, has_rid, kind = self._plan(name)
        d = x.__dict__
        values = {}
        own = parent
        if has_rid:
            if rid is None:
                r = d.get("resource_id")
                rid = r.id if r is not None and r.id else generated_id(parent, kind, i)
            values["resource_id"] = self.rid(rid)
            own = rid if key is None else key
        for f in fields:
            v = d.get(f)
            if v is not None:
                values[f] = self.value(v, own)
        if self.to_pydantic:
            if name == "WaveformStreamID" and values.get("seed_string") is None:
                values["seed_string"] = ".".join(
                    values.get(f"{c}_code") or ""
                    for c in ("network", "station", "location", "channel")
                )
            if name == "Origin" and values.get("time") is None:
                raise MissingOriginTimeError(own)
        out = self.new(name, **values)
        table = OWN_FIELD_CLASSES.get(name)
        if table is not None:
            self._own_fields(d, out, table)
        return out

    def _own_fields(self, d: dict, out, table: str) -> None:
        """seis's own fields of an object of ``table`` (``d``, its
        ``__dict__``) on its copy ``out``: from an ObsPy ``extra`` or a
        pydantic comment, as the target kind holds them
        (`ObsPyKit.set_own()`)."""
        extra = d.get("extra")
        own = _extra_fields(extra, table) if extra else {}
        if not self.to_pydantic:
            comments = out.__dict__["comments"]
            tagged, values = _comment_fields([c.text for c in comments], table)
            if values:
                # (A new list: the copy's is frozen, and may be shared.)
                out.__dict__["comments"] = type(comments)(
                    c for c, x in zip(comments, tagged, strict=True) if not x
                )
                _fill(own, values)
        for name, value in own.items():
            if not _missing(value):
                self.k.set_own(out, name, value)

    def value(self, v, parent: str):
        t = type(v)
        if t in _PLAIN:
            return v
        if t is list or t is tuple or t is _frozen.FrozenList:
            rids = None
            if v and "resource_id" in getattr(v[0], "__dict__", ()):
                rids = child_ids(v, parent, _snake(type(v[0]).__name__))
            return [
                e
                if type(e) in _PLAIN
                else self.value_at(e, parent, j, None if rids is None else rids[j])
                for j, e in enumerate(v)
            ]
        return self.value_at(v, parent, 0)

    def value_at(self, v, parent: str, i: int, rid: str | None = None):
        if isinstance(v, UTCDateTime | _dt.datetime):
            return self.k.time(v)
        if isinstance(v, np.generic):  # (ObsPy's QuantityError keeps them)
            return v.item()
        return self.obj(v, parent, i, rid)


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def convert_events(events: list, keys: list, k) -> tuple[list, list, list]:
    """
    The events converted by `Converter`, their keys, and the keys
    of the events left out because a pydantic origin lacks a time. An
    event keeps its id; one without gets its key.
    """
    convert = Converter(k)
    out, kept, skipped = [], [], []
    for e, key in zip(events, keys, strict=True):
        try:
            event = convert.obj(e, key, 0, rid=_rid(e.resource_id) or key, key=key)
        except MissingOriginTimeError:
            skipped.append(key)
            continue
        out.append(k.finish_event(event))
        kept.append(key)
    return out, kept, skipped


def warn_untimed(skipped: list) -> None:
    """One warning about events left out of a pydantic output."""
    _warn.warn_events(
        EventSkippedWarning,
        "have origins without a time, which obsplus pydantic origins require, "
        "and are left out; convert with to_catalog or to_tables to keep them",
        skipped,
    )


def catalog_attributes(catalog, k) -> dict:
    """The catalog's own attributes (id, description, comments, creation
    info) as kit ``k`` builds them."""
    convert = Converter(k)
    d = catalog.__dict__
    rid = _rid(d.get("resource_id")) or new_ids("tables/catalog", 1)[0]
    comments = d.get("comments") or []
    return {
        "resource_id": k.rid(rid),
        "description": d.get("description"),
        "comments": [convert.obj(c, rid, i) for i, c in enumerate(comments)],
        "creation_info": (
            None
            if d.get("creation_info") is None
            else convert.obj(d["creation_info"], rid, 0)
        ),
    }


def updated(obj, updates: dict):
    """
    A shallow copy of ``obj`` (ObsPy or pydantic) with the attributes
    ``updates``, sharing every other attribute; ``obj`` is not changed. An
    ObsPy copy gets its own resource id object, bound to it, and a new
    resource id is bound to its object.
    """
    if hasattr(type(obj), "model_fields"):  # pydantic
        return _model(
            type(obj),
            {**obj.__dict__, **updates},
            obj.__pydantic_fields_set__ | updates.keys(),
        )
    target = type(obj).__new__(type(obj))
    target.__dict__.update(obj.__dict__)
    if _frozen.is_frozen(obj):
        updates = {
            k: _frozen.FrozenList(v) if type(v) is list else v
            for k, v in updates.items()
        }
    rid = obj.__dict__.get("resource_id")
    if rid is not None and "resource_id" not in updates:
        updates = {"resource_id": rid_for(obj, rid.id), **updates}
    target.__dict__.update(updates)
    rid = updates.get("resource_id")
    if rid is not None:
        obspy_bind(rid, target)
    return target


def own_lists(obj, updates: dict | None = None) -> dict[str, list]:
    """
    ``updates`` plus a copy of every other list attribute of ``obj`` (an
    ObsPy or pydantic event or catalog: picks, origins, comments, events,
    ...), so that a shallow copy made with them (`updated()`) shares
    the elements with ``obj`` but none of its lists.
    """
    updates = {} if updates is None else updates
    out = {k: list(v) for k, v in obj.__dict__.items() if type(v) is list}
    out.update(updates)
    return out


def with_ids(event, key: str, k) -> dict:
    """
    The child lists of an event that hold objects without a resource id
    (or origins with arrivals without one), with those objects replaced by
    copies that carry the ids the tables gave them, so that outputs can
    refer to them; an event without an id also takes its id of the tables
    (``resource_id``). The event and its objects are not changed. An
    object shared by events gets a copy in each, carrying the id of that
    event's tables (``.../e/pick/0``, ``.../f/pick/0``).
    """

    def has_id(o) -> bool:
        return bool(_rid(o.resource_id))

    out = {} if _rid(event.resource_id) else {"resource_id": k.rid(key)}
    for attr, kind in KINDS.items():
        if attr == "arrivals":
            continue
        objs = getattr(event, attr)
        if all(
            has_id(o) and (attr != "origins" or all(has_id(a) for a in o.arrivals))
            for o in objs
        ):
            continue
        new = []
        for o, rid in zip(objs, child_ids(objs, key, kind), strict=True):
            changes = {}
            if _rid(o.resource_id) != rid:
                changes["resource_id"] = k.rid(rid)
            if attr == "origins":
                arrival_ids = child_ids(o.arrivals, rid, "arrival")
                if any(
                    _rid(a.resource_id) != i
                    for a, i in zip(o.arrivals, arrival_ids, strict=True)
                ):
                    changes["arrivals"] = [
                        a
                        if _rid(a.resource_id) == i
                        else updated(a, {"resource_id": k.rid(i)})
                        for a, i in zip(o.arrivals, arrival_ids, strict=True)
                    ]
            new.append(updated(o, changes) if changes else o)
        out[attr] = new
    return out


def lacks_ids(event) -> bool:
    """
    Whether an object of ``event`` (or an arrival of its origins) has no
    resource id, so that `with_ids()` gives it one: by copying it
    (or, for arrivals, the origin holding them, which keeps its id), so
    that references to the objects of the event may need binding to the
    copies.
    """
    d = event.__dict__
    for attr in _ID_LISTS:
        for o in d[attr]:
            rid = o.__dict__.get("resource_id")
            if rid is None or not rid.id:
                return True
    return any(
        not _rid(a.__dict__.get("resource_id"))
        for o in d["origins"]
        for a in o.__dict__["arrivals"]
    )


#: The event lists whose objects have ids of the tables.
_ID_LISTS = tuple(attr for attr in KINDS if attr != "arrivals")


@contextmanager
def paused_gc():
    """
    Pause the cyclic garbage collector while many objects are made (the
    objects hold no cycles to collect, and the collections it would start
    take most of the time otherwise); its previous state is restored.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


_KITS: dict = {}


def kit(output: str, like=None):
    """
    The object maker of an output type (``"pydantic"`` or ``"obspy"``),
    made once (its caches are of classes, not of objects). Pydantic objects
    are of seis's classes, or of obsplus's where ``like`` is an obsplus
    Catalog or Event that they join.
    """
    schema = pydantic_schema(like) if output == "pydantic" else None
    k = _KITS.get(schema)
    if k is None:
        k = _KITS[schema] = ObsPyKit() if schema is None else PydanticKit(schema)
    return k


SCHEMAS_BY_COLUMN: dict[str, str] = {}
for _schema in SCHEMAS.values():
    SCHEMAS_BY_COLUMN.update(_schema)


def new_ids(prefix: str, n: int) -> list[str]:
    """
    ``n`` new resource ids ``smi:local/seis/<prefix>/<uuid>``: the one id
    minter of seis (`seis.core.tables.new_ids()` adds the program). The
    uuids are random (version 4) as `uuid.uuid4()` makes them, from one
    `os.urandom()` call for all.
    """
    n = max(index(n), 0)  # (any integer, as ``range(n)``)
    head = f"smi:local/seis/{prefix}/"
    raw = np.frombuffer(os.urandom(16 * n), dtype=np.uint8).reshape(n, 16).copy()
    raw[:, 6] = raw[:, 6] & 0x0F | 0x40  # version 4
    raw[:, 8] = raw[:, 8] & 0x3F | 0x80  # RFC 4122 variant
    h = raw.tobytes().hex()
    return [
        f"{head}{h[i : i + 8]}-{h[i + 8 : i + 12]}-{h[i + 12 : i + 16]}-"
        f"{h[i + 16 : i + 20]}-{h[i + 20 : i + 32]}"
        for i in range(0, 32 * n, 32)
    ]


class _Columns:
    """Python values of a table's columns: None for "", NaN and NaT."""

    def __init__(self, df: pd.DataFrame, k):
        self.df, self.k, self._cache = df, k, {}

    def __getitem__(self, name: str) -> list:
        out = self._cache.get(name)
        if out is None:
            out = self._cache[name] = self._values(name)
        return out

    def _values(self, name: str) -> list:
        kind = SCHEMAS_BY_COLUMN[name]
        col = self.df[name]
        # Most columns of real tables are empty: those cost one check.
        if kind == "str":
            if not (col != "").any():
                return [None] * len(col)
            return [v if v else None for v in col.tolist()]
        if kind == "float":
            values = col.to_numpy(dtype=np.float64)
            missing = np.isnan(values)
            if missing.all():
                return [None] * len(values)
            return np.where(missing, None, values).tolist()
        if kind == "time":
            values = col.to_numpy()
            if np.isnat(values).all():
                return [None] * len(values)
            return self.k.times(values)
        if kind == "optional_bool":
            return [None if v is pd.NA else bool(v) for v in col.tolist()]
        if kind == "objects":
            models = self.k.models
            return [models(v) if v else [] for v in col.tolist()]
        # The builders read no "bool" column (``preferred`` is a table flag).
        assert kind == "comments", kind
        # Comment ids follow from their parent's, so builds are repeatable.
        new, rid = self.k.new, self.k.rid
        key = "resource_id" if "resource_id" in self.df else "event_id"
        return [
            [
                new("Comment", resource_id=rid(f"{parent}/comment/{i}"), text=t)
                for i, t in enumerate(v)
            ]
            if v
            else []
            for parent, v in zip(self.df[key].tolist(), col.tolist(), strict=True)
        ]

    def ints(self, name: str) -> list:
        return [None if v is None else int(v) for v in self[name]]

    def rids(self, name: str) -> list:
        return self.k.rids(self[name])

    def creation_infos(self) -> list:
        cols = {
            "creation_time": self["creation_time"],
            "author": self["author"],
            "author_uri": self.rids("author_uri"),
            "agency_id": self["agency_id"],
            "agency_uri": self.rids("agency_uri"),
            "version": self["version"],
        }
        if _all_none(*cols.values()):
            return cols["creation_time"]
        given = _has_values(list(cols.values()))
        if all(given):  # (results: every row stamped)
            return self.k.new_each("CreationInfo", cols)
        rows = [i for i, g in enumerate(given) if g]
        out: list = [None] * len(given)
        made = self.k.new_each(
            "CreationInfo", {n: [v[i] for i in rows] for n, v in cols.items()}
        )
        for i, obj in zip(rows, made, strict=True):
            out[i] = obj
        return out

    def errors(self, prefix: str = "") -> list:
        new = self.k.new
        cols = (
            self[f"{prefix}uncertainty"],
            self[f"{prefix}lower_uncertainty"],
            self[f"{prefix}upper_uncertainty"],
            self[f"{prefix}confidence_level"],
        )
        if _all_none(*cols):
            return cols[0]
        return [
            None
            if x is None and lo is None and hi is None and c is None
            else new(
                "QuantityError",
                uncertainty=x,
                lower_uncertainty=lo,
                upper_uncertainty=hi,
                confidence_level=c,
            )
            for x, lo, hi, c in zip(*cols, strict=True)
        ]

    def waveform_ids(self) -> list:
        make = self.k.waveform_id
        cols = (
            self.df[k].tolist() for k in ("network", "station", "location", "channel")
        )
        uris = self.rids("waveform_resource_uri")
        return [
            make(n, s, loc, c, u) if (n or s or loc or c or u is not None) else None
            for n, s, loc, c, u in zip(*cols, uris, strict=True)
        ]


def _any(*values) -> bool:
    return any(v is not None for v in values)


def _has_values(columns: list[list]) -> list[bool]:
    """Whether each row has a value (not None) in any of the columns."""
    n = len(columns[0]) if columns else 0
    out = np.zeros(n, dtype=bool)
    for col in columns:
        if not _nothing(col):
            out |= np.fromiter(map(is_not, col, repeat(None)), bool, n)
    return out.tolist()


def _all_none(*columns: list) -> bool:
    """Whether every value of the columns is None (by identity, see
    `_nothing()`)."""
    return all(_nothing(c) for c in columns)


def build_picks(df: pd.DataFrame, k) -> list:
    """Picks of the rows of a picks table, in row order."""
    c = _Columns(df, k)
    rows = zip(
        c.rids("resource_id"),
        c["time"],
        c.errors(),
        c.waveform_ids(),
        c.rids("filter_id"),
        c.rids("method_id"),
        c["horizontal_slowness"],
        c["backazimuth"],
        c.errors("horizontal_slowness_"),
        c.errors("backazimuth_"),
        c.rids("slowness_method_id"),
        c["onset"],
        c["phase_hint"],
        c["polarity"],
        c["evaluation_mode"],
        c["evaluation_status"],
        c.creation_infos(),
        c["comments"],
        strict=True,
    )
    new = k.new
    return [
        new(
            "Pick",
            resource_id=r[0],
            time=r[1],
            time_errors=r[2],
            waveform_id=r[3],
            filter_id=r[4],
            method_id=r[5],
            horizontal_slowness=r[6],
            backazimuth=r[7],
            horizontal_slowness_errors=r[8],
            backazimuth_errors=r[9],
            slowness_method_id=r[10],
            onset=r[11],
            phase_hint=r[12],
            polarity=r[13],
            evaluation_mode=r[14],
            evaluation_status=r[15],
            creation_info=r[16],
            comments=r[17],
        )
        for r in rows
    ]


_ARRIVAL_FLOATS = (
    "time_correction",
    "azimuth",
    "distance",
    "takeoff_angle",
    "time_residual",
    "horizontal_slowness_residual",
    "backazimuth_residual",
    "time_weight",
    "horizontal_slowness_weight",
    "backazimuth_weight",
)


def build_arrivals(df: pd.DataFrame, k) -> list:
    """Arrivals of the rows of an arrivals table."""
    c = _Columns(df, k)
    columns = {
        "resource_id": c.rids("resource_id"),
        "pick_id": c.rids("pick_id"),
        "phase": c["phase"],
        "takeoff_angle_errors": c.errors("takeoff_angle_"),
        "earth_model_id": c.rids("earth_model_id"),
        "creation_info": c.creation_infos(),
        "comments": c["comments"],
        **{n: c[n] for n in _ARRIVAL_FLOATS},
    }
    arrivals = k.new_each("Arrival", columns)
    _set_own(arrivals, c, "arrivals", k)
    return arrivals


def _set_own(objs: list, c: _Columns, table: str, k, names=None) -> None:
    """Give the objects built from the rows of ``c`` their own fields (of
    ``names``, by default all of ``table``)."""
    for name in OWN_FIELDS[table] if names is None else names:
        for obj, value in zip(objs, c[name], strict=True):
            if value is not None:
                k.set_own(obj, name, value)


def _optional(new, name: str, values: dict, **extra):
    return (
        new(name, **values, **extra)
        if _any(*values.values(), *extra.values())
        else None
    )


def build_origins(df: pd.DataFrame, arrivals: dict[tuple, list], k) -> list:
    """
    Origins of the rows of an origins table; ``arrivals`` by (event id,
    origin id).
    """
    c = _Columns(df, k)
    new = k.new
    quality = [c.ints(n) for n in _QUALITY_COUNTS] + [c[n] for n in _QUALITY_OTHER]
    q_names = _QUALITY_COUNTS + _QUALITY_OTHER
    ellipsoid = [c[n] for n in _ELLIPSOID]
    uncertainty = [c[n] for n in _UNCERTAINTY]
    errs = {n: c.errors(f"{n}_") for n in ("time", "latitude", "longitude", "depth")}
    columns = {
        "resource_id": c.rids("resource_id"),
        "time": c["time"],
        "latitude": c["latitude"],
        "longitude": c["longitude"],
        "depth": c["depth"],
        "depth_type": c["depth_type"],
        "time_fixed": c["time_fixed"],
        "epicenter_fixed": c["epicenter_fixed"],
        "reference_system_id": c.rids("reference_system_id"),
        "method_id": c.rids("method_id"),
        "earth_model_id": c.rids("earth_model_id"),
        "origin_type": c["origin_type"],
        "region": c["region"],
        "evaluation_mode": c["evaluation_mode"],
        "evaluation_status": c["evaluation_status"],
        "creation_info": c.creation_infos(),
        "comments": c["comments"],
        "composite_times": c["composite_times"],
        **{f"{n}_errors": v for n, v in errs.items()},
    }
    has_ell = _has_values(ellipsoid)
    has_quality = _has_values(quality)
    has_uncertainty = _has_values(uncertainty)
    ids = list(zip(df["event_id"].tolist(), df["resource_id"].tolist(), strict=True))
    out = []
    for i, rid in enumerate(ids):
        ell = (
            new(
                "ConfidenceEllipsoid",
                **{n: v[i] for n, v in zip(_ELLIPSOID, ellipsoid, strict=True)},
            )
            if has_ell[i]
            else None
        )
        values = {name: col[i] for name, col in columns.items()}
        values["quality"] = (
            new(
                "OriginQuality",
                **{n: v[i] for n, v in zip(q_names, quality, strict=True)},
            )
            if has_quality[i]
            else None
        )
        values["origin_uncertainty"] = (
            new(
                "OriginUncertainty",
                **{n: v[i] for n, v in zip(_UNCERTAINTY, uncertainty, strict=True)},
                confidence_ellipsoid=ell,
            )
            if has_uncertainty[i] or ell is not None
            else None
        )
        values["arrivals"] = arrivals.get(rid, [])
        out.append(new("Origin", **values))
    _set_own(out, c, "origins", k)
    return out


def build_amplitudes(df: pd.DataFrame, k) -> list:
    """Amplitudes of the rows of an amplitudes table."""
    c = _Columns(df, k)
    new = k.new
    windows = [
        new("TimeWindow", begin=b, end=e, reference=r) if _any(b, e, r) else None
        for b, e, r in zip(c["time_begin"], c["time_end"], c["reference"], strict=True)
    ]
    columns = {
        "resource_id": c.rids("resource_id"),
        "generic_amplitude": c["generic_amplitude"],
        "generic_amplitude_errors": c.errors(),
        "type": c["type"],
        "category": c["category"],
        "unit": c["unit"],
        "method_id": c.rids("method_id"),
        "period": c["period"],
        "period_errors": c.errors("period_"),
        "snr": c["snr"],
        "time_window": windows,
        "pick_id": c.rids("pick_id"),
        "waveform_id": c.waveform_ids(),
        "filter_id": c.rids("filter_id"),
        "scaling_time": c["scaling_time"],
        "scaling_time_errors": c.errors("scaling_time_"),
        "magnitude_hint": c["magnitude_hint"],
        "evaluation_mode": c["evaluation_mode"],
        "evaluation_status": c["evaluation_status"],
        "creation_info": c.creation_infos(),
        "comments": c["comments"],
    }
    return [
        new("Amplitude", **{name: col[i] for name, col in columns.items()})
        for i in range(len(df))
    ]


_AXIS_PARTS = ("azimuth", "plunge", "length")


def build_focal_mechanisms(df: pd.DataFrame, k) -> list:
    """Focal mechanisms of the rows of a focal mechanisms table."""
    c = _Columns(df, k)
    new = k.new
    planes = [[c[f"{n}_{j}"] for n in ("strike", "dip", "rake")] for j in (1, 2)]
    axes = {a: [c[f"{a}_{n}"] for n in _AXIS_PARTS] for a in "tpn"}
    preferred = c.ints("preferred_plane")
    counts = c.ints("station_polarity_count")
    columns = {
        "resource_id": c.rids("resource_id"),
        "triggering_origin_id": c.rids("triggering_origin_id"),
        "azimuthal_gap": c["azimuthal_gap"],
        "misfit": c["misfit"],
        "station_distribution_ratio": c["station_distribution_ratio"],
        "method_id": c.rids("method_id"),
        "evaluation_mode": c["evaluation_mode"],
        "evaluation_status": c["evaluation_status"],
        "creation_info": c.creation_infos(),
        "comments": c["comments"],
        "moment_tensor": [v[0] if v else None for v in c["moment_tensor"]],
        "waveform_id": c["waveform_ids"],
    }
    out = []
    loose = []
    for i in range(len(df)):
        p1, p2 = (
            _optional(
                new,
                "NodalPlane",
                {n: v[i] for n, v in zip(("strike", "dip", "rake"), p, strict=True)},
            )
            for p in planes
        )
        nodal = (
            new(
                "NodalPlanes",
                nodal_plane_1=p1,
                nodal_plane_2=p2,
                preferred_plane=preferred[i],
            )
            if _any(p1, p2, preferred[i])
            else None
        )
        # QuakeML's principal axes need T and P, each axis complete
        # (azimuth, plunge and length); the others are own fields.
        axis = {
            a: dict(zip(_AXIS_PARTS, (v[i] for v in cols), strict=True))
            for a, cols in axes.items()
        }
        held = [a for a in "tpn" if None not in axis[a].values()]
        if not {"t", "p"} <= set(held):
            held = []
        principal = (
            new("PrincipalAxes", **{f"{a}_axis": new("Axis", **axis[a]) for a in held})
            if held
            else None
        )
        loose.append([a for a in "tpn" if a not in held])
        values = {name: col[i] for name, col in columns.items()}
        out.append(
            new(
                "FocalMechanism",
                nodal_planes=nodal,
                principal_axes=principal,
                station_polarity_count=counts[i],
                **values,
            )
        )
    names = OWN_FIELDS["focal_mechanisms"]
    _set_own(out, c, "focal_mechanisms", k, [n for n in names if n not in AXIS_FIELDS])
    for i, (obj, axes_out) in enumerate(zip(out, loose, strict=True)):
        for a in axes_out:
            for n in _AXIS_PARTS:
                value = c[f"{a}_{n}"][i]
                if value is not None:
                    k.set_own(obj, f"{a}_{n}", value)
    return out


def build_magnitudes(df: pd.DataFrame, k) -> list:
    """Magnitudes of the rows of a magnitudes table."""
    c = _Columns(df, k)
    columns = {
        "resource_id": c.rids("resource_id"),
        "mag": c["mag"],
        "mag_errors": c.errors("mag_"),
        "magnitude_type": c["magnitude_type"],
        "origin_id": c.rids("origin_id"),
        "method_id": c.rids("method_id"),
        "station_count": c.ints("station_count"),
        "azimuthal_gap": c["azimuthal_gap"],
        "evaluation_mode": c["evaluation_mode"],
        "evaluation_status": c["evaluation_status"],
        "creation_info": c.creation_infos(),
        "comments": c["comments"],
        "station_magnitude_contributions": c["station_magnitude_contributions"],
    }
    new = k.new
    return [
        new("Magnitude", **{name: col[i] for name, col in columns.items()})
        for i in range(len(df))
    ]


def build_station_magnitudes(df: pd.DataFrame, k) -> list:
    """
    Station magnitudes of the rows of ``df``: a magnitudes table (its
    ``magnitude_type`` the station magnitude type) with the further text
    columns ``amplitude_id``, ``network``, ``station``, ``location``,
    ``channel`` and ``waveform_resource_uri``.
    """
    c = _Columns(df, k)
    rid = k.rid
    columns = {
        "resource_id": c.rids("resource_id"),
        "origin_id": c.rids("origin_id"),
        "mag": c["mag"],
        "mag_errors": c.errors("mag_"),
        "station_magnitude_type": c["magnitude_type"],
        "amplitude_id": [rid(a) if a else None for a in df["amplitude_id"].tolist()],
        "method_id": c.rids("method_id"),
        "waveform_id": c.waveform_ids(),
        "creation_info": c.creation_infos(),
        "comments": c["comments"],
    }
    return [
        k.new("StationMagnitude", **{name: col[i] for name, col in columns.items()})
        for i in range(len(df))
    ]


def group(objs: list, keys: list) -> dict:
    """The objects of each key, in order."""
    out: dict[str, list] = {}
    for o, key in zip(objs, keys, strict=True):
        out.setdefault(key, []).append(o)
    return out


def build_children(tables, k) -> dict[str, dict[str, list]]:
    """
    Children of each event, by table name and event id (origins carry
    their arrivals).
    """

    def by_event(name, objs):
        return group(objs, getattr(tables, name)["event_id"].tolist())

    # By (event, origin): origin ids may repeat across events.
    arrivals = group(
        build_arrivals(tables.arrivals, k),
        list(
            zip(
                tables.arrivals["event_id"].tolist(),
                tables.arrivals["origin_id"].tolist(),
                strict=True,
            )
        ),
    )
    return {
        "picks": by_event("picks", build_picks(tables.picks, k)),
        "origins": by_event("origins", build_origins(tables.origins, arrivals, k)),
        "amplitudes": by_event("amplitudes", build_amplitudes(tables.amplitudes, k)),
        "focal_mechanisms": by_event(
            "focal_mechanisms", build_focal_mechanisms(tables.focal_mechanisms, k)
        ),
        "magnitudes": by_event("magnitudes", build_magnitudes(tables.magnitudes, k)),
    }


CHILDREN = ("picks", "amplitudes", "focal_mechanisms", "origins", "magnitudes")


def build_events(tables, k) -> list:
    """Events of event tables, in the order of the events table."""
    children = build_children(tables, k)
    c = _Columns(tables.events, k)
    new = k.new
    descriptions = [
        ([new("EventDescription", text=t, type=ty)] if _any(t, ty) else []) + more
        for t, ty, more in zip(
            c["event_description"],
            c["event_description_type"],
            c["other_event_descriptions"],
            strict=True,
        )
    ]
    source = tables.events["source_id"].to_numpy(dtype=object)
    keys = tables.events["event_id"].to_numpy(dtype=object)
    columns = {
        "resource_id": [k.rid(r) for r in np.where(source == "", keys, source)],
        "event_type": c["event_type"],
        "event_type_certainty": c["event_type_certainty"],
        "creation_info": c.creation_infos(),
        "preferred_origin_id": c.rids("preferred_origin_id"),
        "preferred_magnitude_id": c.rids("preferred_magnitude_id"),
        "preferred_focal_mechanism_id": c.rids("preferred_focal_mechanism_id"),
        "event_descriptions": descriptions,
        "station_magnitudes": c["station_magnitudes"],
        "comments": c["comments"],
    }
    out = []
    for i, eid in enumerate(tables.events["event_id"].tolist()):
        values = {name: col[i] for name, col in columns.items()}
        for name in CHILDREN:
            values[name] = children[name].get(eid, [])
        out.append(k.finish_event(new("Event", **values)))
    return out


def build_catalog(tables, output: str = "pydantic"):
    """
    A pydantic or ObsPy catalog of event tables. An event takes its
    ``source_id`` as its resource id (its ``event_id`` without one). Events
    with an origin without a time are left out of a pydantic catalog, with
    one warning.
    """
    k = kit(output)
    if output == "pydantic":
        untimed = tables.origins["time"].isna().to_numpy()
        if untimed.any():
            skipped = pd.unique(
                tables.origins["event_id"].to_numpy(dtype=object)[untimed]
            )
            warn_untimed(skipped.tolist())
            tables = drop_events(tables, set(skipped))
    with paused_gc():
        return k.catalog(build_events(tables, k))


def drop_events(tables, gone: set):
    """Event tables without the events ``gone``."""
    return type(tables)._trusted(
        {
            name: df[~isin(df["event_id"], gone)].reset_index(drop=True)
            for name, df in tables.as_dict().items()
        }
    )


__all__ = [
    "Converter",
    "ObsPyKit",
    "PydanticKit",
    "build_catalog",
    "build_children",
    "build_events",
    "child_ids",
    "content_digest",
    "convert_events",
    "generated_id",
    "kit",
    "lacks_ids",
    "own_lists",
    "paused_gc",
    "pick_columns",
    "read_events",
    "updated",
    "with_ids",
]
