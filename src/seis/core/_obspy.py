"""
ObsPy's event objects: how seis makes and copies them, and binds their
references.

The module that needs ObsPy: `seis.core` imports it only to take or make ObsPy
objects, so event tables and pydantic catalogs work without it.
"""

from __future__ import annotations

import copy
import os
import warnings

import numpy as np

from seis._optional import import_obspy
from seis.core import _objects
from seis.core._schema import ERROR_FIELDS, NAMESPACE
from seis.core.tables import PREFERRED, events_of
from seis.core.times import to_utcdatetimes

import_obspy()  # (its error names the extra)
# isort: split
from obspy import UTCDateTime  # noqa: E402
from obspy.core import event as _ev  # noqa: E402
from obspy.core.event import resourceid as _resourceid  # noqa: E402
from obspy.core.util import AttribDict  # noqa: E402

# ------------------------------------------------- resource ids and errors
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
    rid.set_referred_object(obj, warn=False)


def _makers(fast: bool) -> tuple:
    """The makers of resource ids, bindings, errors and attribute dicts:
    ours if ``fast``, else ObsPy's own."""
    if fast:
        return _obspy_rid, _obspy_rids, _obspy_bind, _obspy_error, _obspy_attribs
    return _RID, _slow_rids, _slow_bind, _QE, AttribDict


#: The makers used: ours where they agree with ObsPy's, else ObsPy's.
obspy_rid, obspy_rids, obspy_bind, obspy_error, obspy_attribs = _makers(_agree())


class ObsPyKit(_objects.Kit):
    """
    Makes ObsPy event objects with the attributes their ``__init__`` would
    set (every property, empty containers, ``QuantityError`` for errors, the
    resource id bound to its object), from values of the right types.
    """

    kind = "obspy"

    def __init__(self):
        self._specs = {}
        self.error = obspy_error
        self.attribs = obspy_attribs

    def fields(self, name: str) -> tuple:
        """The attributes of class ``name`` (its properties and containers)."""
        cls = getattr(_ev, name)
        if not hasattr(cls, "_properties"):  # QuantityError, an AttribDict
            return ERROR_FIELDS
        return tuple(k for k, _ in cls._properties) + tuple(cls._containers)

    def _spec(self, name):
        spec = self._specs.get(name)
        if spec is None:
            cls = getattr(_ev, name)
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
            return self.error(**values) if name == "QuantityError" else cls(**values)
        assert known.issuperset(values), set(values) - known
        data = dict(static)
        data.update(values)
        for field in containers:
            if data.get(field) is None:
                data[field] = []
        for field in errors:
            if data[field] is None:
                data[field] = self.error()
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
        names = tuple(columns)
        bound = "resource_id" in base
        make, update, error = cls.__new__, base.copy, self.error
        out = []
        for row in zip(*columns.values(), strict=True):
            data = update()
            data.update(zip(names, row, strict=True))
            for field in containers:
                if data.get(field) is None:
                    data[field] = []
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
        return obspy_rid(rid)

    def rids(self, values: list) -> list:
        """`rid()` of each id string (None stays None)."""
        return obspy_rids(values)

    def exact(self, ns: int) -> UTCDateTime:
        """The time of integer nanoseconds since 1970 (of any size)."""
        return UTCDateTime(ns=ns)

    def times(self, values: np.ndarray) -> list:
        return to_utcdatetimes(values)

    def time(self, value):
        """A time of either kind as this kind's (a new object; a UTCDateTime
        copies its nanoseconds)."""
        return UTCDateTime(value)

    def finish_event(self, event):
        scope_references(event)
        return event

    def set_own(self, obj, name: str, value) -> None:
        """Give ``obj`` one of seis's own fields, in its ``extra`` under
        seis's `NAMESPACE`."""
        # (On an object this kit has just made: written directly.)
        extra = obj.__dict__.get("extra")
        if extra is None:
            extra = obj.__dict__["extra"] = self.attribs()
        if not isinstance(value, str):
            value = float(value)
        extra.__dict__[name] = self.attribs(value=value, namespace=NAMESPACE)

    def catalog(self, events: list, **attributes):
        attributes.setdefault(
            "resource_id", self.rid(_objects.new_ids("tables/catalog", 1)[0])
        )
        if attributes.get("comments") is None:
            attributes["comments"] = []  # (QuakeML writing iterates them)
        return _ev.Catalog(events=events, **attributes)


def updated(obj, updates: dict):
    """`seis.core._objects.updated()` of an ObsPy object: ``obj`` itself."""
    obj.__dict__.update(updates)
    rid = updates.get("resource_id")
    if rid is not None:
        obspy_bind(rid, obj)
    return obj


#: The values that copies of an object share with it.
_SHARED = frozenset({type(None), str, float, int, bool})


def copied(obj):
    """
    A copy of an ObsPy catalog or event, which shares nothing that can be
    changed with it, as its ``copy()`` (which takes some five times as long).
    The references of each event are bound to the objects of the copy.
    """
    if isinstance(obj, _ev.Event | _ev.Catalog):
        for event in events_of(obj):
            pin_references(event)
    return _copied(obj)


def _copied(v):
    if type(v) in _SHARED:
        return v
    if type(v) is list:
        return [x if type(x) in _SHARED else _copied(x) for x in v]
    if type(v) is UTCDateTime:
        return UTCDateTime(ns=v.ns, precision=v.precision)
    if isinstance(v, _RID):
        return obspy_rid(v.id)
    if not isinstance(v, AttribDict | _ev.Catalog):
        return copy.deepcopy(v)
    new = object.__new__(type(v))
    d = new.__dict__
    for name, x in v.__dict__.items():
        d[name] = x if type(x) in _SHARED else _copied(x)
    if d.get("resource_id") is not None:
        obspy_bind(d["resource_id"], new)
    if isinstance(v, _ev.Event):
        scope_references(new)
    return new


# ------------------------------------------------------------- references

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


def _walk_references(obj, bind) -> None:
    """``bind(rid, event list)`` for every reference within ``obj``."""
    refs, nested, containers = _plan(type(obj))
    d = obj.__dict__
    for name in refs:
        bind(d.get(name), _REFERENCE_TARGETS[name])
    for name in nested:
        if d.get(name) is not None:
            _walk_references(d[name], bind)
    for name in containers:
        for part in d.get(name) or ():
            if hasattr(part, "_properties"):
                _walk_references(part, bind)


def _event_references(event, visit, parts=None) -> None:
    """``visit(rid, event list)`` for every reference within an ObsPy
    event's objects (or ``parts`` of them) and its preferred ids."""
    for obj in _objects_of(event) if parts is None else parts:
        _walk_references(obj, visit)
    for name, column in PREFERRED.items():
        visit(getattr(event, column), name)


def _objects_of(event):
    for name in _objects.KINDS:
        if name != "arrivals":  # (their origins hold them)
            yield from getattr(event, name)


def scope_references(event, parts=None) -> None:
    """Bind the references within ``event`` (arrivals' picks, preferred
    ids, ...), or within ``parts`` of its objects and its preferred ids, to
    its objects of their ids, the first of those that repeat an id (the one the
    tables keep), so that they never resolve to an object of another catalog."""
    lookup: dict = {}

    def bind(rid, attr):
        if rid is None:
            return
        table = lookup.get(attr)
        if table is None:
            table = lookup[attr] = {}
            for o in getattr(event, attr):
                if o.resource_id:
                    table.setdefault(o.resource_id.id, o)
        obj = table.get(rid.id)
        if obj is not None:
            obspy_bind(rid, obj)

    _event_references(event, bind, parts)


def pin_references(event) -> None:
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
