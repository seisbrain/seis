"""
ObsPy's event objects: how seis makes them, and binds their references.

One of the modules that need ObsPy (with `seis.core._frozen`, the classes it
makes); `seis.core` imports it only to take or make ObsPy objects, so event
tables and pydantic catalogs work without it.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np
from obspy import UTCDateTime
from obspy.core import event as _ev
from obspy.core.event import resourceid as _resourceid
from obspy.core.util import AttribDict

from seis.core import _frozen, _objects
from seis.core._schema import NAMESPACE
from seis.core.tables import PREFERRED
from seis.core.times import to_utcdatetimes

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
        self.error = _frozen_maker(obspy_error, "QuantityError")
        self.attribs = _frozen_maker(obspy_attribs, "AttribDict")

    def fields(self, name: str) -> tuple:
        """The attributes of class ``name`` (its properties and containers)."""
        cls = getattr(_ev, name)
        if not hasattr(cls, "_properties"):  # QuantityError, an AttribDict
            return _objects.ERROR_FIELDS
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
            return self.error(**values) if name == "QuantityError" else cls(**values)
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
        base.update(dict.fromkeys(containers))  # (in `new()`'s key order)
        names = tuple(columns)
        given = tuple(f for f in containers if f in columns)
        for field in containers:
            if field not in columns:
                base[field] = _frozen.EMPTY
        bound = "resource_id" in base
        make, update, error = cls.__new__, base.copy, self.error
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

    def exact(self, ns: int) -> UTCDateTime:
        """The time of integer nanoseconds since 1970 (of any size)."""
        return UTCDateTime(ns=ns)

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

    def models(self, values: tuple) -> list:
        """ObsPy objects of an ``objects`` cell."""
        to_kind = _objects.Converter(self).obj
        return [to_kind(v, "", 0) for v in values]

    def catalog(self, events: list, **attributes):
        attributes.setdefault(
            "resource_id", self.rid(_objects.new_ids("tables/catalog", 1)[0])
        )
        if attributes.get("comments") is None:
            attributes["comments"] = []  # (QuakeML writing iterates them)
        return self._ev.Catalog(events=events, **attributes)


def updated(obj, updates: dict):
    """`seis.core._objects.updated()` of an ObsPy object."""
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


def scope_references(event) -> None:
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
            obspy_bind(rid, obj)

    _event_references(event, bind)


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
            changes[name] = rid_for(obj, rid.id)
            obspy_bind(changes[name], target)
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
    return updated(obj, changes)


def relink(event, updates: dict, force: bool = False) -> None:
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
            lookup[attr] = first_by_id(o for o in new if o.resource_id is not None)


def first_by_id(objs) -> dict:
    """
    {id: object} of ``objs``, the first of those that repeat an id: the one
    the tables keep (see `seis.core.tables._finish()`).
    """
    out = {}
    for o in objs:
        out.setdefault(o.resource_id.id, o)
    return out


def bind_references(event, updates: dict, added: dict) -> None:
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
            table = lookup[attr] = first_by_id(
                o for o in getattr(event, attr) if o.resource_id
            )
        obj = table.get(rid.id)
        if obj is not None:
            obspy_bind(rid, obj)

    for objs in added.values():
        for obj in objs:
            _walk_references(obj, bind)
    for name, column in PREFERRED.items():
        if column in updates:
            bind(updates[column], name)
