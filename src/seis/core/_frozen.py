"""
Immutable ObsPy event objects: the catalogs seis returns.

Every class of `obspy.core.event` (``Catalog``, ``Event``, ``Origin``,
``Pick``, ``Arrival``, ``Magnitude``, ..., ``QuantityError``) has a
frozen subclass here, of the same name, and ``extra`` is a frozen
``AttribDict``. Setting or deleting an attribute or an item raises, and
their lists (``events``, ``picks``, ``arrivals``, ``comments``, ...) are
`FrozenList`, a ``list`` that refuses every change. ``replace(**changes)``
returns a new object with some attributes changed, sharing the others;
`Catalog.substitute()` and `Event.substitute()` put a new object in
place of one at any depth. Since nothing can change, catalogs share
their unchanged objects: a program's output shares the input's picks.

`freeze()` gives the frozen form of any ObsPy event object (itself if it
is frozen, else a copy), `thaw()` an ordinary, mutable ObsPy copy.
Resource ids are a frozen `ResourceIdentifier`: its id cannot be set, and
ObsPy's code that re-binds an event's ids leaves it as it is. A
``UTCDateTime`` stays ObsPy's (ObsPy warns about changing one, and will
refuse it); the times an object takes in, and those of a copy, are times
of its own. Values in ``extra`` that are not mappings, lists or event
objects (an array, say) are held as they are.

References are ids, as in QuakeML: replacing an object with one of a new
id, or removing it, leaves the references to the old id as they are
(replace them too). Within a replaced event (`Event.replace()`,
`Catalog.substitute()`) and a frozen copy of an event, references bind to
the event's own objects of their ids.

Writing a catalog (``write``, also of one event) hands ObsPy's writers an
ordinary copy (`thaw()`), since some writers add to the objects they are
given; ObsPy's other methods (``filter``, slicing, ``copy``) work on the
frozen objects. ``copy.copy`` and ``copy.deepcopy`` return the object
itself (it cannot change); pickling gives a new frozen object.
"""

from __future__ import annotations

import contextvars
import re
import warnings
from collections.abc import Iterable, Mapping
from typing import Self

from seis.core import _objects
from seis.core._optional import import_obspy

import_obspy()  # (its error names the extra)
# isort: split
from obspy import UTCDateTime  # noqa: E402
from obspy.core import event as _ev  # noqa: E402
from obspy.core.event.base import QuantityError as _QuantityError  # noqa: E402
from obspy.core.util import AttribDict as _AttribDict  # noqa: E402

_RID = _ev.ResourceIdentifier


def _name(cls: type) -> str:
    """A class name as a variable name: ``pick``, ``waveform_stream_id``."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", "_", cls.__name__).lower()


class FrozenList(list):
    """
    A list of the objects of a seis event object (``picks``,
    ``arrivals``, ``comments``, ...) that refuses every change: indexing,
    slicing (into a plain list), iterating, comparing and ``+`` (a new
    plain list) work as on a list. Pass a new list to the holder's
    ``replace()`` instead.
    """

    __slots__ = ()

    def _refuse(self, *args, **kwargs):
        raise TypeError(
            "lists of seis event objects are immutable: pass a new list to "
            "replace(), e.g. event.replace(picks=[*event.picks, new_pick])"
        )

    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse
    append = extend = insert = pop = remove = clear = sort = reverse = _refuse

    def __reduce_ex__(self, protocol):
        # (list's own reduction would append to the new list.)
        return FrozenList, (list(self),)


#: The empty list every frozen object without items shares.
EMPTY = FrozenList()

#: Values that are held as they are.
_SCALARS = frozenset({str, int, float, bool, type(None), bytes, complex})

#: Set while seis binds a frozen resource id (`ResourceIdentifier`).
BINDING = contextvars.ContextVar("seis_frozen_binding", default=False)


class ResourceIdentifier(_RID):
    """
    The resource id of a frozen object, or of one of its references:
    setting its ``id`` (``prefix``, ``uuid``) raises, and ObsPy's code that
    re-binds the ids of an event (an ordinary event built of frozen
    objects, its deepcopy) leaves it bound to the object it was bound to.
    """

    def set_referred_object(self, referred_object, warn=True, parent=None):
        if BINDING.get():
            super().set_referred_object(referred_object, warn=warn, parent=parent)

    def __setattr__(self, name, value):
        if BINDING.get():
            object.__setattr__(self, name, value)
        elif name not in ("_parent_key", "_object_id"):  # (ObsPy's re-binding)
            raise TypeError(
                "the resource ids of seis event objects are immutable: give the "
                "object a new one with replace(resource_id=...)"
            )

    def __delattr__(self, name):
        self.__setattr__(name, None)

    def __reduce_ex__(self, protocol):
        return _RID, (self.id,)  # (an ordinary id, bound to nothing)


def _copied_time(t: UTCDateTime) -> UTCDateTime:
    """A time of its own (ObsPy still lets times change, with a warning)."""
    return UTCDateTime(ns=t.ns, precision=t.precision)


def _refuse_set(self, *args, **kwargs):
    # (Any spelling of the arguments: ``name`` or ``key`` in ObsPy's classes.)
    name = [*args, *kwargs.values()][0]
    cls = type(self).__name__
    raise TypeError(
        f"seis event objects are immutable: cannot set {name!r} of a {cls}; "
        f"use {_name(type(self))}.replace({name}=...) for a new {cls}"
    )


def _refuse_delete(self, *args, **kwargs):
    name = [*args, *kwargs.values()][0]
    cls = type(self).__name__
    raise TypeError(
        f"seis event objects are immutable: cannot delete {name!r} of a "
        f"{cls}; use {_name(type(self))}.replace({name}=None) for a new {cls}"
    )


_BASE: dict[type, type] = {}  # frozen class -> its ObsPy class


class _Frozen:
    """What every frozen class adds to its ObsPy class."""

    __slots__ = ()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.__module__ == __name__:  # (the classes below)
            _BASE[cls] = cls.__bases__[1]

    def __init__(self, *args, **kwargs):
        # ObsPy's constructor on an ordinary object, then a frozen copy of it.
        plain = _BASE[type(self)](*args, **kwargs)
        _Walk(frozen=True).root(plain, self)

    __setattr__ = __setitem__ = _refuse_set
    __delattr__ = __delitem__ = _refuse_delete

    def clear(self):
        """Not supported: seis event objects are immutable.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError(
            f"seis event objects are immutable: cannot clear a {type(self).__name__}"
        )

    def popitem(self):
        """Not supported: seis event objects are immutable.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError(
            f"seis event objects are immutable: cannot pop from a {type(self).__name__}"
        )

    def update(self, *args, **kwargs):
        """Not supported: use ``replace(**changes)``.

        Raises
        ------
        TypeError
            Always.
        """
        cls = type(self).__name__
        raise TypeError(
            f"seis event objects are immutable: cannot update a {cls}; use "
            f"{_name(type(self))}.replace(**changes) for a new {cls}"
        )

    def __copy__(self):
        return self  # (immutable)

    def __deepcopy__(self, memodict=None):
        return self

    def __reduce_ex__(self, protocol):
        # Pickled as an ordinary copy with unbound ids (the same bytes
        # every time), frozen again when unpickled, its references bound
        # by id within each event.
        return _unpickled, (_Walk(frozen=False, bind=False).root(self),)

    def replace(self, **changes) -> Self:
        """Return a new object with some attributes changed.

        The new object shares every other attribute with this one (they are
        immutable), and this one is unchanged. Values are checked and
        converted as ObsPy's attributes convert them (``time="2020-01-01"``
        gives a ``UTCDateTime``, a dict a nested object), and ordinary
        ObsPy objects and lists are frozen (copied).

        Parameters
        ----------
        **changes
            New values of attributes of the object, by name: a list for a
            list attribute (``picks``, ``arrivals``, ``comments``, ...).

        Returns
        -------
        object
            A new object of this class. A new event's references
            (``pick_id``, ``preferred_origin_id``, ...) resolve to its own
            objects.

        Raises
        ------
        TypeError
            For a name that is not an attribute of the class.

        Examples
        --------
        ```python
        from seis import core, examples

        cat = core.to_catalog(examples.load().catalog)
        event = cat[0]
        first = event.picks[0]
        moved = first.replace(time=first.time + 0.05)
        event2 = event.replace(picks=[moved, *event.picks[1:]])
        cat2 = cat.replace(events=[event2, *cat[1:]])
        ```
        """
        new = _objects.updated(self, {})
        for name, value in changes.items():
            _set(new, name, value)
        return new


def _fields(cls: type) -> frozenset:
    """The attributes ``replace()`` takes on a frozen class."""
    base = _BASE[cls]
    if hasattr(base, "_properties"):
        keys = base._property_keys + base._containers  # ty: ignore[missing-attribute]
        return frozenset([*keys, "extra"])
    if base is _ev.Catalog:
        return frozenset(
            {"events", "comments", "description", "resource_id", "creation_info"}
        )
    if base is _QuantityError:
        return frozenset(base.defaults)
    return frozenset()  # (an AttribDict: any key)


def _set(new, name: str, value) -> None:
    """Set attribute ``name`` of the new frozen object ``new`` (made by
    ``replace``) to the frozen form of ``value``, converted as ObsPy's
    setter converts it."""
    cls = type(new)
    fields = _FIELDS[cls]
    d = new.__dict__
    if fields and name not in fields:
        raise TypeError(
            f"{cls.__name__}.replace() got an unexpected attribute {name!r}; "
            f"attributes: {', '.join(sorted(fields))}"
        )
    base = _BASE[cls]
    lists = (
        getattr(base, "_containers", ())
        if base is not _ev.Catalog
        else (
            "events",
            "comments",
        )
    )
    if name in lists:
        if isinstance(value, str | bytes | Mapping) or not isinstance(value, Iterable):
            raise TypeError(f"{name} must be a list, not {type(value).__name__}")
        d[name] = freeze(list(value))
        return
    from seis.core import _obspy  # (which imports this module)

    types = getattr(base, "_property_dict", {})
    if base is _ev.Catalog:
        if name == "resource_id" and isinstance(value, Mapping):
            value = _RID(**value)
        elif name == "creation_info" and not isinstance(value, _ev.CreationInfo | None):
            value = _ev.CreationInfo(**value) if isinstance(value, dict) else None
    elif name in types and type(value) not in _FROZEN:
        # ObsPy's setter (type conversion, finite floats), on a scratch object.
        scratch = object.__new__(base)
        setattr(scratch, name, value)
        value = scratch.__dict__[name]
    if name == "resource_id":
        if value is None and base is _ev.Catalog:
            value = _RID()  # (a catalog always has one)
        if value is None:
            d[name] = None
        else:
            rid = value if isinstance(value, _RID) else _RID(value)
            d[name] = _obspy.rid_for(new, rid.id)
            _obspy.obspy_bind(d[name], new)
        return
    if isinstance(value, _RID):
        value = _obspy.rid_for(new, value.id)  # (a reference of its own)
    elif isinstance(value, UTCDateTime):
        value = _copied_time(value)
    d[name] = freeze(value)


def _doc(base: type) -> str:
    return (
        f"An immutable `obspy.core.event.{base.__name__}`: setting an "
        "attribute or an item raises, and its lists are `FrozenList`. Use "
        "``replace(**changes)`` for a new one with some attributes changed."
    )


class Event(_Frozen, _ev.Event):
    __doc__ = _doc(_ev.Event)

    def replace(self, **changes) -> Self:
        new = _Frozen.replace(self, **changes)
        return _relinked_event(new) if changes else new

    replace.__doc__ = _Frozen.replace.__doc__

    def substitute(self, old, new):
        """Return a new event with one object in it replaced.

        Parameters
        ----------
        old : object
            An object of this event (a pick, an origin, an arrival of an
            origin, ...), found by identity at any depth.
        new : object
            What takes its place (frozen if it is an ordinary ObsPy
            object).

        Returns
        -------
        Event
            A new event: the objects that held ``old`` are new, every other
            object is shared with this event, which is unchanged.

        Raises
        ------
        ValueError
            If ``old`` is not in the event.

        Examples
        --------
        ```python
        from seis import core, examples

        event = core.to_catalog(examples.load().catalog)[0]
        first = event.picks[0]
        event2 = event.substitute(first, first.replace(phase_hint="Pg"))
        ```
        """
        out = _substituted(self, old, freeze(new))
        if out is self:
            raise ValueError(f"{type(old).__name__} {old!r} is not in the event")
        return out

    def write(self, filename, format, **kwargs):
        """Write the event to a file with ObsPy's writers.

        The writer gets an ordinary ObsPy copy (`seis.core.to_obspy()`):
        some writers add to the objects they write. QuakeML without options
        is written by `seis.io.quakeml.write_quakeml()` instead: the bytes
        ObsPy's writer writes, without a copy.

        Parameters
        ----------
        filename : str or file
            As in `obspy.core.event.Event.write()`.
        format : str
            As in ObsPy (``"QUAKEML"``, ...).
        **kwargs
            As in ObsPy.
        """
        _write(self, filename, format, kwargs)


class Catalog(_Frozen, _ev.Catalog):
    __doc__ = _doc(_ev.Catalog)

    def __setitem__(self, *args, **kwargs):
        raise TypeError(
            "seis catalogs are immutable: 'cat[i] = event' would change the "
            "catalog; use cat.replace(events=[...]) or cat.substitute(old, new)"
        )

    def __delitem__(self, *args, **kwargs):
        raise TypeError(
            "seis catalogs are immutable: 'del cat[i]' would change the catalog; "
            "use cat.replace(events=[...])"
        )

    def __iadd__(self, other):
        return self + other

    def append(self, event):
        """Return a new catalog with ``event`` appended.

        Parameters
        ----------
        event : obspy.core.event.Event
            The event (frozen if it is an ordinary ObsPy event).

        Returns
        -------
        Catalog
            A new catalog; this one is unchanged.
        """
        if not isinstance(event, _ev.Event):
            raise TypeError("Append only supports a single Event object as argument.")
        return self.replace(events=[*self.events, event])

    def extend(self, event_list):
        """Return a new catalog with the events of ``event_list`` appended.

        Parameters
        ----------
        event_list : list of Event, or Catalog
            The events.

        Returns
        -------
        Catalog
            A new catalog; this one is unchanged.
        """
        if isinstance(event_list, _ev.Catalog):
            event_list = event_list.events
        if not isinstance(event_list, list) or not all(
            isinstance(e, _ev.Event) for e in event_list
        ):
            raise TypeError("Extend only supports a list of Event objects as argument.")
        return self.replace(events=[*self.events, *event_list])

    def clear(self):
        """Return a new catalog without events.

        Returns
        -------
        Catalog
            A new catalog with this one's id, description and comments and
            no events; this one is unchanged.
        """
        return self.replace(events=[])

    def filter(self, *args, **kwargs):
        """Return a new catalog of the events that match the rules.

        See `obspy.core.event.Catalog.filter()`; the events are shared.

        Parameters
        ----------
        *args
            As in ObsPy (``"magnitude >= 4.0"``, ...).
        **kwargs
            As in ObsPy (``inverse``).

        Returns
        -------
        Catalog
            A new catalog.
        """
        return type(self)(events=super().filter(*args, **kwargs).events)

    def substitute(self, old, new):
        """Return a new catalog with one object in it replaced.

        Parameters
        ----------
        old : object
            An object of this catalog (an event, a pick, an arrival of an
            origin, ...), found by identity at any depth.
        new : object
            What takes its place (frozen if it is an ordinary ObsPy
            object).

        Returns
        -------
        Catalog
            A new catalog: the objects that held ``old`` are new, every
            other object is shared with this catalog, which is unchanged.

        Raises
        ------
        ValueError
            If ``old`` is not in the catalog.

        Examples
        --------
        ```python
        from seis import core, examples

        cat = core.to_catalog(examples.load().catalog)
        first = cat[0].picks[0]
        cat2 = cat.substitute(first, first.replace(time=first.time + 0.05))
        ```
        """
        out = _substituted(self, old, freeze(new))
        if out is self:
            raise ValueError(f"{type(old).__name__} {old!r} is not in the catalog")
        return out

    def write(self, filename, format, **kwargs):
        """Write the catalog to a file with ObsPy's writers.

        The writer gets an ordinary ObsPy copy (`seis.core.to_obspy()`):
        some writers add to the objects they write. QuakeML without options
        is written by `seis.io.quakeml.write_quakeml()` instead: the bytes
        ObsPy's writer writes, without a copy.

        Parameters
        ----------
        filename : str or file
            As in `obspy.core.event.Catalog.write()`.
        format : str
            As in ObsPy (``"QUAKEML"``, ...).
        **kwargs
            As in ObsPy.
        """
        _write(self, filename, format, kwargs)


def _write(obj, filename, format, kwargs: dict) -> None:
    if not kwargs and str(format).upper() == "QUAKEML":
        from seis.io.quakeml import write_quakeml

        write_quakeml(obj, filename)
    else:
        thaw(obj).write(filename, format, **kwargs)


def _substituted(obj, old, new):
    """``obj`` with ``old`` (by identity, at any depth) replaced by
    ``new``, on copies of the objects holding it; ``obj`` itself if it
    does not hold it."""
    if obj is old:
        return new
    changes = {}
    for k, v in obj.__dict__.items():
        if k == "resource_id":
            continue
        if type(v) is FrozenList:
            items = [_substituted(x, old, new) if type(x) in _FROZEN else x for x in v]
            if any(a is not b for a, b in zip(items, v, strict=True)):
                changes[k] = items
        elif type(v) in _FROZEN:
            out = _substituted(v, old, new)
            if out is not v:
                changes[k] = out
    if not changes:
        return obj
    out = _objects.updated(obj, changes)
    return _relinked_event(out) if isinstance(out, _ev.Event) else out


def _relinked_event(event):
    """``event``, or a copy whose references (arrivals' picks, preferred
    ids, ...) are bound to the event's own objects where they resolve to
    others (the objects it replaced), on copies of the objects holding
    them."""
    from seis.core import _obspy, tables  # (which import this module)

    updates: dict = {}
    _obspy.relink(event, updates, force=True)
    lookup = {
        name: _obspy.first_by_id(
            o for o in updates.get(name, getattr(event, name)) if o.resource_id
        )
        for name in tables.PREFERRED
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (ObsPy's "object no longer exists")
        for name, column in tables.PREFERRED.items():
            rid = getattr(event, column)
            target = None if rid is None else lookup[name].get(rid.id)
            if target is not None and rid.get_referred_object() is not target:
                updates[column] = _obspy.rid_for(event, rid.id)
                _obspy.obspy_bind(updates[column], target)
    if not updates:
        return event
    return _objects.updated(event, updates)


class _Walk:
    """
    One copy of a tree of ObsPy event objects into frozen classes
    (``frozen``; frozen objects met on the way are shared) or into
    ordinary ones (every object copied). Each copy gets resource id
    objects of its own: its own id bound to it, its references bound to
    the copies of the objects they resolved to (`finish()`).
    """

    def __init__(self, frozen: bool, bind: bool = True, relink: bool = False):
        self.frozen = frozen
        self.bind = bind  # (else the copies' ids are bound to nothing)
        self.relink_all = relink  # (bind every event's references by id)
        self.classes = _FROZEN_OF if frozen else _PLAIN_OF
        self.memo: dict[int, object] = {}
        self.own: list = []  # (new resource id, new object)
        self.refs: list = []  # (new resource id, the source's)
        self.shared = False  # (a frozen object met in the event walked)
        self.relink: list = []  # (new events holding frozen objects met)
        from seis.core import _obspy  # (which imports this module)

        self.makers = _obspy

    def root(self, obj, into=None):
        out = self.value(obj, into)
        self.finish()
        return out

    def rid(self, rid: str):
        """A new resource id (frozen, for a frozen copy)."""
        out = self.makers.obspy_rid(rid)
        if self.frozen:
            out.__class__ = ResourceIdentifier
        return out

    def value(self, v, into=None):
        t = type(v)
        if t in _SCALARS:
            return v
        if t in _FROZEN and self.frozen:
            self.shared = True
            return v
        if t is UTCDateTime:
            return _copied_time(v)
        if t is list or t is FrozenList or t is tuple:
            if not v:
                return EMPTY if self.frozen else []
            items = [x if type(x) in _SCALARS else self.value(x) for x in v]
            return FrozenList(items) if self.frozen else items
        if isinstance(v, _RID):
            new = self.rid(v.id)
            self.refs.append((new, v))
            return new
        cls = self.classes.get(t) or self._class(t)
        if cls is None:  # (another object: held as it is)
            return v
        done = self.memo.get(id(v))
        if done is not None:
            return done
        new = object.__new__(cls) if into is None else into
        if self.frozen or "resource_id" in getattr(v, "__dict__", ()):
            # (Objects without an id that frozen objects share, such as
            # their empty lists' errors, get copies of their own.)
            self.memo[id(v)] = new
        event = cls is Event
        if event:
            shared, self.shared = self.shared, False
        d = new.__dict__
        src = v.__dict__ if _held_in_dict(t) else v
        d.update(src)  # (then the values that are objects, copied)
        value = self.value
        for k, x in src.items():
            if type(x) in _SCALARS:
                continue
            if k == "resource_id" and isinstance(x, _RID):
                rid = d[k] = self.rid(x.id)
                self.own.append((rid, new))
            else:
                d[k] = value(x)
        if event:
            if self.shared or self.relink_all:
                self.relink.append(new)
            self.shared = shared
        return new

    def _class(self, t: type):
        """The class of the copy of an object of a class derived from an
        ObsPy event class (else a mapping's, e.g. an OrderedDict in
        ``extra``; else None)."""
        for b in t.__mro__:
            if b in self.classes:
                return self.classes[b]
        return self.classes[_AttribDict] if issubclass(t, Mapping) else None

    def finish(self) -> None:
        """Bind the resource ids of the copies: the sources' references
        resolve first (before any copy has an id), then the copies' own ids
        are bound, then their references, to the copies of their targets
        (or, frozen, to a frozen target that was shared)."""
        if not self.bind:
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # (ObsPy's "object no longer exists")
            targets = [old.get_referred_object() for _, old in self.refs]
        for rid, obj in self.own:
            self.makers.obspy_bind(rid, obj)
        for (rid, _), target in zip(self.refs, targets, strict=True):
            if target is None:
                continue
            new = self.memo.get(id(target))
            if new is None and self.frozen and type(target) in _FROZEN:
                new = target
            if new is not None:
                self.makers.obspy_bind(rid, new)
        for event in self.relink:
            # A new event holding frozen objects of another event: their
            # references are bound to its own objects (on copies of the
            # objects holding them), before anything else sees it.
            out = _relinked_event(event)
            if out is not event:
                d = event.__dict__
                d.update(out.__dict__)
                if d["resource_id"] is not None:
                    self.makers.obspy_bind(d["resource_id"], event)


_IN_DICT: dict[type, bool] = {}


def _held_in_dict(t: type) -> bool:
    """Whether an object of class ``t`` holds its values in its
    ``__dict__`` (ObsPy's classes, AttribDicts), not as a mapping's items
    (a dict, an OrderedDict)."""
    out = _IN_DICT.get(t)
    if out is None:
        out = _IN_DICT[t] = issubclass(t, _AttribDict | _ev.Catalog) or not issubclass(
            t, Mapping
        )
    return out


def freeze(obj):
    """
    The frozen form of ``obj``: itself if it is frozen (or not an ObsPy
    event object: a number, text, time), else a frozen copy (of a list, a
    `FrozenList` of frozen objects). Frozen objects within it are shared.
    """
    t = type(obj)
    if t in _SCALARS or t in _FROZEN or t is UTCDateTime or obj is EMPTY:
        return obj  # (a time: as given; callers copy one they take in)
    return _Walk(frozen=True).root(obj)


def _unpickled(plain):
    """The frozen copy of an unpickled ordinary copy (`_Frozen.__reduce_ex__`)."""
    return _Walk(frozen=True, relink=True).root(plain)


def thaw(obj):
    """An ordinary, mutable ObsPy copy of ObsPy event objects (frozen or
    not), sharing no object with ``obj``."""
    return _Walk(frozen=False).root(obj)


def is_frozen(obj) -> bool:
    """Whether ``obj`` is a frozen event object."""
    return type(obj) in _FROZEN


class Amplitude(_Frozen, _ev.Amplitude):
    __doc__ = _doc(_ev.Amplitude)


class Arrival(_Frozen, _ev.Arrival):
    __doc__ = _doc(_ev.Arrival)


class Axis(_Frozen, _ev.Axis):
    __doc__ = _doc(_ev.Axis)


class Comment(_Frozen, _ev.Comment):
    __doc__ = _doc(_ev.Comment)


class CompositeTime(_Frozen, _ev.CompositeTime):
    __doc__ = _doc(_ev.CompositeTime)


class ConfidenceEllipsoid(_Frozen, _ev.ConfidenceEllipsoid):
    __doc__ = _doc(_ev.ConfidenceEllipsoid)


class CreationInfo(_Frozen, _ev.CreationInfo):
    __doc__ = _doc(_ev.CreationInfo)


class DataUsed(_Frozen, _ev.DataUsed):
    __doc__ = _doc(_ev.DataUsed)


class EventDescription(_Frozen, _ev.EventDescription):
    __doc__ = _doc(_ev.EventDescription)


class FocalMechanism(_Frozen, _ev.FocalMechanism):
    __doc__ = _doc(_ev.FocalMechanism)


class Magnitude(_Frozen, _ev.Magnitude):
    __doc__ = _doc(_ev.Magnitude)


class MomentTensor(_Frozen, _ev.MomentTensor):
    __doc__ = _doc(_ev.MomentTensor)


class NodalPlane(_Frozen, _ev.NodalPlane):
    __doc__ = _doc(_ev.NodalPlane)


class NodalPlanes(_Frozen, _ev.NodalPlanes):
    __doc__ = _doc(_ev.NodalPlanes)


class Origin(_Frozen, _ev.Origin):
    __doc__ = _doc(_ev.Origin)


class OriginQuality(_Frozen, _ev.OriginQuality):
    __doc__ = _doc(_ev.OriginQuality)


class OriginUncertainty(_Frozen, _ev.OriginUncertainty):
    __doc__ = _doc(_ev.OriginUncertainty)


class Pick(_Frozen, _ev.Pick):
    __doc__ = _doc(_ev.Pick)


class PrincipalAxes(_Frozen, _ev.PrincipalAxes):
    __doc__ = _doc(_ev.PrincipalAxes)


class SourceTimeFunction(_Frozen, _ev.SourceTimeFunction):
    __doc__ = _doc(_ev.SourceTimeFunction)


class StationMagnitude(_Frozen, _ev.StationMagnitude):
    __doc__ = _doc(_ev.StationMagnitude)


class StationMagnitudeContribution(_Frozen, _ev.StationMagnitudeContribution):
    __doc__ = _doc(_ev.StationMagnitudeContribution)


class Tensor(_Frozen, _ev.Tensor):
    __doc__ = _doc(_ev.Tensor)


class TimeWindow(_Frozen, _ev.TimeWindow):
    __doc__ = _doc(_ev.TimeWindow)


class WaveformStreamID(_Frozen, _ev.WaveformStreamID):
    __doc__ = _doc(_ev.WaveformStreamID)


class QuantityError(_Frozen, _QuantityError):
    __doc__ = _doc(_QuantityError)


class AttribDict(_Frozen, _AttribDict):
    __doc__ = (
        "An immutable `obspy.core.util.AttribDict` (an ``extra`` and its "
        "items): setting an attribute or an item raises. Use "
        "``replace(**changes)`` for a new one with some items changed."
    )


_FROZEN_OF = {base: cls for cls, base in _BASE.items()}  # ObsPy class -> frozen
_PLAIN_OF = {**_BASE, **{base: base for base in _BASE.values()}}  # -> ObsPy class
_FIELDS = {cls: _fields(cls) for cls in _BASE}

#: The frozen classes.
_FROZEN = frozenset(_BASE)

__all__ = ["EMPTY", "FrozenList", "ResourceIdentifier", "freeze", "is_frozen", "thaw"]
