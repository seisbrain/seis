"""
Fully populated pydantic catalogs (every field a distinct value) and
a field-by-field comparison of two models, for the fidelity tests.
"""

import datetime as dt
import itertools
import re
import types
import typing

import pydantic

from seis.core import _pydantic as sc


def populate(cls, counter=None, path=""):
    """An instance of ``cls`` with every field set, recursively."""
    counter = counter or itertools.count(1)
    values = {}
    for name, info in cls.model_fields.items():
        values[name] = _value(info.annotation, counter, f"{path}{cls.__name__}.{name}")
    return cls(**values)


def _value(ann, counter, path):
    origin = typing.get_origin(ann)
    args = typing.get_args(ann)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in args if a is not type(None)]
        return _value(args[0], counter, path)
    if origin is typing.Annotated:
        return _value(args[0], counter, path)
    if origin is typing.Literal:
        return args[next(counter) % len(args)]
    if origin is list:  # three items: a list cut short fails
        return [_value(args[0], counter, path) for _ in range(3)]
    n = next(counter)
    if isinstance(ann, type) and issubclass(ann, pydantic.BaseModel):
        if ann is sc.ResourceIdentifier:
            return sc.ResourceIdentifier(id=f"smi:x/{path}/{n}")
        return populate(ann, counter)
    if ann is str:
        return f"s{n}"
    if ann is float:
        return n + 0.25
    if ann is int:
        return n
    if ann is bool:
        return bool(n % 2)
    name = getattr(ann, "__name__", str(ann))
    if "UTCDateTime" in name or ann is dt.datetime:
        return dt.datetime(2020, 1, 1) + dt.timedelta(seconds=n, microseconds=n)
    raise TypeError(f"{path}: {ann}")


def rich_catalog(n_events: int = 2):
    """A populated catalog whose references name its own objects."""
    counter = itertools.count(1)
    cat = populate(sc.Catalog, counter)
    cat.events = [populate(sc.Event, counter) for _ in range(n_events)]
    for ev in cat.events:
        origin, pick = ev.origins[0], ev.picks[0]
        ev.preferred_origin_id = origin.resource_id
        ev.preferred_magnitude_id = ev.magnitudes[0].resource_id
        ev.preferred_focal_mechanism_id = ev.focal_mechanisms[0].resource_id
        for arrival in origin.arrivals:
            arrival.pick_id = pick.resource_id
        for mag in ev.magnitudes:
            mag.origin_id = origin.resource_id
        for fm in ev.focal_mechanisms:
            fm.triggering_origin_id = origin.resource_id
            # The model, as obsplus, types this as float (QuakeML: a resource
            # id), so its own to_obspy fails on any value.
            fm.moment_tensor.greens_function_id = None
        for amp in ev.amplitudes:
            amp.pick_id = pick.resource_id
    return cat


def without_catalog_id(data: bytes) -> bytes:
    """A QuakeML file without its catalog's id (random where the catalog has
    none, as event tables)."""
    return re.sub(rb'<eventParameters publicID="[^"]*"', b"<eventParameters", data)


def lost_fields(a, b, out=None):
    """
    ``Class.field`` names whose values differ between two models (resource
    ids compared by their id string).
    """
    out = set() if out is None else out
    for name in type(a).model_fields:
        x, y = getattr(a, name), getattr(b, name)
        key = f"{type(a).__name__}.{name}"
        if isinstance(x, sc.ResourceIdentifier) or isinstance(y, sc.ResourceIdentifier):
            if getattr(x, "id", None) != getattr(y, "id", None):
                out.add(key)
        elif isinstance(x, pydantic.BaseModel) and isinstance(y, pydantic.BaseModel):
            lost_fields(x, y, out)
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for u, v in zip(x, y, strict=True):
                if isinstance(u, pydantic.BaseModel):
                    lost_fields(u, v, out)
                elif u != v:
                    out.add(key)
        elif x != y:
            out.add(key)
    return out
