"""
ObsPy catalogs with every field set (each to a value of its own), and a
field-by-field comparison of two objects, for the fidelity tests.
"""

import itertools
import re

from obspy import UTCDateTime
from obspy.core import event as ev
from obspy.core.util import Enum
from seis._seis.quakeml import SCHEMA

#: The fields of each class, as the QuakeML reader and writer have them: the
#: kind of a field, and the class of a child or of a list's objects.
FIELDS = {
    name: {
        field: (kind, None if child is None else SCHEMA[child][1])
        for field, kind, child, _ in columns
    }
    for _, name, _, columns in reversed(SCHEMA)  # (Error after IntError)
}


def populate(name: str, counter):
    """An ObsPy object of the class ``name`` with every field set, recursively."""
    cls = getattr(ev, name)
    types = dict(getattr(cls, "_properties", ()))
    assert not types or {*types, *cls._containers} == set(FIELDS[name])
    values = {}
    for field, (kind, child) in FIELDS[name].items():
        n = next(counter)
        if kind == "list":  # three items: a list cut short fails
            values[field] = [populate(child, counter) for _ in range(3)]
        elif kind == "child":
            values[field] = populate(child, counter)
        elif isinstance(types.get(field), Enum):
            choices = list(types[field])
            values[field] = choices[n % len(choices)]
        else:
            values[field] = {
                "rid": f"smi:x/{name}.{field}/{n}",
                "text": f"s{n}",
                "float": n + 0.25,
                "int": n,
                "bool": bool(n % 2),
                "time": UTCDateTime(2020, 1, 1) + n * 1.000001,
            }[kind]
    return cls(**values)


def rich_catalog(n_events: int = 2) -> ev.Catalog:
    """A populated catalog of up to three events, whose references name its own
    objects."""
    cat = populate("Catalog", itertools.count(1))
    cat.events = cat.events[:n_events]
    for event in cat:
        origin, pick = event.origins[0], event.picks[0]
        event.preferred_origin_id = origin.resource_id.id
        event.preferred_magnitude_id = event.magnitudes[0].resource_id.id
        event.preferred_focal_mechanism_id = event.focal_mechanisms[0].resource_id.id
        for arrival in origin.arrivals:
            arrival.pick_id = pick.resource_id.id
        for mag in event.magnitudes:
            mag.origin_id = origin.resource_id.id
        for fm in event.focal_mechanisms:
            fm.triggering_origin_id = origin.resource_id.id
        for amp in event.amplitudes:
            amp.pick_id = pick.resource_id.id
    return cat


def without_catalog_id(data: bytes) -> bytes:
    """A QuakeML file without its catalog's id (random where the catalog has
    none, as event tables)."""
    return re.sub(rb'<eventParameters publicID="[^"]*"', b"<eventParameters", data)


def lost_fields(a, b) -> set[str]:
    """The ``Class.field`` whose values differ between two ObsPy objects."""
    lost, name = set(), type(a).__name__
    for field, (kind, _) in FIELDS[name].items():
        x, y = getattr(a, field), getattr(b, field)
        if kind == "time":  # (to the nanosecond)
            x, y = x and x.ns, y and y.ns
        elif kind == "child":  # (a missing error is an empty one)
            x, y = [x] if x else [], [y] if y else []
        if kind in ("child", "list") and len(x) == len(y):
            lost = lost.union(*map(lost_fields, x, y))
        elif x != y:
            lost.add(f"{name}.{field}")
    return lost
