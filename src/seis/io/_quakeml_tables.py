"""
Event tables straight from a QuakeML store (`seis._seis.quakeml`), without
ObsPy objects: the tables ``seis.core.to_tables(read_quakeml(...),
need_origin=False)`` gives, column by column from the store's arrays
(only the ``objects`` columns, which hold obsplus pydantic objects, are
built through ObsPy objects of those classes alone).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from seis.core import _objects as obj
from seis.core._schema import (
    _ELLIPSOID,
    _QUALITY_COUNTS,
    _QUALITY_OTHER,
    _UNCERTAINTY,
    AXIS_FIELDS,
    ORIGIN_SCHEMA,
    OWN_FIELDS,
)
from seis.core.times import _MAX_NS, _NAT

_NAT64 = np.datetime64("NaT", "ns")
_ERROR_PARTS = (
    "uncertainty",
    "lower_uncertainty",
    "upper_uncertainty",
    "confidence_level",
)


class _Store:
    """The tables of a store with ``schema`` (`seis._seis.quakeml.SCHEMA`)."""

    def __init__(self, store: dict, schema, builder):
        self.store = store
        self.builder = builder  # (builds nested ``extra``)
        self.tables = store["tables"]
        self.index = {key: i for i, (key, *_) in enumerate(schema)}
        self.children = {
            i: {a: ch for a, _, ch, _ in cols if ch is not None}
            for i, (_, _, _, cols) in enumerate(schema)
        }
        e = store["extras"]
        self.extras = (
            e["name"],
            e["namespace"],
            e["attribute"],
            e["text"],
            e["nested"],
        )


class _View:
    """Objects of one class of a store: rows of its table (-1: none)."""

    def __init__(self, s: _Store, cls: int, rows: np.ndarray):
        self.s = s
        self.cls = cls
        self.rows = rows
        self.t = s.tables[cls]
        self.none = rows < 0
        self.any_none = bool(self.none.any())
        self.at = np.where(self.none, 0, rows) if self.any_none else rows

    def __len__(self) -> int:
        return len(self.rows)

    def child(self, attr: str) -> _View:
        """The objects of a child attribute (none where an object is none)."""
        col = self.t[attr]
        rows = col[self.at] if len(col) else np.full(len(self), -1, np.int64)
        if self.any_none:
            rows = np.where(self.none, -1, rows)
        return _View(self.s, self.s.children[self.cls][attr], rows)

    def lists(self, attr: str) -> tuple[np.ndarray, np.ndarray]:
        """The first rows and counts of a list attribute (of objects that
        all exist: lists are read from the event's lists down)."""
        assert not self.any_none
        starts, counts = self.t[attr]
        if not len(starts):
            zero = np.zeros(len(self), np.int64)
            return zero, zero
        return starts[self.rows], counts[self.rows]

    def items(self, attr: str) -> tuple[_View, np.ndarray]:
        """The objects of a list attribute, in order, and the position of
        each one's holder in this view."""
        s, n = self.lists(attr)
        total = int(n.sum())
        owner = np.repeat(np.arange(len(self)), n)
        first = np.repeat(s - np.cumsum(n) + n, n)  # (start minus offset)
        rows = first + np.arange(total)
        return _View(self.s, self.s.children[self.cls][attr], rows), owner

    def _deferred(self, deferred: dict):
        """(position, value) of the resolved deferred values in this view."""
        for p, r in enumerate(self.rows.tolist()):
            if r in deferred:
                yield p, deferred[r]

    def texts(self, attr: str) -> list[str]:
        """Text (and resource ids) of each object: "" for none."""
        n = len(self)
        col = self.t[attr]
        if not n or not len(col):
            return [""] * n
        rows = self.rows.tolist()
        return ["" if r < 0 or col[r] is None else col[r] for r in rows]

    def raw(self, attr: str) -> list:
        """The values of a text or boolean attribute (None for none)."""
        col = self.t[attr]
        if not len(col):
            return [None] * len(self)
        return [None if r < 0 else col[r] for r in self.rows.tolist()]

    def floats(self, attr: str) -> np.ndarray:
        n = len(self)
        values, missing, deferred = self.t[attr]
        if not len(values):
            return np.full(n, np.nan)
        out = values[self.at].astype(np.float64)
        gone = missing[self.at]
        if self.any_none:
            gone = gone | self.none
        out[gone] = np.nan
        if deferred:
            for p, v in self._deferred(deferred):
                out[p] = np.nan if v is None else float(v)
        return out

    def times(self, attr: str, out: dict, name: str) -> None:
        """As ``_objects._times``: a time column, with the rows out of the
        ``datetime64[ns]`` range noted."""
        n = len(self)
        values, missing, deferred = self.t[attr]
        if not len(values):
            out[name] = np.full(n, _NAT64)
            return
        ns = values[self.at].copy()
        gone = missing[self.at]
        if self.any_none:
            gone = gone | self.none
        bad = ~gone & (ns == _NAT)
        ns[gone] = _NAT
        if deferred:
            for p, v in self._deferred(deferred):
                if v is None:
                    ns[p] = _NAT
                elif _NAT < v.ns <= _MAX_NS:
                    ns[p] = v.ns
                else:
                    ns[p], bad[p] = _NAT, True
        out[name] = ns.view("datetime64[ns]")
        if bad.any():
            out.setdefault(obj.OUT_OF_RANGE, {})[name] = bad

    def errors(self, attr: str, prefix: str = "") -> dict:
        err = self.child(attr)
        return {f"{prefix}{p}": err.floats(p) for p in _ERROR_PARTS}

    def comments(self) -> np.ndarray:
        """The comment texts of each object (a tuple; "" for none)."""
        s, n = self.lists("comments")
        out = np.fromiter(((),) * len(self), dtype=object, count=len(self))
        if n.any():
            text = self.s.tables[self.s.index["Comment"]]["text"]
            for i in np.flatnonzero(n).tolist():
                a = int(s[i])
                out[i] = tuple("" if t is None else t for t in text[a : a + int(n[i])])
        return out

    def creation(self, out: dict) -> None:
        """As ``_objects._creation``."""
        info = self.child("creation_info")
        info.times("creation_time", out, "creation_time")
        for name in ("author", "agency_id", "version", "author_uri", "agency_uri"):
            out[name] = info.texts(name)
        out["comments"] = self.comments()

    def nslc(self, out: dict, attr: str = "waveform_id") -> None:
        w = self.child(attr)
        for name in ("network", "station", "location", "channel"):
            out[name] = w.texts(f"{name}_code")
        out["waveform_resource_uri"] = w.texts("resource_uri")

    def own(self, comments, table: str) -> dict:
        """As ``_objects._own_fields``, from the items of ``extra``."""
        names, namespaces, _attribute, text, nested = self.s.extras
        wanted = OWN_FIELDS[table]
        col = self.t["__extra__"]
        extras = []
        for r in self.rows.tolist():
            x = None if r < 0 else col[r]
            if x is None:
                extras.append(None)
                continue
            start, count = x
            found = {}
            for i in range(start, start + count):
                if names[i] in wanted:
                    sub = nested[i]
                    value = text[i] if sub is None else self.s.builder.extra(*sub)
                    found[names[i]] = {"namespace": namespaces[i], "value": value}
            extras.append(found or None)
        return obj.own_fields(extras, comments, table)


def _ids(view: _View, owner: np.ndarray, parents: list[str], kind: str) -> list[str]:
    """The resource ids of objects (their own, else generated from their
    holder's id, as ``_objects.child_ids`` makes them)."""
    ids = view.texts("resource_id")
    if all(ids):
        return ids
    out = list(ids)
    bounds = np.flatnonzero(np.diff(owner)) + 1
    for lo, hi in zip(
        [0, *bounds.tolist()], [*bounds.tolist(), len(owner)], strict=True
    ):
        if lo < hi and not all(out[lo:hi]):
            out[lo:hi] = obj.sibling_ids(out[lo:hi], parents[int(owner[lo])], kind)
    return out


def _preferred(rids: list, owner: np.ndarray, preferred) -> np.ndarray:
    return np.array(
        [
            preferred[o] != "" and r == preferred[o]
            for r, o in zip(rids, owner.tolist(), strict=True)
        ],
        dtype=bool,
    )


class _Objects:
    """ObsPy objects of the store's rows that the ``objects`` columns need,
    built (with their children) by a `seis.io.quakeml._Builder`."""

    def __init__(self, s: _Store, builder):
        self.s = s
        self.b = builder
        self.wanted: dict[int, set] = {}

    def want(self, view: _View) -> None:
        rows = view.rows[view.rows >= 0].tolist()
        if rows:
            self.wanted.setdefault(view.cls, set()).update(rows)

    def build(self) -> None:
        # Children of the wanted rows, top-down (a class's children follow
        # it in reverse build order).
        for cls in reversed(range(len(self.s.tables))):
            rows = self.wanted.get(cls)
            if not rows:
                continue
            rows = np.array(sorted(rows), dtype=np.int64)
            view = _View(self.s, cls, rows)
            for attr in self.s.children[cls]:
                col = view.t[attr]
                if isinstance(col, tuple):  # a list
                    self.want(view.items(attr)[0])
                else:
                    self.want(view.child(attr))
        for cls in range(len(self.s.tables)):
            rows = self.wanted.get(cls)
            if rows:
                self.b.build(cls, sorted(rows))

    def lists(self, view: _View, attr: str) -> list[list]:
        """The objects of a list attribute of each object."""
        s, n = view.lists(attr)
        objs = self.b.objects[self.s.children[view.cls][attr]]
        return [
            objs[a : a + c] if c else []
            for a, c in zip(s.tolist(), n.tolist(), strict=True)
        ]

    def child(self, view: _View, attr: str) -> list:
        rows = view.child(attr).rows.tolist()
        objs = self.b.objects[self.s.children[view.cls][attr]]
        return [None if r < 0 else objs[r] for r in rows]


def tables_columns(store: dict, schema, builder) -> dict[str, dict] | None:
    """
    The columns ``seis.core._objects.read_events`` reads from the catalog
    of ``store`` (``builder`` builds the ObsPy objects of ``objects``
    columns), or None if an event has no resource id (its id in the tables
    is a digest of its objects: read through the catalog instead).
    """
    s = _Store(store, schema, builder)
    cat = s.index["Catalog"]
    events, _ = _View(s, cat, np.zeros(1, np.int64)).items("events")
    source = events.texts("resource_id")
    if not all(source):
        return None
    keys = obj.unique_keys(list(source))
    objects = _Objects(s, builder)
    out: dict[str, dict] = {}

    # The children of the events (and their objects columns).
    kids = {
        attr: events.items(attr)
        for attr in (
            "origins",
            "picks",
            "amplitudes",
            "focal_mechanisms",
            "magnitudes",
            "station_magnitudes",
            "event_descriptions",
        )
    }
    rids = {
        attr: _ids(view, owner, keys, obj.KINDS[attr])
        for attr, (view, owner) in kids.items()
        if attr in obj.KINDS
    }
    origins, origin_owner = kids["origins"]
    fms, fm_owner = kids["focal_mechanisms"]
    mags, mag_owner = kids["magnitudes"]
    descriptions, desc_owner = kids["event_descriptions"]
    s_desc, n_desc = events.lists("event_descriptions")
    later = (
        np.arange(len(desc_owner)) - np.repeat(np.cumsum(n_desc) - n_desc, n_desc) > 0
    )
    other = _View(s, descriptions.cls, descriptions.rows[later])
    other_owner = desc_owner[later]
    objects.want(other)
    objects.want(kids["station_magnitudes"][0])
    composite, _ = origins.items("composite_times")
    objects.want(composite)
    objects.want(fms.child("moment_tensor"))
    objects.want(fms.items("waveform_id")[0])
    objects.want(mags.items("station_magnitude_contributions")[0])
    objects.build()

    # Events.
    first = _View(s, descriptions.cls, np.where(n_desc > 0, s_desc, -1))
    o: dict[str, Any] = {
        "event_id": keys,
        "source_id": source,
        "event_type": events.texts("event_type"),
        "event_type_certainty": events.texts("event_type_certainty"),
        "event_description": first.texts("text"),
        "event_description_type": first.texts("type"),
    }
    by_event = [[] for _ in keys]
    built = builder.objects[other.cls]
    for r, e in zip(other.rows.tolist(), other_owner.tolist(), strict=True):
        by_event[e].append(built[r])
    o["other_event_descriptions"] = obj._models(
        by_event, "other_event_descriptions", keys
    )
    o["station_magnitudes"] = obj._models(
        objects.lists(events, "station_magnitudes"), "station_magnitudes", keys
    )
    for name in (
        "preferred_origin_id",
        "preferred_magnitude_id",
        "preferred_focal_mechanism_id",
    ):
        o[name] = events.texts(name)
    events.creation(o)
    out["events"] = o

    # Origins.
    ids = [keys[i] for i in origin_owner.tolist()]
    orids = rids["origins"]
    o: dict[str, Any] = {
        "event_id": ids,
        "resource_id": orids,
        "preferred": _preferred(
            orids, origin_owner, out["events"]["preferred_origin_id"]
        ),
        "latitude": origins.floats("latitude"),
        "longitude": origins.floats("longitude"),
        "depth": origins.floats("depth"),
    }
    origins.times("time", o, "time")
    for name in ("time", "latitude", "longitude", "depth"):
        o.update(origins.errors(f"{name}_errors", f"{name}_"))
    o["depth_type"] = origins.texts("depth_type")
    o["time_fixed"] = origins.raw("time_fixed")
    o["epicenter_fixed"] = origins.raw("epicenter_fixed")
    for name in ("reference_system_id", "method_id", "earth_model_id"):
        o[name] = origins.texts(name)
    for name in ("origin_type", "region", "evaluation_mode", "evaluation_status"):
        o[name] = origins.texts(name)
    unc = origins.child("origin_uncertainty")
    for parent, names in (
        (origins.child("quality"), _QUALITY_COUNTS + _QUALITY_OTHER),
        (unc, _UNCERTAINTY),
        (unc.child("confidence_ellipsoid"), _ELLIPSOID),
    ):
        for name in names:
            text = ORIGIN_SCHEMA[name] == "str"
            o[name] = parent.texts(name) if text else parent.floats(name)
    o["composite_times"] = obj._models(
        objects.lists(origins, "composite_times"), "composite_times", orids
    )
    origins.creation(o)
    o.update(origins.own(o["comments"], "origins"))
    out["origins"] = o

    # Picks.
    picks, owner = kids["picks"]
    o = {"event_id": [keys[i] for i in owner.tolist()], "resource_id": rids["picks"]}
    picks.times("time", o, "time")
    picks.nslc(o)
    o.update(picks.errors("time_errors"))
    for name in (
        "phase_hint",
        "polarity",
        "onset",
        "evaluation_mode",
        "evaluation_status",
    ):
        o[name] = picks.texts(name)
    for name in ("backazimuth", "horizontal_slowness"):
        o[name] = picks.floats(name)
        o.update(picks.errors(f"{name}_errors", f"{name}_"))
    for name in ("slowness_method_id", "method_id", "filter_id"):
        o[name] = picks.texts(name)
    picks.creation(o)
    out["picks"] = o

    # Arrivals, by origin.
    arrivals, a_owner = origins.items("arrivals")
    origin_ids = [orids[i] for i in a_owner.tolist()]
    o: dict[str, Any] = {
        obj.ORIGIN_ROW: a_owner.astype(np.int64),
        "event_id": [ids[i] for i in a_owner.tolist()],
        "origin_id": origin_ids,
        "resource_id": _ids(arrivals, a_owner, orids, "arrival"),
        "pick_id": arrivals.texts("pick_id"),
        "phase": arrivals.texts("phase"),
    }
    for name in ("time_correction", "azimuth", "distance", "takeoff_angle"):
        o[name] = arrivals.floats(name)
    o.update(arrivals.errors("takeoff_angle_errors", "takeoff_angle_"))
    for name in obj._ARRIVAL_FLOATS:
        o[name] = arrivals.floats(name)
    o["earth_model_id"] = arrivals.texts("earth_model_id")
    arrivals.creation(o)
    o.update(arrivals.own(o["comments"], "arrivals"))
    out["arrivals"] = o

    # Amplitudes.
    amps, owner = kids["amplitudes"]
    o: dict[str, Any] = {
        "event_id": [keys[i] for i in owner.tolist()],
        "resource_id": rids["amplitudes"],
        "generic_amplitude": amps.floats("generic_amplitude"),
    }
    o.update(amps.errors("generic_amplitude_errors"))
    for name in ("type", "category", "unit"):
        o[name] = amps.texts(name)
    o["period"] = amps.floats("period")
    o.update(amps.errors("period_errors", "period_"))
    o["snr"] = amps.floats("snr")
    window = amps.child("time_window")
    window.times("reference", o, "reference")
    o["time_begin"] = window.floats("begin")
    o["time_end"] = window.floats("end")
    amps.times("scaling_time", o, "scaling_time")
    o.update(amps.errors("scaling_time_errors", "scaling_time_"))
    o["pick_id"] = amps.texts("pick_id")
    amps.nslc(o)
    o["magnitude_hint"] = amps.texts("magnitude_hint")
    o["method_id"] = amps.texts("method_id")
    o["filter_id"] = amps.texts("filter_id")
    for name in ("evaluation_mode", "evaluation_status"):
        o[name] = amps.texts(name)
    amps.creation(o)
    out["amplitudes"] = o

    # Focal mechanisms.
    fids = rids["focal_mechanisms"]
    o: dict[str, Any] = {
        "event_id": [keys[i] for i in fm_owner.tolist()],
        "resource_id": fids,
        "preferred": _preferred(
            fids, fm_owner, out["events"]["preferred_focal_mechanism_id"]
        ),
        "triggering_origin_id": fms.texts("triggering_origin_id"),
    }
    planes = fms.child("nodal_planes")
    for k in (1, 2):
        plane = planes.child(f"nodal_plane_{k}")
        for name in ("strike", "dip", "rake"):
            o[f"{name}_{k}"] = plane.floats(name)
    o["preferred_plane"] = planes.floats("preferred_plane")
    axes = fms.child("principal_axes")
    for k in ("t", "p", "n"):
        axis = axes.child(f"{k}_axis")
        for name in ("azimuth", "plunge", "length"):
            o[f"{k}_{name}"] = axis.floats(name)
    for name in (
        "azimuthal_gap",
        "station_polarity_count",
        "misfit",
        "station_distribution_ratio",
    ):
        o[name] = fms.floats(name)
    o["method_id"] = fms.texts("method_id")
    for name in ("evaluation_mode", "evaluation_status"):
        o[name] = fms.texts(name)
    o["moment_tensor"] = obj._models(
        objects.child(fms, "moment_tensor"), "moment_tensor", fids
    )
    o["waveform_ids"] = obj._models(
        objects.lists(fms, "waveform_id"), "waveform_ids", fids
    )
    fms.creation(o)
    own = fms.own(o["comments"], "focal_mechanisms")
    for name in AXIS_FIELDS:
        value = own.pop(name)
        o[name] = np.where(np.isnan(o[name]), value, o[name])
    o.update(own)
    out["focal_mechanisms"] = o

    # Magnitudes.
    mids = rids["magnitudes"]
    o: dict[str, Any] = {
        "event_id": [keys[i] for i in mag_owner.tolist()],
        "resource_id": mids,
        "preferred": _preferred(
            mids, mag_owner, out["events"]["preferred_magnitude_id"]
        ),
        "mag": mags.floats("mag"),
        **mags.errors("mag_errors", "mag_"),
        "magnitude_type": mags.texts("magnitude_type"),
        "origin_id": mags.texts("origin_id"),
        "method_id": mags.texts("method_id"),
        "station_count": mags.floats("station_count"),
        "azimuthal_gap": mags.floats("azimuthal_gap"),
        "station_magnitude_contributions": obj._models(
            objects.lists(mags, "station_magnitude_contributions"),
            "station_magnitude_contributions",
            mids,
        ),
    }
    for name in ("evaluation_mode", "evaluation_status"):
        o[name] = mags.texts(name)
    mags.creation(o)
    out["magnitudes"] = o
    return out
