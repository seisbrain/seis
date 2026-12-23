"""Tests of the event tables and their conversions."""

from __future__ import annotations

import copy
import hashlib
import inspect
import itertools
import pickle
import re
import typing
import warnings

import numpy as np
import obspy
import pandas as pd
import pyarrow as pa
import pytest
from _rich import lost_fields, rich_catalog
from hypothesis import given, settings
from hypothesis import strategies as st
from obspy import UTCDateTime
from obspy.core import event as ev
from obspy.core.util import AttribDict
from shared import as_kind, assert_frozen

import seis
from seis.core import _objects, _obspy, select
from seis.core import _pydantic as sc
from seis.core import _schema as schema
from seis.core import tables as T
from seis.core._keys import PYDANTIC_SCHEMAS
from seis.warnings import DuplicateWarning, EventSkippedWarning, TimeOutOfRangeWarning

T0 = UTCDateTime("2024-05-01T12:00:00.123456789")


class _Distinct:
    """Distinct floats and ids, so that no two columns share a value."""

    def __init__(self, k):
        self.n = itertools.count(1000 * k + 3)

    def f(self) -> float:
        return next(self.n) + 0.125

    def i(self) -> int:
        return next(self.n)

    def rid(self, kind) -> ev.ResourceIdentifier:
        return ev.ResourceIdentifier(f"smi:local/{kind}/{next(self.n)}")

    def err(self) -> ev.QuantityError:
        return ev.QuantityError(
            uncertainty=self.f(),
            lower_uncertainty=self.f(),
            upper_uncertainty=self.f(),
            confidence_level=self.f(),
        )


def _ci(d, k):
    return ev.CreationInfo(
        author=f"author{k}",
        author_uri=d.rid("author"),
        agency_id=f"XX{k}",
        agency_uri=d.rid("agency"),
        creation_time=T0 + k,
        version=f"v{k}",
    )


def _comments(k):
    return [
        ev.Comment(text=f"note {k}"),
        ev.Comment(text="second"),
        ev.Comment(text="3"),
    ]


def full_event(k: int) -> ev.Event:
    """
    An ObsPy event with a value in every column of every table, the values
    of a row all distinct, so that a swapped or misread column fails, and
    three items in every list, so that a list cut short fails.
    """
    d = _Distinct(k)
    rid = f"smi:local/test/event/{k}"
    picks, arrivals, amplitudes = [], [], []
    phases = (("P", "positive"), ("S", "negative"), ("P", "undecidable"))
    for j, (phase, pol) in enumerate(phases):
        pick = ev.Pick(
            resource_id=ev.ResourceIdentifier(f"{rid}/pick/{j}"),
            time=T0 + 10 * k + j + 0.5,
            time_errors=d.err(),
            waveform_id=ev.WaveformStreamID(
                "XX", f"S{j}", "00", "HHZ", resource_uri=d.rid("waveform")
            ),
            filter_id=d.rid("filter"),
            method_id=d.rid("picker"),
            horizontal_slowness=d.f(),
            horizontal_slowness_errors=d.err(),
            backazimuth=d.f(),
            backazimuth_errors=d.err(),
            slowness_method_id=d.rid("slowness"),
            onset="impulsive",
            phase_hint=phase,
            polarity=pol,
            evaluation_mode="manual",
            evaluation_status="confirmed",
            creation_info=_ci(d, j),
            comments=_comments(j),
        )
        picks.append(pick)
        arrivals.append(
            ev.Arrival(
                resource_id=ev.ResourceIdentifier(f"{rid}/arrival/{j}"),
                pick_id=pick.resource_id,
                phase=phase,
                time_correction=d.f(),
                azimuth=d.f(),
                distance=d.f(),
                takeoff_angle=d.f(),
                takeoff_angle_errors=d.err(),
                time_residual=d.f(),
                horizontal_slowness_residual=d.f(),
                backazimuth_residual=d.f(),
                time_weight=(1.0, 0.0, 0.5)[j],
                horizontal_slowness_weight=d.f(),
                backazimuth_weight=d.f(),
                earth_model_id=d.rid("model"),
                creation_info=_ci(d, j),
                comments=_comments(j),
            )
        )
        # seis's own field (the ray's takeoff azimuth), in ObsPy's extra.
        arrivals[-1].extra = AttribDict(
            takeoff_azimuth={"value": d.f(), "namespace": schema.NAMESPACE}
        )
        amplitudes.append(
            ev.Amplitude(
                resource_id=ev.ResourceIdentifier(f"{rid}/amplitude/{j}"),
                generic_amplitude=d.f(),
                generic_amplitude_errors=d.err(),
                type="A",
                category="point",
                unit="m",
                method_id=d.rid("amp"),
                period=d.f(),
                period_errors=d.err(),
                snr=d.f(),
                time_window=ev.TimeWindow(begin=d.f(), end=d.f(), reference=T0 + j),
                pick_id=pick.resource_id,
                waveform_id=ev.WaveformStreamID(
                    "XX", f"S{j}", "10", "HHE", resource_uri=d.rid("waveform")
                ),
                filter_id=d.rid("wa"),
                scaling_time=T0 + 2,
                scaling_time_errors=d.err(),
                magnitude_hint="ML",
                evaluation_mode="automatic",
                evaluation_status="preliminary",
                creation_info=_ci(d, j),
                comments=_comments(j),
            )
        )
    origins = [
        ev.Origin(
            resource_id=ev.ResourceIdentifier(f"{rid}/origin/{j}"),
            time=T0 + 10 * k,
            time_errors=d.err(),
            latitude=40.0 + k + 0.01 * j,
            latitude_errors=d.err(),
            longitude=-120.0 - j,
            longitude_errors=d.err(),
            depth=d.f(),
            depth_errors=d.err(),
            depth_type="from location",
            time_fixed=bool(j),
            epicenter_fixed=False,
            reference_system_id=d.rid("reference"),
            method_id=d.rid("locator"),
            earth_model_id=d.rid("model"),
            quality=ev.OriginQuality(
                associated_phase_count=d.i(),
                used_phase_count=d.i(),
                associated_station_count=d.i(),
                used_station_count=d.i(),
                depth_phase_count=d.i(),
                standard_error=d.f(),
                azimuthal_gap=d.f(),
                secondary_azimuthal_gap=d.f(),
                ground_truth_level="GT5",
                minimum_distance=d.f(),
                maximum_distance=d.f(),
                median_distance=d.f(),
            ),
            origin_type="hypocenter",
            origin_uncertainty=ev.OriginUncertainty(
                horizontal_uncertainty=d.f(),
                min_horizontal_uncertainty=d.f(),
                max_horizontal_uncertainty=d.f(),
                azimuth_max_horizontal_uncertainty=d.f(),
                preferred_description="uncertainty ellipse",
                confidence_level=d.f(),
                confidence_ellipsoid=ev.ConfidenceEllipsoid(
                    semi_major_axis_length=d.f(),
                    semi_minor_axis_length=d.f(),
                    semi_intermediate_axis_length=d.f(),
                    major_axis_plunge=d.f(),
                    major_axis_azimuth=d.f(),
                    major_axis_rotation=d.f(),
                ),
            ),
            region="Somewhere",
            evaluation_mode="manual",
            evaluation_status="reviewed",
            creation_info=_ci(d, j),
            comments=_comments(j),
            composite_times=[
                ev.CompositeTime(year=2000 + j, second=d.f()) for _ in range(3)
            ],
            arrivals=arrivals if j == 0 else [],
        )
        for j in range(3)
    ]
    # seis's own fields (a relocation's cluster and counts), in ObsPy's extra.
    for o in origins:
        o.extra = AttribDict(
            {
                name: {"value": d.f(), "namespace": schema.NAMESPACE}
                for name in schema.OWN_FIELDS["origins"]
            }
        )
    station_magnitudes = [
        ev.StationMagnitude(
            resource_id=d.rid("sm"), mag=d.f(), station_magnitude_type="ML"
        )
        for _ in range(3)
    ]
    mechanisms = [
        ev.FocalMechanism(
            resource_id=ev.ResourceIdentifier(f"{rid}/fm/{m}"),
            triggering_origin_id=origins[0].resource_id,
            nodal_planes=ev.NodalPlanes(
                nodal_plane_1=ev.NodalPlane(strike=d.f(), dip=d.f(), rake=d.f()),
                nodal_plane_2=ev.NodalPlane(strike=d.f(), dip=d.f(), rake=d.f()),
                preferred_plane=1,
            ),
            principal_axes=ev.PrincipalAxes(
                t_axis=ev.Axis(azimuth=d.f(), plunge=d.f(), length=d.f()),
                p_axis=ev.Axis(azimuth=d.f(), plunge=d.f(), length=d.f()),
                n_axis=ev.Axis(azimuth=d.f(), plunge=d.f(), length=d.f()),
            ),
            azimuthal_gap=d.f(),
            station_polarity_count=d.i(),
            misfit=d.f(),
            station_distribution_ratio=d.f(),
            method_id=d.rid("hash"),
            evaluation_mode="automatic",
            evaluation_status="final",
            moment_tensor=ev.MomentTensor(
                resource_id=d.rid("mt"), scalar_moment=d.f(), double_couple=d.f()
            ),
            waveform_id=[
                ev.WaveformStreamID("XX", f"S{i}", "", "HHZ") for i in range(3)
            ],
            creation_info=_ci(d, 0),
            comments=_comments(0),
        )
        for m in range(3)
    ]
    # seis's own fields (HASH's grade, probability and count).
    for m, fm in enumerate(mechanisms):
        fm.extra = AttribDict(
            quality={"value": "ABC"[m], "namespace": schema.NAMESPACE},
            probability={"value": d.f(), "namespace": schema.NAMESPACE},
            n_acceptable={"value": d.f(), "namespace": schema.NAMESPACE},
        )
    magnitudes = [
        ev.Magnitude(
            resource_id=ev.ResourceIdentifier(f"{rid}/magnitude/{m}"),
            mag=d.f(),
            mag_errors=d.err(),
            magnitude_type="ML",
            origin_id=origins[0].resource_id,
            method_id=d.rid("ml"),
            station_count=d.i(),
            azimuthal_gap=d.f(),
            evaluation_mode="manual",
            evaluation_status="final",
            station_magnitude_contributions=[
                ev.StationMagnitudeContribution(
                    station_magnitude_id=sm.resource_id, residual=d.f(), weight=d.f()
                )
                for sm in station_magnitudes
            ],
            creation_info=_ci(d, 0),
            comments=_comments(0),
        )
        for m in range(3)
    ]
    return ev.Event(
        resource_id=ev.ResourceIdentifier(rid),
        event_type="earthquake",
        event_type_certainty="known",
        event_descriptions=[
            ev.EventDescription(text=f"event {k}", type="region name"),
            ev.EventDescription(text="near town", type="nearest cities"),
            ev.EventDescription(text="quarry", type="Flinn-Engdahl region"),
        ],
        station_magnitudes=station_magnitudes,
        creation_info=_ci(d, k),
        comments=_comments(k),
        picks=picks,
        amplitudes=amplitudes,
        origins=origins,
        magnitudes=magnitudes,
        focal_mechanisms=mechanisms,
        preferred_origin_id=origins[0].resource_id,
        preferred_magnitude_id=magnitudes[0].resource_id,
        preferred_focal_mechanism_id=mechanisms[0].resource_id,
    )


@pytest.fixture(scope="module")
def full():
    return ev.Catalog(events=[full_event(k) for k in range(3)])


@pytest.fixture(scope="module")
def full_tables(full):
    return T.to_tables(full)


def assert_tables_equal(a, b, ignore=(), by_event=False):
    for name in schema.TABLES:
        x, y = getattr(a, name), getattr(b, name)
        if by_event:  # objects hold the rows of each event together
            x, y = (
                df.sort_values("event_id", kind="stable").reset_index(drop=True)
                for df in (x, y)
            )
        cols = [c for c in x.columns if (name, c) not in ignore and c not in ignore]
        pd.testing.assert_frame_equal(x[cols], y[cols], check_exact=True)


class TestSchema:
    def test_tables_follow_schemas(self, full_tables):
        for name, df in full_tables.as_dict().items():
            assert list(df.columns) == list(schema.SCHEMAS[name])
            for col, kind in schema.SCHEMAS[name].items():
                dtype = df[col].dtype
                expected = {
                    "str": "str",
                    "float": "float64",
                    "time": "datetime64[ns]",
                    "bool": "bool",
                    "optional_bool": "boolean",
                    "comments": "object",
                    "objects": "object",
                }[kind]
                assert str(dtype) == expected, (name, col, dtype)
                if kind == "str":  # what the bindings read without a copy
                    assert df[col].array._pa_array.type == pa.large_string()

    def test_every_column_has_values(self, full_tables):
        """The fixture fills every column, so the fidelity tests cover all."""
        for name, df in full_tables.as_dict().items():
            for col, kind in schema.SCHEMAS[name].items():
                values = df[col]
                if kind == "str":
                    assert (values != "").any(), (name, col)
                elif kind in ("comments", "objects"):
                    assert values.map(len).gt(0).any(), (name, col)
                elif kind != "bool":
                    assert values.notna().any(), (name, col)

    def test_empty_table(self):
        df = schema.empty_table("picks")
        assert len(df) == 0 and list(df.columns) == list(schema.PICK_SCHEMA)

    @pytest.mark.parametrize("module", PYDANTIC_SCHEMAS)
    def test_enums_match_the_schemas(self, module):
        # ENUMS is copied so that reading tables imports neither.
        sc = pytest.importorskip(module)
        literals = {
            "polarity": sc.PickPolarity,
            "onset": sc.PickOnset,
            "evaluation_mode": sc.EvaluationMode,
            "evaluation_status": sc.EvaluationStatus,
            "event_type": sc.EventType,
            "event_type_certainty": sc.EventTypeCertainty,
            "event_description_type": sc.EventDescriptionType,
            "origin_type": sc.OriginType,
            "preferred_description": sc.OriginUncertaintyDescription,
            "depth_type": sc.OriginDepthType,
            "category": sc.AmplitudeCategory,
            "unit": sc.AmplitudeUnit,
        }
        assert dict(schema.ENUMS) == {
            column: typing.get_args(lit) for column, lit in literals.items()
        }


def _errors(column: str, attr: str) -> dict:
    prefix = f"{column}_" if column else ""
    return {
        f"{prefix}{part}": f"{attr}.{part}"
        for part in ("uncertainty", "lower_uncertainty", "upper_uncertainty")
    } | {f"{prefix}confidence_level": f"{attr}.confidence_level"}


_CREATION_PATHS = {
    "creation_time": "creation_info.creation_time",
    "author": "creation_info.author",
    "author_uri": "creation_info.author_uri",
    "agency_id": "creation_info.agency_id",
    "agency_uri": "creation_info.agency_uri",
    "version": "creation_info.version",
    "comments": "comments",
}

#: Each table's column and the attribute path of the ObsPy object of a row
#: that holds its value, written here independently of the reader (``^``:
#: the object's event; ``$``: the origin of an arrival). Object lists are
#: compared by one attribute of each item (after ``|``).
COLUMN_PATHS = {
    "events": {
        "event_id": "^resource_id",
        "source_id": "^resource_id",
        "event_type": "event_type",
        "event_type_certainty": "event_type_certainty",
        "event_description": "event_descriptions.0.text",
        "event_description_type": "event_descriptions.0.type",
        "other_event_descriptions": "event_descriptions.1:|text",
        "station_magnitudes": "station_magnitudes|mag",
        "preferred_origin_id": "preferred_origin_id",
        "preferred_magnitude_id": "preferred_magnitude_id",
        "preferred_focal_mechanism_id": "preferred_focal_mechanism_id",
        **_CREATION_PATHS,
    },
    "origins": {
        "event_id": "^resource_id",
        "resource_id": "resource_id",
        "preferred": "@preferred_origin_id",
        "time": "time",
        "latitude": "latitude",
        "longitude": "longitude",
        "depth": "depth",
        **_errors("time", "time_errors"),
        **_errors("latitude", "latitude_errors"),
        **_errors("longitude", "longitude_errors"),
        **_errors("depth", "depth_errors"),
        "depth_type": "depth_type",
        "time_fixed": "time_fixed",
        "epicenter_fixed": "epicenter_fixed",
        "reference_system_id": "reference_system_id",
        "method_id": "method_id",
        "earth_model_id": "earth_model_id",
        "origin_type": "origin_type",
        "region": "region",
        "evaluation_mode": "evaluation_mode",
        "evaluation_status": "evaluation_status",
        **{
            name: f"quality.{name}"
            for name in (
                "associated_phase_count",
                "used_phase_count",
                "associated_station_count",
                "used_station_count",
                "depth_phase_count",
                "standard_error",
                "azimuthal_gap",
                "secondary_azimuthal_gap",
                "ground_truth_level",
                "minimum_distance",
                "maximum_distance",
                "median_distance",
            )
        },
        **{
            name: f"origin_uncertainty.{name}"
            for name in (
                "horizontal_uncertainty",
                "min_horizontal_uncertainty",
                "max_horizontal_uncertainty",
                "azimuth_max_horizontal_uncertainty",
                "preferred_description",
                "confidence_level",
            )
        },
        **{
            name: f"origin_uncertainty.confidence_ellipsoid.{name}"
            for name in (
                "semi_major_axis_length",
                "semi_minor_axis_length",
                "semi_intermediate_axis_length",
                "major_axis_plunge",
                "major_axis_azimuth",
                "major_axis_rotation",
            )
        },
        "composite_times": "composite_times|second",
        **{name: f"extra.{name}.value" for name in schema.OWN_FIELDS["origins"]},
        **_CREATION_PATHS,
    },
    "picks": {
        "event_id": "^resource_id",
        "resource_id": "resource_id",
        "time": "time",
        "network": "waveform_id.network_code",
        "station": "waveform_id.station_code",
        "location": "waveform_id.location_code",
        "channel": "waveform_id.channel_code",
        "waveform_resource_uri": "waveform_id.resource_uri",
        "phase_hint": "phase_hint",
        "polarity": "polarity",
        "onset": "onset",
        "evaluation_mode": "evaluation_mode",
        "evaluation_status": "evaluation_status",
        **_errors("", "time_errors"),
        "backazimuth": "backazimuth",
        **_errors("backazimuth", "backazimuth_errors"),
        "horizontal_slowness": "horizontal_slowness",
        **_errors("horizontal_slowness", "horizontal_slowness_errors"),
        "slowness_method_id": "slowness_method_id",
        "method_id": "method_id",
        "filter_id": "filter_id",
        **_CREATION_PATHS,
    },
    "arrivals": {
        "event_id": "^resource_id",
        "origin_id": "$resource_id",
        "resource_id": "resource_id",
        "pick_id": "pick_id",
        "phase": "phase",
        "time_correction": "time_correction",
        "azimuth": "azimuth",
        "distance": "distance",
        "takeoff_angle": "takeoff_angle",
        **_errors("takeoff_angle", "takeoff_angle_errors"),
        "takeoff_azimuth": "extra.takeoff_azimuth.value",
        "time_residual": "time_residual",
        "horizontal_slowness_residual": "horizontal_slowness_residual",
        "backazimuth_residual": "backazimuth_residual",
        "time_weight": "time_weight",
        "horizontal_slowness_weight": "horizontal_slowness_weight",
        "backazimuth_weight": "backazimuth_weight",
        "earth_model_id": "earth_model_id",
        **_CREATION_PATHS,
    },
    "amplitudes": {
        "event_id": "^resource_id",
        "resource_id": "resource_id",
        "generic_amplitude": "generic_amplitude",
        **_errors("", "generic_amplitude_errors"),
        "type": "type",
        "category": "category",
        "unit": "unit",
        "period": "period",
        **_errors("period", "period_errors"),
        "snr": "snr",
        "reference": "time_window.reference",
        "time_begin": "time_window.begin",
        "time_end": "time_window.end",
        "scaling_time": "scaling_time",
        **_errors("scaling_time", "scaling_time_errors"),
        "pick_id": "pick_id",
        "network": "waveform_id.network_code",
        "station": "waveform_id.station_code",
        "location": "waveform_id.location_code",
        "channel": "waveform_id.channel_code",
        "waveform_resource_uri": "waveform_id.resource_uri",
        "magnitude_hint": "magnitude_hint",
        "method_id": "method_id",
        "filter_id": "filter_id",
        "evaluation_mode": "evaluation_mode",
        "evaluation_status": "evaluation_status",
        **_CREATION_PATHS,
    },
    "focal_mechanisms": {
        "event_id": "^resource_id",
        "resource_id": "resource_id",
        "preferred": "@preferred_focal_mechanism_id",
        "triggering_origin_id": "triggering_origin_id",
        **{
            f"{name}_{i}": f"nodal_planes.nodal_plane_{i}.{name}"
            for i in (1, 2)
            for name in ("strike", "dip", "rake")
        },
        "preferred_plane": "nodal_planes.preferred_plane",
        **{
            f"{axis}_{name}": f"principal_axes.{axis}_axis.{name}"
            for axis in "tpn"
            for name in ("azimuth", "plunge", "length")
        },
        "azimuthal_gap": "azimuthal_gap",
        "station_polarity_count": "station_polarity_count",
        "misfit": "misfit",
        "station_distribution_ratio": "station_distribution_ratio",
        **{
            name: f"extra.{name}.value"
            for name in schema.OWN_FIELDS["focal_mechanisms"]
            if name not in schema.AXIS_FIELDS
        },
        "method_id": "method_id",
        "evaluation_mode": "evaluation_mode",
        "evaluation_status": "evaluation_status",
        "moment_tensor": "moment_tensor|scalar_moment",
        "waveform_ids": "waveform_id|station_code",
        **_CREATION_PATHS,
    },
    "magnitudes": {
        "event_id": "^resource_id",
        "resource_id": "resource_id",
        "preferred": "@preferred_magnitude_id",
        "mag": "mag",
        **_errors("mag", "mag_errors"),
        "magnitude_type": "magnitude_type",
        "origin_id": "origin_id",
        "method_id": "method_id",
        "station_count": "station_count",
        "azimuthal_gap": "azimuthal_gap",
        "evaluation_mode": "evaluation_mode",
        "evaluation_status": "evaluation_status",
        "station_magnitude_contributions": "station_magnitude_contributions|weight",
        **_CREATION_PATHS,
    },
}


def _rows(event, table):
    """(object, its event, its origin) of each row of a table, in order."""
    if table == "events":
        return [(event, event, None)]
    if table == "arrivals":
        return [(a, event, o) for o in event.origins for a in o.arrivals]
    return [(x, event, None) for x in getattr(event, table)]


def _follow(obj, path: str):
    for part in path.split("."):
        if ":" in part:
            obj = obj[int(part.rstrip(":")) :]
        elif part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def _expected(obj, event, origin, path: str):
    if path.startswith("@"):  # whether the event prefers the object
        return getattr(event, path[1:]) == obj.resource_id
    if path.startswith("^"):
        obj, path = event, path[1:]
    elif path.startswith("$"):
        obj, path = origin, path[1:]
    if "|" in path:
        path, item = path.split("|")
        value = _follow(obj, path)
        value = value if isinstance(value, list) else [value]
        return [getattr(x, item) for x in value]
    value = _follow(obj, path)
    if path == "comments":
        return tuple(c.text for c in value)
    if isinstance(value, ev.ResourceIdentifier):
        return value.id
    if isinstance(value, UTCDateTime):
        return value.ns
    return "" if value is None else value


def _actual(cell, path: str):
    if "|" in path:
        _, item = path.split("|")
        return [getattr(x, item) for x in cell]
    if isinstance(cell, pd.Timestamp):
        return cell.value
    return cell


class TestColumns:
    """Every column holds the attribute it names (not merely round-trips)."""

    def test_paths_cover_the_schema(self):
        for name, paths in COLUMN_PATHS.items():
            assert list(paths) == list(schema.SCHEMAS[name]), name

    @pytest.mark.parametrize("table", list(COLUMN_PATHS))
    def test_every_column_is_its_attribute(self, full, full_tables, table):
        df = getattr(full_tables, table)
        rows = [r for event in full for r in _rows(event, table)]
        assert len(df) == len(rows) >= 3
        for column, path in COLUMN_PATHS[table].items():
            got = [_actual(c, path) for c in df[column]]
            want = [_expected(*r, path) for r in rows]
            assert got == want, (table, column)

    def test_brief_read_matches_the_full_one(self, full, full_tables):
        # pick_table's shortcut: pick columns it does not use are blank.
        brief = T._read(full, brief=True)
        used = [
            "event_id",
            "resource_id",
            "time",
            "network",
            "station",
            "location",
            "channel",
            "waveform_resource_uri",
            "phase_hint",
            "polarity",
            "onset",
            "uncertainty",
            "lower_uncertainty",
            "upper_uncertainty",
            "confidence_level",
        ]
        pd.testing.assert_frame_equal(brief.picks[used], full_tables.picks[used])
        assert list(brief.picks.columns) == list(schema.PICK_SCHEMA)
        for name in schema.TABLES:
            if name != "picks":
                pd.testing.assert_frame_equal(
                    getattr(brief, name), getattr(full_tables, name)
                )


class TestRoundTrip:
    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_round_trip_every_column(self, full_tables, output):
        obj = as_kind(full_tables, output)
        back = T.to_tables(obj)
        # Python datetimes hold microseconds; ObsPy outputs are ns-exact.
        tolerance = 500 if output == "pydantic" else 0
        times = [c for c, k in schema.PICK_SCHEMA.items() if k == "time"]
        assert_tables_equal(full_tables, back, ignore=times)
        for name in schema.TABLES:
            for col, kind in schema.SCHEMAS[name].items():
                if kind == "time":
                    a = getattr(full_tables, name)[col].to_numpy()
                    b = getattr(back, name)[col].to_numpy()
                    assert np.all(np.abs((a - b).astype(np.int64)) <= tolerance)

    def test_obspy_build_equals_pydantic_to_obspy(self, full_tables):
        # (obsplus's to_obspy keeps seis's own fields as the pydantic
        # comments that hold them, not in ``extra``: compared without them.)
        tables = full_tables.as_dict()
        for table, names in schema.OWN_FIELDS.items():
            tables[table] = tables[table].assign(
                **{
                    n: "" if schema.SCHEMAS[table][n] == "str" else np.nan
                    for n in names
                    if n not in schema.AXIS_FIELDS
                }
            )
        direct = T.to_obspy(tables)
        via = T.to_pydantic(tables).to_obspy()
        for a, b in zip(direct.events, via.events, strict=True):
            assert a.picks == b.picks
            assert a.origins == b.origins
            assert a.focal_mechanisms == b.focal_mechanisms
            assert a.magnitudes == b.magnitudes
            assert a.amplitudes == b.amplitudes

    def test_pydantic_output_validates(self, full_tables):
        cat = T.to_pydantic(full_tables)
        dumped = cat.model_dump()
        assert sc.Catalog.model_validate(dumped).model_dump() == dumped

    def test_obspy_arrival_finds_pick(self, full_tables):
        cat = T.to_obspy(full_tables)
        event = cat.events[0]
        arrival = event.preferred_origin().arrivals[0]
        assert arrival.pick_id.get_referred_object() is event.picks[0]

    def test_from_obspy_catalog_matches_quakeml(self, full, tmp_path):
        path = tmp_path / "cat.xml"
        full.write(str(path), "QUAKEML")
        from obspy import read_events

        # ObsPy's writer gives station magnitudes without an origin the
        # originID "None", and its reader leaves the empty errors of
        # composite times None.
        assert_tables_equal(
            T.to_tables(full),
            T.to_tables(read_events(str(path))),
            ignore={"station_magnitudes", "composite_times"},
        )

    def test_single_event(self, full):
        t = T.to_tables(full.events[1])
        assert t.events["event_id"].tolist() == [str(full.events[1].resource_id)]

    def test_tables_output(self, full_tables):
        assert T.to_tables(full_tables) is full_tables

    def test_example_catalog(self, example_catalog):
        t = T.to_tables(example_catalog)
        assert len(t.events) == 3 and len(t.magnitudes) == 3
        back = T.to_tables(T.to_pydantic(t))
        assert_tables_equal(t, back)

    def test_empty_catalog(self):
        t = T.to_tables(ev.Catalog())
        assert all(len(df) == 0 for df in t.as_dict().values())
        assert len(T.to_pydantic(t).events) == 0
        assert len(T.to_obspy(t).events) == 0

    def test_missing_values(self):
        event = ev.Event(picks=[ev.Pick()], origins=[ev.Origin()])
        t = T.to_tables(event)
        assert t.picks["network"].iloc[0] == "" and pd.isna(t.picks["time"].iloc[0])
        assert np.isnan(t.origins["latitude"].iloc[0])
        assert pd.isna(t.origins["time_fixed"].iloc[0])
        back = T.to_obspy(t).events[0]
        assert back.picks[0].waveform_id is None
        assert back.origins[0].quality is None and back.origins[0].time is None

    def test_nanoseconds_kept_from_obspy(self):
        pick = ev.Pick(time=UTCDateTime(ns=1_700_000_000_123_456_789))
        t = T.to_tables(ev.Event(picks=[pick]))
        assert t.picks["time"].iloc[0].value == 1_700_000_000_123_456_789


class TestMappingInput:
    def test_derives_events_and_ids(self):
        picks = pd.DataFrame(
            {
                "event_id": ["e1", "e1", "e2"],
                "time": ["2024-01-01T00:00:01", "2024-01-01T00:00:02", None],
                "station": ["A", "B", "A"],
                "phase_hint": ["P", "S", None],
                "polarity": ["positive", None, np.nan],
                "extra": [1, 2, 3],
            }
        )
        t = T.to_tables({"picks": picks})
        assert t.events["event_id"].tolist() == ["e1", "e2"]
        assert "extra" not in t.picks
        assert (
            t.picks["resource_id"].str.startswith("smi:local/seis/tables/pick/").all()
        )
        assert t.picks["polarity"].tolist() == ["positive", "", ""]
        assert pd.isna(t.picks["time"].iloc[2])

    def test_events_to_df_summary(self):
        events = pd.DataFrame(
            {
                "event_id": ["e1", "e2"],
                "time": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                "latitude": [1.0, 2.0],
                "longitude": [3.0, 4.0],
                "depth": [1000.0, 2000.0],
                "vertical_uncertainty": [10.0, 20.0],
                "magnitude": [1.5, np.nan],
                "magnitude_type": ["ML", ""],
            }
        )
        t = T.to_tables({"events": events})
        assert t.origins["preferred"].all()
        assert t.origins["depth_uncertainty"].tolist() == [10.0, 20.0]
        assert (
            t.events["preferred_origin_id"].tolist()
            == t.origins["resource_id"].tolist()
        )
        assert t.magnitudes["mag"].tolist() == [1.5]
        assert t.events["preferred_magnitude_id"].tolist()[1] == ""
        assert t.origins["time"].dtype == "datetime64[ns]"

    def test_obsplus_frames(self, full):
        obsplus = pytest.importorskip("obsplus")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frames = {
                "events": obsplus.events_to_df(full),
                "picks": obsplus.picks_to_df(full),
            }
        t = T.to_tables(frames)
        assert len(t.picks) == 9 and len(t.origins) == 3
        mine = T.to_tables(full).picks
        np.testing.assert_array_equal(
            t.picks.sort_values("resource_id")["time"].to_numpy(),
            mine.sort_values("resource_id")["time"].to_numpy(),
        )

    def test_arrivals_take_event_of_origin(self, full_tables):
        arrivals = full_tables.arrivals.drop(columns="event_id")
        t = T.to_tables({"origins": full_tables.origins, "arrivals": arrivals})
        assert (
            t.arrivals["event_id"].tolist() == full_tables.arrivals["event_id"].tolist()
        )

    def test_bad_enum(self):
        with pytest.raises(ValueError, match="polarity"):
            T.to_tables(
                {"picks": pd.DataFrame({"event_id": ["e"], "polarity": ["up"]})}
            )

    def test_bad_float(self):
        with pytest.raises(ValueError, match=r"picks\.backazimuth"):
            T.to_tables(
                {"picks": pd.DataFrame({"event_id": ["e"], "backazimuth": ["x"]})}
            )

    def test_constructor_normalizes(self):
        t = T.EventTables(picks=pd.DataFrame({"event_id": ["e"], "time": [0.0]}))
        assert t.events["event_id"].tolist() == ["e"]
        assert list(t.picks.columns) == list(schema.PICK_SCHEMA)

    def test_missing_objects(self):
        events = pd.DataFrame(
            {"event_id": ["a", "b"], "station_magnitudes": [None, np.nan]}
        )
        out = T.to_tables({"events": events}).events["station_magnitudes"]
        assert out.tolist() == [(), ()]

    def test_unknown_table(self):
        with pytest.raises(TypeError, match="unknown tables"):
            T.to_tables({"stations": pd.DataFrame()})

    def test_not_a_frame(self):
        with pytest.raises(TypeError, match="DataFrame"):
            T.to_tables({"picks": [1, 2]})

    def test_rows_without_event(self):
        with pytest.raises(ValueError, match="without an event_id"):
            T.to_tables({"picks": pd.DataFrame({"time": [0.0]})})

    def test_duplicate_ids(self):
        picks = pd.DataFrame(
            {
                "event_id": ["e", "e", "f"],
                "resource_id": ["p", "p", "p"],
                "station": ["A", "B", "C"],
            }
        )
        with pytest.warns(DuplicateWarning, match=r"^1 object.*: picks p \(event e\)$"):
            t = T.to_tables({"picks": picks})
        assert t.picks["event_id"].tolist() == ["e", "f"]
        assert t.picks["station"].tolist() == ["A", "C"]  # the first is kept
        with pytest.raises(ValueError, match="repeated event ids"):
            T.to_tables({"events": pd.DataFrame({"event_id": ["e", "e"]})})
        # Across events an id may repeat (picks shared by events).
        shared = pd.DataFrame({"event_id": ["e", "f"], "resource_id": ["p", "p"]})
        assert len(T.to_tables({"picks": shared}).picks) == 2

    def test_arrival_links(self, full_tables):
        e0 = full_tables.events["event_id"][0]
        bad = full_tables.arrivals["event_id"] == e0
        arrivals = full_tables.arrivals.assign(
            origin_id=full_tables.arrivals["origin_id"].where(~bad, "nope")
        )
        with pytest.warns(EventSkippedWarning, match="not the event's"):
            t = T.to_tables({"origins": full_tables.origins, "arrivals": arrivals})
        assert e0 not in set(t.origins["event_id"]) and len(t.arrivals)

    def test_repeated_origin_in_frames(self):
        """The first origin of an id is kept, and its id's arrivals with it."""
        origins = pd.DataFrame(
            {"event_id": ["e", "e"], "resource_id": ["o", "o"], "time": [0.0, 1.0]}
        )
        arrivals = pd.DataFrame(
            {"event_id": ["e"], "origin_id": ["o"], "pick_id": ["p"]}
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            with pytest.warns(DuplicateWarning, match=r"origins o \(event e\)"):
                t = T.to_tables({"origins": origins, "arrivals": arrivals})
        assert t.origins["time"].tolist() == [pd.Timestamp(0)]
        assert len(t.arrivals) == 1

    def test_comments_and_bools(self):
        events = pd.DataFrame(
            {"event_id": ["a", "b", "c"], "comments": ["x", None, ["y", "z"]]}
        )
        origins = pd.DataFrame(
            {
                "event_id": ["a", "b"],
                "time_fixed": [True, None],
                "preferred": [None, True],
            }
        )
        t = T.to_tables({"events": events, "origins": origins})
        assert t.events["comments"].tolist() == [("x",), (), ("y", "z")]
        assert t.origins["time_fixed"].tolist()[0] is True
        assert pd.isna(t.origins["time_fixed"].iloc[1])
        assert t.origins["preferred"].tolist() == [False, True]

    def test_repr_and_copy(self, full_tables):
        assert "picks=9" in repr(full_tables)
        c = full_tables.copy()
        assert c is not full_tables and c.picks is not full_tables.picks
        pd.testing.assert_frame_equal(c.picks, full_tables.picks)

    def test_tables_are_fresh_copies(self, full_tables):
        """Each access gives a new frame: editing one, ``.loc`` writes
        included, leaves the tables as they were, and editing a frame
        after building tables of it does not reach them."""
        t = full_tables.copy()
        before = {k: v.copy(deep=True) for k, v in t.as_dict().items()}
        picks = t.picks
        assert picks is not t.picks
        picks.loc[picks.index[0], "station"] = "CHANGED"
        origins = t.as_dict()["origins"]
        origins.loc[0, "latitude"] = -89.0
        for name, frame in t.as_dict().items():
            pd.testing.assert_frame_equal(frame, before[name])
        events = before["events"].copy()
        own = T.EventTables(events=events)
        events.loc[0, "event_id"] = "changed"
        assert own.events["event_id"].tolist() == before["events"]["event_id"].tolist()
        # a replacing frame is copied too: editing it later does not reach
        picks = t.picks
        new = t.replace(picks=picks)
        picks.loc[picks.index[0], "station"] = "LATER"
        assert new.picks["station"].iloc[0] == before["picks"]["station"].iloc[0]
        # the frames are held where pickles of earlier versions keep them
        assert set(vars(t)) >= set(T.TABLES)
        # on the class, a table is its descriptor (as inspect and the docs
        # see it), not a frame
        assert T.EventTables.picks.name == "picks"

    def test_bad_input(self):
        with pytest.raises(TypeError, match="expected an ObsPy"):
            T.to_tables(42)


class TestOutput:
    def test_check_input(self, full, full_tables):
        assert T.check_input(full) == "obspy"
        assert T.check_input({}) == "tables"
        assert T.check_input(full_tables) == "tables"
        with pytest.raises(TypeError, match="expected an ObsPy"):
            T.check_input(42)

    def test_object_kind(self, full, full_tables):
        assert T.object_kind(full) == "obspy"
        assert T.object_kind(T.to_pydantic(full_tables)) == "pydantic"
        assert T.object_kind(full_tables) == "tables"


def _results(t: T.EventTables):
    """A new origin per event (with an arrival) and a new magnitude for one."""
    ids = t.events["event_id"].tolist()
    origins = T.new_rows(
        "origins",
        "test",
        event_id=ids,
        time=np.full(len(ids), np.datetime64("2024-05-01T12:00:05", "ns")),
        latitude=np.arange(len(ids), dtype=float),
        longitude=0.0,
        depth=1000.0,
    )
    first_picks = t.picks.drop_duplicates("event_id").set_index("event_id")
    arrivals = T.new_rows(
        "arrivals",
        "test",
        event_id=ids,
        origin_id=origins["resource_id"].to_numpy(),
        pick_id=first_picks.loc[ids, "resource_id"].to_numpy(),
        phase="P",
        time_residual=0.25,
    )
    magnitudes = T.new_rows(
        "magnitudes", "test", event_id=ids[:1], mag=[3.0], preferred=[False]
    )
    return {"origins": origins, "arrivals": arrivals, "magnitudes": magnitudes}


class TestResults:
    def test_new_rows(self):
        rows = T.new_rows("origins", "prog", event_id=["a", "b"], latitude=[1.0, 2.0])
        assert rows["method_id"].tolist() == ["smi:local/seis/method/prog"] * 2
        assert rows["author"].tolist() == ["seis/prog"] * 2
        assert rows["resource_id"].str.startswith("smi:local/seis/prog/origin/").all()
        assert rows["creation_time"].notna().all()
        with pytest.raises(ValueError, match="different lengths"):
            T.new_rows("origins", "p", event_id=["a"], latitude=[1.0, 2.0])
        assert rows["version"].tolist() == [seis.__version__] * 2
        with pytest.raises(ValueError, match="no columns"):
            T.new_rows("origins", "p", event_id=["a"], bogus=[1])
        with pytest.raises(ValueError, match="no columns"):
            T.new_rows("events", "p", event_id=["a"], event_type=["earthquake"])
        notes = T.new_rows("events", "p", event_id=["a"], comments=[("x",)])
        assert list(notes.columns) == ["event_id", "comments"]

    def test_new_events(self, full_tables):
        """Associator output: two new events from unassociated picks, one
        pick shared by both and one without an id."""
        picks = full_tables.picks.drop(columns="event_id").iloc[:4].copy()
        picks.iloc[3, picks.columns.get_loc("resource_id")] = ""
        origins = T.new_rows(
            "origins",
            "assoc",
            time=np.full(2, np.datetime64("2024-05-01T12:00:05", "ns")),
            latitude=[1.0, 2.0],
            longitude=0.0,
        )
        out = T.new_events(
            "assoc",
            origins,
            picks,
            arrival_origin=[0, 0, 1, 1, 1],
            arrival_pick=[0, 1, 1, 2, 3],
            phase=["P", "S", "S", "P", "P"],
            time_residual=[0.1, 0.2, 0.3, 0.4, 0.5],
        )
        assert isinstance(out, T.EventTables)
        events = out.events["event_id"].tolist()
        assert len(events) == 2 and all("assoc/event" in e for e in events)
        assert out.events["author"].tolist() == ["seis/assoc"] * 2
        assert out.events["preferred_origin_id"].tolist() == (
            origins["resource_id"].tolist()
        )
        assert out.origins["event_id"].tolist() == events
        assert out.picks["event_id"].tolist() == [events[0]] * 2 + [events[1]] * 3
        ids = picks["resource_id"].tolist()
        assert out.picks["resource_id"].tolist()[:4] == ids[:2] + ids[1:3]
        assert "assoc/pick" in out.picks["resource_id"].iloc[4]
        assert out.arrivals["pick_id"].tolist() == out.picks["resource_id"].tolist()
        assert out.arrivals["origin_id"].tolist() == (
            [origins["resource_id"].iloc[0]] * 2 + [origins["resource_id"].iloc[1]] * 3
        )
        assert out.arrivals["time_residual"].tolist() == [0.1, 0.2, 0.3, 0.4, 0.5]
        cat = T.to_obspy(out)
        assert [len(e.picks) for e in cat] == [2, 3]
        assert (
            cat[1].preferred_origin().arrivals[2].pick_id.id
            == (out.picks["resource_id"].iloc[4])
        )
        # The event ids come from the picks' times, codes and phases, not
        # from their ids: the same picks give the same ids on every run.
        assert all(
            re.fullmatch(r"smi:local/seis/assoc/event/[0-9a-f]{16}", e) for e in events
        )
        again = T.new_events(
            "assoc",
            origins,
            picks.assign(resource_id=["a", "b", "c", "d"]),
            arrival_origin=[0, 0, 1, 1, 1],
            arrival_pick=[0, 1, 1, 2, 3],
        )
        assert again.events["event_id"].tolist() == events
        assert _digests(out) == [e.rsplit("/", 1)[1] for e in events]
        # A repeated pick id in an event: EventTables keeps the first (and
        # warns), and the id is the digest of the picks kept.
        twice = picks.assign(resource_id=["a", "b", "b", "d"])
        with pytest.warns(DuplicateWarning):
            out = T.new_events(
                "assoc",
                origins,
                twice,
                arrival_origin=[0, 0, 1, 1, 1],
                arrival_pick=[0, 1, 1, 2, 3],
            )
        assert len(out.picks) == 4
        assert _digests(out) == [e.rsplit("/", 1)[1] for e in out.events["event_id"]]
        assert out.events["event_id"].iloc[1] != events[1]
        # an origin without an id gets one; no picks give pickless events,
        # which share the digest of no picks
        bare = origins.assign(resource_id="")
        alone = T.new_events("assoc", bare)
        assert alone.origins["resource_id"].str.contains("assoc/origin").all()
        assert len(alone.picks) == len(alone.arrivals) == 0
        first, second = alone.events["event_id"]
        assert second == first + "#2"

    def test_new_events_rejects(self, full_tables):
        picks = full_tables.picks.iloc[:2]
        origins = T.new_rows("origins", "assoc", latitude=[1.0])
        with pytest.raises(ValueError, match="without event ids"):
            T.new_events("assoc", origins.assign(event_id="x"))
        with pytest.raises(ValueError, match="one length"):
            T.new_events("assoc", origins, picks, arrival_origin=[0], arrival_pick=[])
        with pytest.raises(ValueError, match="rows of origins and picks"):
            T.new_events("assoc", origins, picks, arrival_origin=[1], arrival_pick=[0])
        with pytest.raises(ValueError, match="rows of origins and picks"):
            T.new_events("assoc", origins, picks, arrival_origin=[0], arrival_pick=[2])

    def test_new_rows_take_arrow_strings_without_copy(self):
        import pyarrow as pa

        ids = pa.array(["a", "b"], pa.large_string())
        rows = T.new_rows("picks", "p", event_id=ids, phase_hint=pa.array(["P", "S"]))
        storage = rows["event_id"].array._pa_array.chunk(0)
        assert storage.buffers()[2].address == ids.buffers()[2].address
        assert rows["phase_hint"].tolist() == ["P", "S"]
        assert len(T.new_rows("picks", "p", event_id="a")) == 1

    def test_attach(self, full_tables):
        results = _results(full_tables)
        out = T.attach(full_tables, results)
        assert out is not full_tables and out.picks is not full_tables.picks
        pd.testing.assert_frame_equal(out.picks, full_tables.picks)
        assert len(out.origins) == len(full_tables.origins) + 3
        new = results["origins"]["resource_id"].tolist()
        assert out.events["preferred_origin_id"].tolist() == new
        assert out.origins.loc[out.origins["preferred"], "resource_id"].tolist() == new
        # preferred=False keeps the old preferred magnitude.
        assert (
            out.events["preferred_magnitude_id"].tolist()
            == full_tables.events["preferred_magnitude_id"].tolist()
        )
        # The input is unchanged.
        assert len(full_tables.origins) == 9

    def test_attach_leaves_the_tables(self, full_tables):
        t = full_tables.copy()
        before = t.copy()
        out = T.attach(t, _results(t))
        assert out is not t and len(out.origins) == 12
        assert_tables_equal(t, before)

    def test_attach_errors(self, full_tables):
        with pytest.raises(ValueError, match="unknown tables"):
            T.attach(full_tables, {"stations": pd.DataFrame()})
        with pytest.raises(ValueError, match="only event_id, comments"):
            T.attach(full_tables, {"events": pd.DataFrame({"event_type": ["x"]})})
        bad = T.new_rows("origins", "p", event_id=["nope"])
        with pytest.raises(ValueError, match="unknown events"):
            T.attach(full_tables, {"origins": bad})

    def test_station_magnitudes(self, full_tables):
        """New station magnitudes join their events, in every output kind,
        with the contributions of a new magnitude bound to them."""
        eid = full_tables.events["event_id"].iloc[0]
        ids = T.new_ids("p", "station_magnitude", 2)
        events = T.new_station_magnitudes(
            "p",
            event_id=[eid, eid],
            resource_id=ids,
            mag=[1.0, 2.0],
            station_magnitude_type="ML",
            network="N",
            station=["A", None],
            amplitude_id=["", "smi:local/x/amplitude/1"],
        )
        assert list(events["event_id"]) == [eid]
        sms = events["station_magnitudes"][0]
        assert [s.station_magnitude_type for s in sms] == ["ML", "ML"]
        assert sms[0].amplitude_id is None
        assert sms[1].waveform_id.station_code == ""
        assert sms[0].creation_info.author == "seis/p"
        cell = T.magnitude_contributions(ids, weight=[0.25, 0.75])
        assert [c.residual for c in cell] == [None, None]
        assert (
            T.magnitude_contributions(ids, residual=[0.1, np.nan])[1].residual is None
        )
        mags = T.new_rows(
            "magnitudes",
            "p",
            event_id=[eid],
            mag=[1.75],
            station_magnitude_contributions=[cell],
            preferred=False,
        )
        results = {"magnitudes": mags, "events": events}
        before = len(full_tables.events["station_magnitudes"].iloc[0])
        out = T.attach(full_tables, results)
        assert len(out.events["station_magnitudes"].iloc[0]) == before + 2
        cat = T.to_obspy(out)
        event = cat[0]
        mag = event.magnitudes[-1]
        target = mag.station_magnitude_contributions[1].station_magnitude_id
        assert target.get_referred_object() is event.station_magnitudes[-1]
        with pytest.raises(ValueError, match="station_magnitude_type"):
            T.new_station_magnitudes("p", event_id=[eid], magnitude_type="ML")
        with pytest.raises(ValueError, match="one value per station magnitude"):
            T.magnitude_contributions(ids, weight=[1.0])

    def test_attach_empty(self, full_tables):
        out = T.attach(
            full_tables, {"origins": T.new_rows("origins", "p", event_id=[])}
        )
        assert_tables_equal(out, full_tables)

    @pytest.mark.parametrize("kind", ["pydantic", "obspy", "tables"])
    def test_output_results_from_obspy(self, full, full_tables, kind):
        results = _results(full_tables)
        out = T.output_results(full, full_tables, results)
        t = T.to_tables(as_kind(out, kind))
        expected = T.attach(full_tables, results)
        ignore = {"creation_time", "time", "scaling_time", "reference"}
        assert_tables_equal(t, expected, ignore=ignore, by_event=True)
        # Attached to frozen copies of the ordinary input's events (a
        # frozen input's objects are shared: TestFrozenOutputs).
        assert out.events[0] is not full.events[0]
        assert out.events[0].picks[0] == full.events[0].picks[0]
        assert out.events[0].picks[0] is not full.events[0].picks[0]
        assert len(full.events[0].origins) == 3
        new_origin = out.events[0].preferred_origin()
        assert new_origin.arrivals[0].pick_id.get_referred_object() is not None

    def test_output_results_of_tables(self, full_tables):
        results = _results(full_tables)
        out = T.output_results(full_tables, full_tables, results)
        assert_tables_equal(out, T.attach(full_tables, results))

    def test_output_results_pydantic_attach(self, full_tables):
        source = T.to_pydantic(full_tables)
        results = _results(full_tables)
        out = T.output_results(source, full_tables, results)
        assert out.events[0].picks[0] is source.events[0].picks[0]
        assert len(source.events[0].origins) == 3 and len(out.events[0].origins) == 4
        assert (
            out.events[0].preferred_origin_id.id == results["origins"]["resource_id"][0]
        )
        # Events without results are shallow copies: their objects shared.
        partial = {k: v.iloc[:1] for k, v in results.items() if k != "magnitudes"}
        out = T.output_results(source, full_tables, partial)
        assert out.events[1] is not source.events[1]
        assert out.events[1].origins[0] is source.events[1].origins[0]

    @pytest.mark.parametrize("kind", ["pydantic", "obspy", "tables"])
    def test_output_results_leaves_the_input(self, full_tables, kind):
        source = as_kind(T.to_obspy(full_tables), kind)
        before = copy.deepcopy(source)
        out = T.output_results(source, T.to_tables(source), _results(full_tables))
        assert out is not source
        if kind == "tables":
            assert len(out.origins) == 12
            assert_tables_equal(source, before)
            return
        assert len(out.events[0].origins) == 4
        assert source == before and len(source.events[0].origins) == 3
        rid = out.events[0].preferred_origin_id.id
        assert rid.startswith("smi:local/seis/test/")
        assert source.events[0].preferred_origin_id.id != rid

    def test_output_results_single_event(self, full, full_tables):
        event = copy.deepcopy(full.events[0])
        t = T.to_tables(event)
        results = {k: v.iloc[:1] for k, v in _results(full_tables).items()}
        out = T.output_results(event, t, results)
        assert isinstance(out, ev.Event) and len(out.origins) == 4

    def test_output_results_of_pydantic_tables(self, full_tables):
        """Event tables give tables, which convert to the other kinds."""
        out = T.output_results(full_tables, full_tables, _results(full_tables))
        assert isinstance(out, T.EventTables)
        cat = T.to_pydantic(out)
        assert isinstance(cat, sc.Catalog) and len(cat.events[0].origins) == 4

    def test_arrivals_need_origins(self, full, full_tables):
        arrivals = T.new_rows(
            "arrivals",
            "p",
            event_id=full_tables.arrivals["event_id"].iloc[:1].to_numpy(),
            origin_id=full_tables.arrivals["origin_id"].iloc[:1].to_numpy(),
        )
        with pytest.raises(ValueError, match="must belong to new origins"):
            T.output_results(full, full_tables, {"arrivals": arrivals})
        # Also when other new origins are given.
        results = _results(full_tables)
        results["arrivals"] = pd.concat([results["arrivals"], arrivals])
        with pytest.raises(ValueError, match="must belong to new origins"):
            T.output_results(full, full_tables, results)
        # Built from tables, they join their origins.
        out = T.to_pydantic(T.output_results(full_tables, full_tables, results))
        assert len(out.events[0].origins[0].arrivals) == 4


class TestStreamIds:
    """Random streams come from an event's picks, never from resource ids."""

    @pytest.mark.parametrize(
        "ns", [499, 500, 501, -499, -500, -501, -1500, 2500, 1_700_000_000_000_000_500]
    )
    def test_obspy_and_its_pydantic_copy_agree(self, ns):
        """Pick times in ns (ObsPy) and in us (pydantic, rounded by
        `to_pydantic`) give one stream, at and around half microseconds."""
        wid = ev.WaveformStreamID("XX", "S1", "", "HHZ")
        pick = ev.Pick(time=UTCDateTime(ns=ns), waveform_id=wid, phase_hint="P")
        cat = obspy.Catalog([ev.Event(picks=[pick])])
        copy = T.to_pydantic(cat)
        assert T.stream_ids(T.to_tables(copy)) == T.stream_ids(T.to_tables(cat))

    @staticmethod
    def _event(rid=None, order=(0, 1), shift=0.0):
        picks = [
            ev.Pick(time=T0 + 1, waveform_id=_wid("A"), phase_hint="P"),
            ev.Pick(time=T0 + 2 + shift, waveform_id=_wid("B"), phase_hint="S"),
        ]
        e = ev.Event(
            picks=[picks[i] for i in order], origins=[ev.Origin(time=T0, latitude=1.0)]
        )
        if rid is not None:
            e.resource_id = ev.ResourceIdentifier(rid)
        return e

    def test_golden_value(self):
        # The rule is fixed: changing it changes seeded results. BLAKE2b
        # (digest_size=8) of the sorted pick keys, little-endian signed.
        e = self._event("smi:local/event/1")
        keys = sorted(
            f"{round((T0 + k)._ns / 1000)}\x1fXX\x1f{s}\x1f\x1fHHZ\x1f{ph}"
            for k, s, ph in ((1, "A", "P"), (2, "B", "S"))
        )
        digest = hashlib.blake2b("\x1e".join(keys).encode(), digest_size=8).digest()
        want = int.from_bytes(digest, "little", signed=True)
        assert T.stream_ids(T.to_tables(e)).tolist() == [want]
        assert want == -5827953866857596963

    def test_independent_of_ids_order_kind_and_position(self):
        base = T.stream_ids(T.to_tables(self._event("smi:a")))[0]
        # Random event and pick ids (ObsPy's own), another pick order, the
        # pydantic kind, and the event among others all keep the stream.
        for e in (self._event(), self._event("smi:b", order=(1, 0))):
            assert T.stream_ids(T.to_tables(e)).tolist() == [base]
        pyd = T.to_pydantic(self._event("smi:a"))
        assert T.stream_ids(T.to_tables(pyd)).tolist() == [base]
        other = self._event("smi:c", shift=0.5)
        cat = ev.Catalog(events=[other, self._event("smi:a")])
        streams = T.stream_ids(T.to_tables(cat))
        assert streams[1] == base != streams[0]

    def test_copies_share_a_stream_and_no_picks_is_one_stream(self):
        e = self._event("smi:a")
        t = T.to_tables(ev.Catalog(events=[e, e.copy(), ev.Event(), ev.Event()]))
        streams = T.stream_ids(t)
        assert t.events["event_id"].iloc[1].endswith("#2")
        assert streams[0] == streams[1] != streams[2] == streams[3]
        assert streams.dtype == np.int64
        assert len(T.stream_ids(T.EventTables())) == 0


class TestKits:
    def test_paused_gc_restores(self):
        import gc

        assert gc.isenabled()
        with _objects.paused_gc():
            assert not gc.isenabled()
        assert gc.isenabled()
        gc.disable()
        try:
            with _objects.paused_gc():
                pass
            assert not gc.isenabled()
        finally:
            gc.enable()

    def test_pydantic_kit_defaults_fresh(self):
        k = _objects.kit("pydantic")
        a, b = k.new("Pick"), k.new("Pick")
        assert a.comments == [] and a.comments is not b.comments
        assert a == sc.Pick.model_construct(resource_id=a.resource_id)

    def test_obspy_kit(self):
        k = _objects.kit("obspy")
        pick = k.new("Pick", resource_id=k.rid("smi:local/p"))
        assert pick == ev.Pick(resource_id="smi:local/p")
        assert pick.resource_id.get_referred_object() is pick
        assert isinstance(pick.time_errors, ev.QuantityError)
        assert k.new("QuantityError", uncertainty=1.0) == ev.QuantityError(
            uncertainty=1.0
        )


class TestAttachEdgeCases:
    """Results without ids, repeated ids, and links across events."""

    @pytest.mark.parametrize("output", ["pydantic", "obspy", "tables"])
    def test_results_without_ids(self, full_tables, output):
        source = full_tables if output == "tables" else as_kind(full_tables, output)
        results = {
            "origins": pd.DataFrame(
                {
                    "event_id": [full_tables.events["event_id"][0]],
                    "latitude": [9.0],
                    "time": ["2024-01-01"],
                }
            )
        }
        out = T.to_tables(T.output_results(source, full_tables, results))
        assert (out.origins["latitude"] == 9.0).sum() == 1
        assert out.origins.loc[out.origins["latitude"] == 9.0, "preferred"].all()

    def test_duplicate_pick_result(self, full, full_tables):
        dup = full_tables.picks.iloc[:1]
        with pytest.raises(ValueError, match="new picks repeat resource ids"):
            T.output_results(full, full_tables, {"picks": dup})

    def _two_origins(self, preferred=None, **events) -> dict:
        """Tables of the events "a" and "b" with two origins each."""
        origins = pd.DataFrame(
            {
                "event_id": ["a", "a", "b", "b"],
                "resource_id": ["a1", "a2", "b1", "b2"],
                "time": np.datetime64("2024-01-01", "ns"),
                "latitude": [35.0, 36.0, 37.0, 38.0],
                "longitude": -118.0,
                "depth": 5000.0,
            }
        )
        if preferred is not None:
            origins["preferred"] = preferred
        return {
            "events": pd.DataFrame({"event_id": ["a", "b"], **events}),
            "origins": origins,
        }

    @staticmethod
    def _used(tables) -> list[str]:
        used = select.reference_origins(tables)
        assert tables.origins["preferred"].sum() <= 2
        return used["resource_id"].tolist()

    @pytest.mark.parametrize(
        "preferred, used",
        [
            (None, ["a2", "b2"]),
            ([False] * 4, ["a2", "b2"]),
            ([True, False, False, False], ["a1", "b2"]),
            ([True, False, None, True], ["a1", "b2"]),
        ],
    )
    def test_a_preferred_column_counts(self, preferred, used):
        given = self._two_origins(preferred)
        tables = T.to_tables(given)
        assert self._used(tables) == used
        ids = tables.events["preferred_origin_id"].tolist()
        flagged = [bool(v) for v in preferred or [False] * 4]
        assert ids == ["a1" if flagged[0] else "", "b2" if flagged[3] else ""]
        # and without an events table
        assert self._used(T.to_tables({"origins": given["origins"]})) == used

    def test_the_events_table_decides_where_both_name_an_origin(self):
        flags = [True, False, True, False]
        given = self._two_origins(flags, preferred_origin_id=["a2", "other"])
        tables = T.to_tables(given)
        assert self._used(tables) == ["a2", "b1"]
        assert tables.origins["preferred"].tolist() == [False, True, True, False]
        # an origins table given alone replaces what was preferred
        new = tables.origins.assign(preferred=[True, False, False, False])
        assert self._used(tables.replace(origins=new)) == ["a1", "b1"]
        # an events table given alone, too
        ev = tables.events.assign(preferred_origin_id=["a1", "b2"])
        assert self._used(tables.replace(events=ev)) == ["a1", "b2"]

    @pytest.mark.parametrize("name", ["origins", "magnitudes", "focal_mechanisms"])
    def test_one_preferred_row_an_event(self, name):
        rows = pd.DataFrame({"event_id": ["a", "b", "b"], "preferred": True})
        message = f"{name}.preferred: must be True in at most one row an event, got 2"
        with pytest.raises(ValueError, match=f"{message} for 'b'"):
            T.to_tables({name: rows})
        for flags, got in ((["True", "False", "False"], "text"), ([-1, 0, 1], "-1")):
            bad = rows.assign(preferred=flags)
            with pytest.raises(ValueError, match=f"must be True or False, got {got}"):
                T.to_tables({name: bad})
        T.to_tables({name: rows.assign(preferred=[1.0, 0.0, np.nan])})

    @pytest.mark.parametrize("name", ["origins", "magnitudes", "focal_mechanisms"])
    def test_a_preferred_row_given_twice_is_one(self, name):
        """The repeat leaves with its warning, as one without a flag does."""
        rows = {"event_id": ["a"] * 3, "resource_id": ["x", "x", "y"]}
        rows = pd.DataFrame(rows).assign(preferred=[True, True, False])
        with pytest.warns(DuplicateWarning, match=r"x \(event a\)"):
            tables = T.to_tables({name: rows})
        table = getattr(tables, name)
        assert table["resource_id"].tolist() == ["x", "y"]
        assert table["preferred"].tolist() == [True, False]
        # two ids are two rows, whatever else repeats
        rows["preferred"] = True
        with pytest.raises(ValueError, match="at most one row an event, got 2 for 'a'"):
            T.to_tables({name: rows})

    def test_a_preferred_magnitude_counts(self):
        rows = {"event_id": ["a"] * 2, "mag": [1.0, 2.0], "preferred": [True, False]}
        tables = T.to_tables({"magnitudes": pd.DataFrame(rows)})
        assert select.preferred_magnitudes(tables).tolist() == [1.0]

    def test_preferred_is_per_event(self):
        origins = pd.DataFrame({"event_id": ["a", "b"], "resource_id": ["oa", "ob"]})
        events = pd.DataFrame(
            {"event_id": ["a", "b"], "preferred_origin_id": ["", "oa"]}
        )
        t = T.to_tables({"events": events, "origins": origins})
        assert not t.origins["preferred"].any()

    def test_copied_obspy_event_owns_its_id(self, full_tables):
        source = T.to_obspy(full_tables)
        results = {k: v.iloc[:1] for k, v in _results(full_tables).items()}
        out = T.output_results(source, full_tables, results)
        assert out.events[0].resource_id.get_referred_object() is out.events[0]
        assert source.events[0].resource_id.get_referred_object() is source.events[0]
        assert out.events[0].resource_id == source.events[0].resource_id


def _events_lost(a, b) -> set:
    """Fields lost between the events of two pydantic catalogs."""
    assert len(a.events) == len(b.events)
    lost = set()
    for x, y in zip(a.events, b.events, strict=True):
        lost |= lost_fields(x, y)
    return lost


#: The event-level part of UNREPRESENTED (the catalog's own attributes
#: aside).
EVENT_LOSSES = {f for f in schema.UNREPRESENTED if not f.startswith("Catalog.")}


def _without_own_fields(cat):
    """A pydantic catalog without the comments that hold seis's own fields
    (the conversion of ObsPy's ``extra`` drops them), and the number
    of arrival comments removed."""
    removed = 0

    def strip(obj) -> int:
        kept = [c for c in obj.comments if not c.text.startswith(schema.OWN_FIELD_TAG)]
        n = len(obj.comments) - len(kept)
        obj.comments = kept
        return n

    for event in cat.events:
        for origin in event.origins:
            strip(origin)
            for arrival in origin.arrivals:
                removed += strip(arrival)
        for fm in event.focal_mechanisms:
            strip(fm)
    return cat, removed


class TestFidelity:
    """Nothing the pydantic schema holds is lost, except UNREPRESENTED."""

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_tables_keep_every_pydantic_field(self, output):
        cat = rich_catalog(3)
        back = as_kind(T.to_tables(cat), output)
        if output == "obspy":
            back = sc.Catalog.model_validate(T.to_obspy(back))
        assert _events_lost(cat, back) == EVENT_LOSSES
        if output == "pydantic":
            assert lost_fields(cat, back) == set(schema.UNREPRESENTED)

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_obspy_objects_survive_tables(self, full, output):
        # Independent of the reader: compare the objects themselves, through
        # the pydantic model, field by field (the values of a row are all distinct).
        before = sc.Catalog.model_validate(full)
        built = as_kind(T.to_tables(full), output)
        if output == "obspy":
            after = sc.Catalog.model_validate(T.to_obspy(built))
        else:
            after = built
        if output == "pydantic":  # (ObsPy's extra, which validation drops)
            after, removed = _without_own_fields(after)
            assert removed == len(T.to_tables(full).arrivals)
        assert _events_lost(before, after) <= EVENT_LOSSES


def _one_origin(t: T.EventTables, event_ids=None, **columns) -> dict:
    """A new preferred origin (with an arrival on the first pick) per event."""
    ids = list(t.events["event_id"] if event_ids is None else event_ids)
    origins = T.new_rows(
        "origins",
        "test",
        event_id=ids,
        time=np.full(len(ids), np.datetime64("2024-05-01T12:00:05", "ns")),
        latitude=1.5,
        **columns,
    )
    first = t.picks.drop_duplicates("event_id").set_index("event_id")
    has_pick = [i for i in ids if i in first.index]
    sel = origins[origins["event_id"].isin(has_pick)]
    arrivals = T.new_rows(
        "arrivals",
        "test",
        origin_id=sel["resource_id"].to_numpy(),
        pick_id=first.loc[has_pick, "resource_id"].to_numpy(),
        phase="P",
    )
    return {"origins": origins, "arrivals": arrivals}


def _arrival_event(extra=None, comments=()):
    """An ObsPy event with one P pick and an origin with its arrival."""
    pick = ev.Pick(
        resource_id=ev.ResourceIdentifier("smi:local/own/pick"),
        time=T0,
        phase_hint="P",
        waveform_id=ev.WaveformStreamID("XX", "A", "", "HHZ"),
    )
    arrival = ev.Arrival(
        resource_id=ev.ResourceIdentifier("smi:local/own/arrival"),
        pick_id=pick.resource_id,
        phase="P",
        comments=[ev.Comment(text=t) for t in comments],
    )
    if extra is not None:
        arrival.extra = AttribDict(extra)
    origin = ev.Origin(time=T0, latitude=1.0, longitude=2.0, arrivals=[arrival])
    return ev.Event(
        resource_id=ev.ResourceIdentifier("smi:local/own"),
        picks=[pick],
        origins=[origin],
    )


def _own(value, namespace=schema.NAMESPACE):
    return {"takeoff_azimuth": {"value": value, "namespace": namespace}}


class TestOwnFields:
    """seis's own arrival field (``takeoff_azimuth``): ObsPy ``extra`` in
    seis's namespace, a tagged comment in pydantic, a column in the tables."""

    def test_obspy_extra_is_read(self):
        cases = [
            (_own(12.5), 12.5),
            (_own("33.25"), 33.25),  # (QuakeML gives text)
            (_own(1.0, "http://elsewhere"), np.nan),  # another namespace
            (_own("north"), np.nan),
            ({"takeoff_azimuth": 4.0}, np.nan),  # not a QuakeML extra
        ]
        for extra, want in cases:
            t = T.to_tables(_arrival_event(extra))
            np.testing.assert_equal(t.arrivals["takeoff_azimuth"].to_numpy(), [want])

    def test_quakeml_round_trip(self, tmp_path):
        out = T.to_obspy(T.to_tables(_arrival_event(_own(12.5))))
        path = tmp_path / "own.xml"
        out.write(str(path), format="QUAKEML")
        assert schema.NAMESPACE in path.read_text()
        back = T.to_tables(obspy.read_events(str(path)))
        assert back.arrivals["takeoff_azimuth"].tolist() == [12.5]

    def test_kinds_hold_it_their_way(self):
        t = T.to_tables(_arrival_event(_own(12.5), comments=["kept"]))
        assert t.arrivals["comments"].tolist() == [("kept",)]
        pyd = T.to_pydantic(t)
        texts = [c.text for c in pyd.events[0].origins[0].arrivals[0].comments]
        assert texts == ["kept", "seis:takeoff_azimuth=12.5"]
        obs = T.to_obspy(pyd)
        arrival = obs[0].origins[0].arrivals[0]
        assert [c.text for c in arrival.comments] == ["kept"]
        assert arrival.extra.takeoff_azimuth.value == 12.5
        assert arrival.extra.takeoff_azimuth.namespace == schema.NAMESPACE
        for kind in (pyd, obs, T.to_pydantic(_arrival_event(_own(12.5)))):
            back = T.to_tables(kind)
            assert back.arrivals["takeoff_azimuth"].tolist() == [12.5]
            assert back.arrivals["comments"].map(len).sum() <= 1

    def test_tagged_comments(self):
        # A tag in a comment of either kind is read; one of an unknown field
        # or without a value stays a comment; ObsPy's extra wins over a tag.
        texts = ["seis:takeoff_azimuth=7.0", "seis:other=1", "seis:nothing"]
        t = T.to_tables(_arrival_event(comments=texts))
        assert t.arrivals["takeoff_azimuth"].tolist() == [7.0]
        assert t.arrivals["comments"].tolist() == [tuple(texts[1:])]
        both = _arrival_event(_own(3.0), comments=texts[:1])
        assert T.to_tables(both).arrivals["takeoff_azimuth"].tolist() == [3.0]
        # Converted to pydantic as one comment (the extra's value), to ObsPy
        # as extra.
        pyd = T.to_pydantic(both).origins[0].arrivals[0]
        assert [c.text for c in pyd.comments] == ["seis:takeoff_azimuth=3.0"]
        obs = T.to_obspy(T.to_pydantic(_arrival_event(comments=texts)))
        arrival = obs.origins[0].arrivals[0]
        assert arrival.extra.takeoff_azimuth.value == 7.0
        assert [c.text for c in arrival.comments] == texts[1:]

    def test_every_path_reads_tags_alike(self):
        # A tag without a number is a comment like any other, on every path;
        # of several tags the first number counts (a NaN one carries none),
        # read directly or through ObsPy and back.
        bad = ["seis:takeoff_azimuth=north", "seis:takeoff_azimuth="]
        texts = ["seis:takeoff_azimuth=nan", *bad, "seis:takeoff_azimuth=10"]
        event = _arrival_event(comments=texts)
        pyd = T.to_pydantic(event)
        obs = T.to_obspy(pyd)
        arrival = obs.origins[0].arrivals[0]
        assert [c.text for c in arrival.comments] == bad
        for kind in (event, pyd, obs, T.to_pydantic(obs)):
            t = T.to_tables(kind)
            assert t.arrivals["takeoff_azimuth"].tolist() == [10.0]
            assert t.arrivals["comments"].tolist() == [tuple(bad)]
        # A NaN extra leaves the comment's number.
        mixed = _arrival_event(_own("north"), comments=texts[-1:])
        assert T.to_tables(mixed).arrivals["takeoff_azimuth"].tolist() == [10.0]
        arrival = T.to_obspy(T.to_pydantic(mixed)).origins[0].arrivals[0]
        assert arrival.extra.takeoff_azimuth.value == 10.0

    def test_origin_and_mechanism_fields_of_every_kind(self, tmp_path):
        # A relocation's cluster on its origin, HASH's grade (text) on its
        # mechanism: columns in the tables, tagged comments in pydantic,
        # ObsPy extra, and QuakeML elements.
        origin = ev.Origin(time=T0, latitude=1.0, longitude=2.0)
        origin.extra = AttribDict(cluster={"value": "3", "namespace": schema.NAMESPACE})
        fm = ev.FocalMechanism(comments=[ev.Comment(text="seis:quality=B")])
        fm.extra = AttribDict(
            n_acceptable={"value": 12.0, "namespace": schema.NAMESPACE},
            quality={"value": None, "namespace": schema.NAMESPACE},
        )
        event = ev.Event(origins=[origin], focal_mechanisms=[fm])
        t = T.to_tables(event)
        assert t.origins["cluster"].tolist() == [3.0]
        assert np.isnan(t.origins["cluster_size"]).all()
        assert t.focal_mechanisms[["quality", "n_acceptable"]].values.tolist() == [
            ["B", 12.0]
        ]
        assert t.focal_mechanisms["comments"].tolist() == [()]
        pyd = T.to_pydantic(t)
        texts = [c.text for c in pyd.events[0].focal_mechanisms[0].comments]
        assert texts == ["seis:quality=B", "seis:n_acceptable=12.0"]
        assert [c.text for c in pyd.events[0].origins[0].comments] == [
            "seis:cluster=3.0"
        ]
        obs = T.to_obspy(pyd)
        assert obs[0].focal_mechanisms[0].extra.quality.value == "B"
        assert obs[0].focal_mechanisms[0].comments == []
        path = tmp_path / "own.xml"
        obs.write(str(path), format="QUAKEML")
        for kind in (pyd, obs, obspy.read_events(str(path))):
            back = T.to_tables(kind)
            assert back.focal_mechanisms["quality"].tolist() == ["B"]
            assert back.focal_mechanisms["n_acceptable"].tolist() == [12.0]
            assert back.origins["cluster"].tolist() == [3.0]

    @pytest.mark.parametrize("n_length", [np.nan, 4.0])
    def test_axes_without_a_length_are_own_fields(self, tmp_path, n_length):
        """QuakeML's principal axes need T and P with azimuth, plunge and
        length: axes without a length (HASH's) are own fields, so the
        QuakeML validates, and every kind gives the table columns back."""
        axes = {"t_azimuth": 10.0, "t_plunge": 20.0, "p_azimuth": 100.0}
        axes |= {"p_plunge": 30.0, "n_azimuth": 200.0, "n_plunge": 50.0}
        origin = ev.Origin(time=T0, latitude=1.0, longitude=2.0)
        t = T.to_tables(ev.Event(origins=[origin]))
        fm = T.empty_table("focal_mechanisms").reindex([0])
        fm = fm.assign(
            event_id=t.events["event_id"], resource_id="smi:local/fm", **axes
        )
        t = t.replace(focal_mechanisms=fm)
        cat = T.to_obspy(t)
        mechanism = cat[0].focal_mechanisms[0]
        assert mechanism.principal_axes is None
        assert mechanism.extra.t_azimuth.value == 10.0
        path = tmp_path / "axes.xml"
        cat.write(str(path), format="QUAKEML", validate=True)
        # T and P complete: QuakeML holds them, an N without length is own.
        full = fm.assign(t_length=1.0, p_length=-1.0, n_length=n_length)
        both = T.to_obspy(t.replace(focal_mechanisms=full))
        held = both[0].focal_mechanisms[0]
        assert held.principal_axes.t_axis.length == 1.0
        assert (held.principal_axes.n_axis is None) == np.isnan(n_length)
        assert ("n_azimuth" in held.__dict__.get("extra", {})) == np.isnan(n_length)
        both.write(str(tmp_path / "both.xml"), format="QUAKEML", validate=True)
        for kind in (cat, T.to_pydantic(t), obspy.read_events(str(path))):
            back = T.to_tables(kind).focal_mechanisms
            assert back[list(axes)].values.tolist() == [list(axes.values())]
            assert back[["t_length", "p_length", "n_length"]].isna().all().all()
        back = T.to_tables(obspy.read_events(str(tmp_path / "both.xml")))
        cols = [*axes, "t_length", "p_length", "n_length"]
        np.testing.assert_array_equal(
            back.focal_mechanisms[cols].to_numpy(dtype=float),
            full[cols].to_numpy(dtype=float),
        )


class TestCrossKind:
    """Results converted to the other kind keep everything."""

    def test_pydantic_to_obspy(self):
        cat = rich_catalog(3)
        t = T.to_tables(cat)
        results = _one_origin(t, t.events["event_id"][:1])
        out = T.to_obspy(T.output_results(cat, t, results))
        assert isinstance(out, ev.Catalog) and len(cat.events[0].origins) == 3
        back = sc.Catalog.model_validate(out)
        # Untouched events (with moment tensors, station magnitudes, ...)
        # are exactly the model's own conversion.
        own = sc.Catalog.model_validate(cat.to_obspy())
        assert back.events[1:] == own.events[1:]
        assert back.events[1].focal_mechanisms[0].moment_tensor is not None
        assert back.events[1].station_magnitudes
        # The changed event keeps everything and gains the origin.
        assert lost_fields(own.events[0], back.events[0]) >= {"Event.origins"}
        assert back.events[0].origins[:3] == own.events[0].origins
        assert (
            back.events[0].preferred_origin_id.id
            == results["origins"]["resource_id"].iloc[0]
        )
        assert out.events[0].preferred_origin() is out.events[0].origins[-1]

    def test_obspy_to_pydantic(self, full, full_tables):
        results = _one_origin(full_tables, full_tables.events["event_id"][:1])
        out = T.to_pydantic(T.output_results(full, full_tables, results))
        out, removed = _without_own_fields(out)  # (validation drops extra)
        assert removed == len(full_tables.arrivals)
        own = sc.Catalog.model_validate(full)
        assert out.events[1:] == own.events[1:]
        assert out.events[0].origins[:3] == own.events[0].origins
        assert len(out.events[0].origins) == 4
        assert len(full.events[0].origins) == 3

    @pytest.mark.parametrize("output", ["pydantic", "obspy", "tables"])
    @pytest.mark.parametrize("kind", ["pydantic", "obspy"])
    def test_single_event_gives_event(self, full, kind, output):
        event = copy.deepcopy(full.events[0])
        if kind == "pydantic":
            event = sc.Event.model_validate(event)
        t = T.to_tables(event)
        out = as_kind(T.output_results(event, t, _one_origin(t)), output)
        if output == "tables":
            assert isinstance(out, T.EventTables) and len(out.origins) == 4
        else:
            cls = sc.Event if output == "pydantic" else ev.Event
            assert isinstance(out, cls) and len(out.origins) == 4


class TestRepeatedIds:
    """Ids repeat across events; within an event they are ambiguous."""

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_catalog_plus_copy(self, full, output):
        cat = full if output == "obspy" else sc.Catalog.model_validate(full)
        doubled = (
            cat + cat.copy()
            if output == "obspy"
            else cat.model_copy(
                update={"events": cat.events + copy.deepcopy(cat.events)}
            )
        )
        t = T.to_tables(doubled)
        keys = t.events["event_id"].tolist()
        first = str(cat.events[0].resource_id.id)
        assert keys[0] == first and keys[3] == f"{first}#2"
        out = T.output_results(doubled, t, _one_origin(t))
        assert [len(e.origins) for e in out.events] == [4] * 6
        # Each copy's new origin references its own copy's pick.
        if output == "obspy":
            for e in out.events:
                arrival = e.origins[-1].arrivals[0]
                assert arrival.pick_id.get_referred_object() is e.picks[0]

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_pick_shared_by_two_events(self, output):
        # SeisComP exports may list one pick in two events.
        pick = ev.Pick(
            resource_id=ev.ResourceIdentifier("smi:sc/pick/1"),
            time=T0,
            waveform_id=ev.WaveformStreamID("XX", "A", "", "HHZ"),
        )
        cat = ev.Catalog(
            events=[
                ev.Event(
                    resource_id=ev.ResourceIdentifier(f"smi:sc/e/{i}"), picks=[pick]
                )
                for i in range(2)
            ]
        )
        t = T.to_tables(cat)
        assert t.picks["resource_id"].tolist() == ["smi:sc/pick/1"] * 2
        out = as_kind(T.output_results(cat, t, _one_origin(t)), output)
        assert [e.origins[0].arrivals[0].pick_id.id for e in out.events] == [
            "smi:sc/pick/1"
        ] * 2

    def test_arrivals_without_public_id(self, full):
        event = copy.deepcopy(full.events[0])
        for arrival in event.origins[0].arrivals:
            arrival.resource_id = None
        t = T.to_tables(event)
        origin_id = event.origins[0].resource_id.id
        ids = t.arrivals.loc[t.arrivals["origin_id"] == origin_id, "resource_id"]
        assert ids.tolist() == [f"{origin_id}/arrival/{i}" for i in range(len(ids))]
        out = T.output_results(event, t, _one_origin(t))
        assert len(out.origins) == 4

    def test_repeated_ids_keep_the_first(self, full):
        cat = copy.deepcopy(full)
        bad = cat.events[0]
        bad.picks.append(bad.picks[0])
        with pytest.warns(DuplicateWarning, match=re.escape(bad.resource_id.id)):
            t = T.to_tables(cat)
        assert t.events["event_id"].tolist() == [e.resource_id.id for e in cat]
        mine = t.picks[t.picks["event_id"] == bad.resource_id.id]
        assert mine["resource_id"].tolist() == [
            p.resource_id.id for p in bad.picks[:-1]
        ]

    def test_ambiguous_shared_origin(self):
        origins = pd.DataFrame(
            {"event_id": ["a", "b"], "resource_id": ["o", "o"], "time": [0.0, 0.0]}
        )
        arrivals = pd.DataFrame({"origin_id": ["o"], "pick_id": ["p"]})
        with pytest.raises(ValueError, match=r"\['a', 'b'\]"):
            T.to_tables({"origins": origins, "arrivals": arrivals})

    def test_references_bind_to_own_objects(self, full):
        # Another live catalog with the same ids: the new arrival resolves
        # to the output's own pick, not the other catalog's.
        source = copy.deepcopy(full)
        other = copy.deepcopy(full)
        t = T.to_tables(source)
        out = T.output_results(source, t, _one_origin(t))
        for event, twin in zip(out.events, other.events, strict=True):
            pick = event.origins[-1].arrivals[0].pick_id.get_referred_object()
            assert pick is event.picks[0] and pick is not twin.picks[0]
            assert event.preferred_origin() is event.origins[-1]


class TestResultFields:
    def test_pydantic_keeps_fields_set(self, full):
        cat = sc.Catalog.model_validate(full)
        t = T.to_tables(cat)
        results = _one_origin(t)
        out = T.output_results(cat, t, results)
        dumped = out.events[0].model_dump(exclude_unset=True)
        assert len(dumped["origins"]) == 4
        assert (
            dumped["preferred_origin_id"]["id"]
            == results["origins"]["resource_id"].iloc[0]
        )

    @pytest.mark.parametrize("kind", ["pydantic", "obspy", "tables"])
    def test_event_comments(self, full, kind):
        source = as_kind(full, kind)
        t = T.to_tables(source)
        eid = t.events["event_id"].iloc[1]
        notes = pd.DataFrame({"event_id": [eid], "comments": [["converged", "ok"]]})
        out = T.output_results(source, t, {"events": notes})
        texts = T.to_tables(out).events["comments"].iloc[1]
        assert texts == (*t.events["comments"].iloc[1], "converged", "ok")
        assert T.object_kind(out) == kind
        if kind != "tables":
            ids = [c.resource_id.id for c in out.events[1].comments]
            assert len(set(ids)) == len(ids)
            # (An unchanged frozen event is shared; pydantic ones are copies.)
            assert (out.events[0] is source.events[0]) == (kind == "obspy")
            assert out.events[0].comments[0] is source.events[0].comments[0]

    def test_confidence_levels(self, full_tables):
        results = _one_origin(
            full_tables,
            depth_uncertainty=1.0,
            depth_confidence_level=68.0,
            time_uncertainty=0.1,
            time_confidence_level=95.0,
        )
        out = T.to_pydantic(T.output_results(full_tables, full_tables, results))
        origin = out.events[0].origins[-1]
        assert origin.depth_errors.confidence_level == 68.0
        assert origin.time_errors.confidence_level == 95.0

    def test_arrival_event_from_new_origin(self, full_tables):
        results = _one_origin(full_tables)
        assert (results["arrivals"]["event_id"] == "").all()
        out = T.attach(full_tables, results)
        new = out.arrivals.iloc[len(full_tables.arrivals) :]
        expected = results["origins"].set_index("resource_id")["event_id"]
        assert new["event_id"].tolist() == expected[new["origin_id"]].tolist()

    def test_arrival_event_from_existing_origin(self, full_tables):
        origin = full_tables.origins.iloc[1]
        arrivals = T.new_rows(
            "arrivals", "p", origin_id=[origin["resource_id"]], phase="S"
        )
        out = T.attach(full_tables, {"arrivals": arrivals})
        assert out.arrivals["event_id"].iloc[-1] == origin["event_id"]

    def test_obspy_references_of_amplitudes_and_mechanisms(self, full):
        source = copy.deepcopy(full)
        t = T.to_tables(source)
        eid, pick = t.picks["event_id"].iloc[0], t.picks["resource_id"].iloc[0]
        origin = t.origins.loc[t.origins["event_id"] == eid, "resource_id"].iloc[0]
        results = {
            "amplitudes": T.new_rows("amplitudes", "p", event_id=[eid], pick_id=[pick]),
            "focal_mechanisms": T.new_rows(
                "focal_mechanisms", "p", event_id=[eid], triggering_origin_id=[origin]
            ),
        }
        out = T.output_results(source, t, results).events[0]
        assert out.amplitudes[-1].pick_id.get_referred_object() is out.picks[0]
        fm = out.focal_mechanisms[-1]
        assert fm.triggering_origin_id.get_referred_object() is out.origins[0]
        assert out.preferred_focal_mechanism() is fm

    def test_pydantic_origin_needs_time(self, full_tables):
        rows = T.new_rows("origins", "p", event_id=full_tables.events["event_id"][:1])
        source = T.to_pydantic(full_tables)
        with pytest.raises(ValueError, match="new origins without a time"):
            T.output_results(source, full_tables, {"origins": rows})
        # ObsPy and the tables take it.
        out = T.to_obspy(T.output_results(full_tables, full_tables, {"origins": rows}))
        assert out.events[0].origins[-1].time is None


class TestTimeRange:
    """Times outside datetime64[ns]: NaT, or the event left out."""

    def test_far_creation_time_is_nat(self):
        event = ev.Event(
            resource_id=ev.ResourceIdentifier("smi:e"),
            creation_info=ev.CreationInfo(creation_time=UTCDateTime(2500, 1, 1)),
            origins=[ev.Origin(time=T0)],
        )
        with pytest.warns(TimeOutOfRangeWarning, match="events.creation_time") as w:
            t = T.to_tables(event)
        assert len(w) == 1
        assert pd.isna(t.events["creation_time"].iloc[0])
        assert len(t.origins) == 1

    def test_far_reference_origin_time_skips_event(self):
        far = UTCDateTime(2500, 1, 1)
        events = [
            ev.Event(
                resource_id=ev.ResourceIdentifier(f"smi:e/{i}"),
                origins=[ev.Origin(time=far if i else T0)],
                picks=[ev.Pick(time=T0)],
            )
            for i in range(3)
        ]
        with pytest.warns(EventSkippedWarning, match=r"smi:e/1.*smi:e/2") as w:
            t = T.to_tables(ev.Catalog(events=events))
        assert w[0].filename == __file__
        assert t.events["event_id"].tolist() == ["smi:e/0"]
        assert len(t.origins) == len(t.picks) == 1

    @pytest.mark.parametrize("preferred", [False, True])
    def test_far_other_origin_time_drops_the_origin(self, preferred):
        """Only the origin that is not the reference one (with its arrivals)."""
        far = UTCDateTime(2500, 1, 1)
        pick = ev.Pick(time=T0)
        old = ev.Origin(time=far, arrivals=[ev.Arrival(pick_id=pick.resource_id)])
        good = ev.Origin(time=T0, arrivals=[ev.Arrival(pick_id=pick.resource_id)])
        # The reference origin: the preferred one, else the last.
        order = [good, old] if preferred else [old, good]
        event = ev.Event(picks=[pick], origins=order)
        if preferred:
            event.preferred_origin_id = good.resource_id
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            with pytest.warns(
                TimeOutOfRangeWarning, match=re.escape(old.resource_id.id)
            ):
                t = T.to_tables(event)
        assert t.origins["resource_id"].tolist() == [good.resource_id.id]
        assert t.arrivals["origin_id"].tolist() == [good.resource_id.id]
        assert len(t.picks) == 1

    def test_far_pick_time_drops_the_pick(self):
        far = UTCDateTime(2500, 1, 1)
        picks = [ev.Pick(time=far if i == 1 else T0) for i in range(3)]
        event = ev.Event(origins=[ev.Origin(time=T0)], picks=picks)
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            with pytest.warns(
                TimeOutOfRangeWarning, match=re.escape(picks[1].resource_id.id)
            ) as w:
                t = T.to_tables(event)
        assert len(w) == 1 and w[0].filename == __file__
        assert t.picks["resource_id"].tolist() == [
            picks[0].resource_id.id,
            picks[2].resource_id.id,
        ]
        assert len(t.events) == len(t.origins) == 1

    def test_far_time_in_frames(self):
        picks = pd.DataFrame(
            {
                "event_id": ["a", "b"],
                "time": np.array(["2024-01-01", "2500-01-01"], dtype="datetime64[us]"),
            }
        )
        with pytest.warns(TimeOutOfRangeWarning, match=r"picks .* \(event b\)") as w:
            t = T.to_tables({"picks": picks})
        assert w[0].filename == __file__
        assert t.events["event_id"].tolist() == ["a", "b"]
        assert t.picks["event_id"].tolist() == ["a"]
        for value in ["2500-01-01T00:00:00", pd.Timestamp("2500-01-01").as_unit("us")]:
            frame = pd.DataFrame({"event_id": ["a"], "creation_time": [value]})
            with pytest.warns(TimeOutOfRangeWarning):
                t = T.to_tables({"origins": frame.assign(time=0.0)})
            assert pd.isna(t.origins["creation_time"].iloc[0])

    def test_missing_values(self):
        import pyarrow as pa

        frame = pd.DataFrame(
            {
                "event_id": ["a", "b", "c"],
                "time": pd.array([1.0, pd.NA, 2.0], dtype="Float64"),
                "creation_time": pd.array(
                    pa.array([0, None, 1], pa.timestamp("ms", tz="UTC")),
                    dtype=pd.ArrowDtype(pa.timestamp("ms", tz="UTC")),
                ),
                "network": pd.array(["XX", pd.NA, "YY"], dtype="string"),
            }
        )
        t = T.to_tables({"picks": frame})
        assert t.picks["time"].isna().tolist() == [False, True, False]
        assert t.picks["creation_time"].isna().tolist() == [False, True, False]
        assert t.picks["creation_time"].iloc[2].value == 1_000_000
        assert t.picks["network"].tolist() == ["XX", "", "YY"]


def test_waveform_resource_uri_only():
    pick = ev.Pick(
        time=T0, waveform_id=ev.WaveformStreamID(resource_uri="smi:local/stream/1")
    )
    t = T.to_tables(ev.Event(picks=[pick]))
    assert t.picks["waveform_resource_uri"].iloc[0] == "smi:local/stream/1"
    for output in ("pydantic", "obspy"):
        back = as_kind(t, output).events[0].picks[0]
        uri = back.waveform_id.resource_uri
        assert getattr(uri, "id", uri) == "smi:local/stream/1"


class TestRepeatedIdsAndReferences:
    """Ids shared across events, nested references, events without an id."""

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_arrivals_stay_with_their_event(self, output):
        # Two events share an origin id with different arrivals.
        origins = pd.DataFrame(
            {"event_id": ["a", "b"], "resource_id": "o", "time": [0.0, 1.0]}
        )
        picks = pd.DataFrame(
            {"event_id": ["a", "b"], "resource_id": ["pa", "pb"], "time": 0.0}
        )
        arrivals = pd.DataFrame(
            {"event_id": ["a", "b"], "origin_id": "o", "pick_id": ["pa", "pb"]}
        )
        t = T.to_tables({"origins": origins, "picks": picks, "arrivals": arrivals})
        out = as_kind(t, output)
        got = [[str(a.pick_id.id) for a in e.origins[0].arrivals] for e in out.events]
        assert got == [["pa"], ["pb"]]

    def test_nested_references_bind_to_own_objects(self, full):
        source = copy.deepcopy(full)
        other = copy.deepcopy(full)  # a live catalog with the same ids
        t = T.to_tables(source)
        eid = t.events["event_id"].iloc[0]
        origin = t.origins.loc[t.origins["event_id"] == eid, "resource_id"].iloc[0]
        magnitude = t.magnitudes.loc[t.magnitudes["event_id"] == eid, "resource_id"]
        # (data_used=[]: its default is None, which to_obspy rejects.)
        mt = sc.MomentTensor(
            derived_origin_id=sc.ResourceIdentifier(id=origin),
            moment_magnitude_id=sc.ResourceIdentifier(id=magnitude.iloc[0]),
            data_used=[],
        )
        rows = T.new_rows(
            "focal_mechanisms", "p", event_id=[eid], moment_tensor=[(mt,)]
        )
        out = T.output_results(source, t, {"focal_mechanisms": rows})
        event = out.events[0]
        got = event.focal_mechanisms[-1].moment_tensor
        assert got.derived_origin_id.get_referred_object() is event.origins[0]
        assert (
            got.derived_origin_id.get_referred_object()
            is not other.events[0].origins[0]
        )
        assert got.moment_magnitude_id.get_referred_object() is event.magnitudes[0]

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_event_without_id(self, output):
        # ObsPy allows an event without an id (pydantic does not); the result
        # converts to pydantic.
        source = ev.Event(picks=[ev.Pick(time=T0)])
        source.resource_id = None
        t = T.to_tables(source)
        eid = t.events["event_id"].iloc[0]
        results = _one_origin(t)
        results["events"] = T.new_rows("events", "p", event_id=[eid], comments="hi")
        out = T.output_results(source, t, results)
        if output == "pydantic":
            out = T.to_pydantic(out)
        assert T.object_kind(out) == output and not hasattr(out, "events")
        # The changed copy carries its id of the tables; the source has none.
        assert out.resource_id.id == eid and source.resource_id is None
        assert len(out.origins) == 1 and out.comments[-1].text == "hi"
        assert str(out.comments[-1].resource_id.id) == f"{eid}/comment/0"

    def test_new_rows_cells(self):
        rows = T.new_rows("events", "p", event_id=["e"], comments=[("a", "b")])
        assert rows["comments"].tolist() == [("a", "b")]
        rows = T.new_rows("events", "p", event_id=["e", "f"], comments=("a", "b"))
        assert rows["comments"].tolist() == [("a", "b")] * 2
        mt = sc.MomentTensor(data_used=[])
        rows = T.new_rows(
            "focal_mechanisms", "p", event_id=["e"], moment_tensor=[(mt,)]
        )
        assert rows["moment_tensor"].tolist() == [(mt,)]
        rows = T.new_rows(
            "focal_mechanisms", "p", event_id=["e", "f"], moment_tensor=mt
        )
        assert rows["moment_tensor"].tolist() == [(mt,)] * 2
        with pytest.raises(ValueError, match="different lengths"):
            T.new_rows("events", "p", event_id=["e"], comments=["x", "y"])

    def test_contributions_bind_to_own_station_magnitudes(self, full):
        source = copy.deepcopy(full)
        other = copy.deepcopy(full)  # a live catalog with the same ids
        t = T.to_tables(source)
        eid = t.events["event_id"].iloc[0]
        ids = [sm.resource_id.id for sm in source.events[0].station_magnitudes]
        contributions = tuple(
            sc.StationMagnitudeContribution(
                station_magnitude_id=sc.ResourceIdentifier(id=i), weight=1.0
            )
            for i in ids
        )
        rows = T.new_rows(
            "magnitudes",
            "p",
            event_id=[eid],
            mag=2.0,
            station_magnitude_contributions=[contributions],
        )
        out = T.output_results(source, t, {"magnitudes": rows})
        event = out.events[0]
        got = event.magnitudes[-1].station_magnitude_contributions
        assert len(got) == 3
        for c, own, twin in zip(
            got,
            event.station_magnitudes,
            other.events[0].station_magnitudes,
            strict=True,
        ):
            assert c.station_magnitude_id.get_referred_object() is own
            assert c.station_magnitude_id.get_referred_object() is not twin

    def test_attach_checks_arrival_links(self, full_tables):
        t = full_tables
        e0, e1 = t.events["event_id"].iloc[:2]
        foreign = t.origins.loc[t.origins["event_id"] == e1, "resource_id"].iloc[0]
        for origin_id in ("smi:local/nope", foreign):
            arrivals = T.new_rows(
                "arrivals", "p", event_id=[e0], origin_id=[origin_id], pick_id=["x"]
            )
            with pytest.raises(ValueError, match="not origins of their event"):
                T.attach(t, {"arrivals": arrivals})


def _wid(station):
    return ev.WaveformStreamID("XX", station, "", "HHZ")


class TestGeneratedIds:
    """Generated ids never take an id that a sibling has (item: a pick
    without an id next to a pick whose explicit id is the generated one)."""

    @staticmethod
    def _event():
        eid = "smi:local/e"
        picks = [
            ev.Pick(time=T0, waveform_id=_wid("A"), force_resource_id=False),
            ev.Pick(
                resource_id=ev.ResourceIdentifier(f"{eid}/pick/0"),
                time=T0 + 1,
                waveform_id=_wid("B"),
            ),
        ]
        origin = ev.Origin(
            resource_id=ev.ResourceIdentifier("smi:local/o"), time=T0, latitude=1.0
        )
        origin.arrivals = [
            ev.Arrival(
                pick_id=picks[0].resource_id, phase="P", force_resource_id=False
            ),
            ev.Arrival(
                resource_id=ev.ResourceIdentifier("smi:local/o/arrival/0"),
                pick_id=picks[1].resource_id,
                phase="P",
            ),
        ]
        picks[0].resource_id = None
        origin.arrivals[0].pick_id = None
        return ev.Event(
            resource_id=ev.ResourceIdentifier(eid), picks=picks, origins=[origin]
        )

    def test_nested_objects_read_like_conversion(self):
        # Objects held in a column (station magnitudes) get their ids as a
        # direct conversion gives them, not one at a time.
        eid = "smi:local/e"
        event = ev.Event(
            resource_id=ev.ResourceIdentifier(eid),
            station_magnitudes=[
                ev.StationMagnitude(mag=1.0, force_resource_id=False),
                ev.StationMagnitude(
                    resource_id=ev.ResourceIdentifier(f"{eid}/station_magnitude/0"),
                    mag=2.0,
                ),
            ],
        )
        event.station_magnitudes[0].resource_id = None
        ids = [f"{eid}/station_magnitude/0#2", f"{eid}/station_magnitude/0"]
        held = T.to_tables(event).events["station_magnitudes"].iloc[0]
        assert [m.resource_id.id for m in held] == ids
        direct = T.to_pydantic(T.to_tables(event)).events[0]
        assert [m.resource_id.id for m in direct.station_magnitudes] == ids

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_generated_ids_avoid_explicit_ones(self, output):
        event = self._event()
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            t = T.to_tables(event)
        picks = ["smi:local/e/pick/0#2", "smi:local/e/pick/0"]
        arrivals = ["smi:local/o/arrival/0#2", "smi:local/o/arrival/0"]
        assert t.picks["resource_id"].tolist() == picks
        assert t.arrivals["resource_id"].tolist() == arrivals
        # The output (with_ids for ObsPy, the converter for pydantic) gives
        # the objects the ids the tables gave them.
        out = T.output_results(event, t, _one_origin(t))
        if output == "pydantic":
            out = T.to_pydantic(out)
        assert T.object_kind(out) == output
        assert [p.resource_id.id for p in out.picks] == picks
        assert [a.resource_id.id for a in out.origins[0].arrivals] == arrivals
        assert out.origins[-1].arrivals[0].pick_id.id == picks[0]
        back = T.to_tables(out)
        assert back.picks["resource_id"].tolist() == picks
        assert back.arrivals["resource_id"].tolist()[:2] == arrivals
        assert event.picks[0].resource_id is None  # the input is unchanged

    def test_child_ids(self):
        objs = [
            ev.Comment(text="a", force_resource_id=False),
            ev.Comment(text="b", resource_id=ev.ResourceIdentifier("p/comment/0")),
            ev.Comment(text="c", resource_id=ev.ResourceIdentifier("p/comment/0#2")),
            ev.Comment(text="d", force_resource_id=False),
        ]
        assert _objects.child_ids(objs, "p", "comment") == [
            "p/comment/0#3",
            "p/comment/0",
            "p/comment/0#2",
            "p/comment/3",
        ]


class TestCopiedOriginReferences:
    """An origin copied to give its arrivals ids: the output's references
    resolve to the copy, the caller's to the caller's objects."""

    @staticmethod
    def _catalog(mode: str = "set"):
        """The event, its references made by ObsPy's setters (``"set"``),
        scoped (``"scoped"``), or bare (``"bare"``: no parent scope, as
        objects made without setters, e.g. by seis, hold them)."""
        rid = ev.ResourceIdentifier
        pick = ev.Pick(resource_id=rid("smi:x/p"), time=T0, waveform_id=_wid("A"))
        origin = ev.Origin(resource_id=rid("smi:x/o"), time=T0, latitude=1.0)
        origin.arrivals = [ev.Arrival(pick_id=rid("smi:x/p"), phase="P")]
        origin.arrivals[0].resource_id = None
        amplitude = ev.Amplitude(resource_id=rid("smi:x/a"), pick_id=rid("smi:x/p"))
        station_mag = ev.StationMagnitude(
            resource_id=rid("smi:x/sm"), origin_id=rid("smi:x/o"), mag=1.0
        )
        station_mag.amplitude_id = rid("smi:x/a")
        magnitude = ev.Magnitude(
            resource_id=rid("smi:x/m"),
            mag=1.0,
            origin_id=rid("smi:x/o"),
            station_magnitude_contributions=[
                ev.StationMagnitudeContribution(station_magnitude_id=rid("smi:x/sm"))
            ],
        )
        mechanism = ev.FocalMechanism(
            resource_id=rid("smi:x/fm"),
            triggering_origin_id=rid("smi:x/o"),
            moment_tensor=ev.MomentTensor(
                resource_id=rid("smi:x/mt"),
                derived_origin_id=rid("smi:x/o"),
                moment_magnitude_id=rid("smi:x/m"),
            ),
        )
        event = ev.Event(
            resource_id=rid("smi:x/e"),
            picks=[pick],
            amplitudes=[amplitude],
            origins=[origin],
            station_magnitudes=[station_mag],
            magnitudes=[magnitude],
            focal_mechanisms=[mechanism],
            preferred_origin_id=rid("smi:x/o"),
            preferred_magnitude_id=rid("smi:x/m"),
            preferred_focal_mechanism_id=rid("smi:x/fm"),
        )
        if mode == "scoped":
            event.scope_resource_ids()
        if mode == "bare":
            mt = mechanism.moment_tensor
            contribution = magnitude.station_magnitude_contributions[0]
            for obj, attr in [
                (origin.arrivals[0], "pick_id"),
                (amplitude, "pick_id"),
                (station_mag, "origin_id"),
                (station_mag, "amplitude_id"),
                (magnitude, "origin_id"),
                (contribution, "station_magnitude_id"),
                (mechanism, "triggering_origin_id"),
                (mt, "derived_origin_id"),
                (mt, "moment_magnitude_id"),
                (event, "preferred_origin_id"),
                (event, "preferred_magnitude_id"),
                (event, "preferred_focal_mechanism_id"),
            ]:
                obj.__dict__[attr] = rid(obj.__dict__[attr].id)
        return ev.Catalog(events=[event])

    @staticmethod
    def _assert_resolve_within(e):
        def to(rid):
            return rid.get_referred_object()

        origin, magnitude = e.origins[0], e.magnitudes[0]
        mt = e.focal_mechanisms[0].moment_tensor
        assert to(e.origins[0].arrivals[0].pick_id) is e.picks[0]
        assert to(e.amplitudes[0].pick_id) is e.picks[0]
        assert to(e.station_magnitudes[0].origin_id) is origin
        assert to(e.station_magnitudes[0].amplitude_id) is e.amplitudes[0]
        assert to(magnitude.origin_id) is origin
        contribution = magnitude.station_magnitude_contributions[0]
        assert to(contribution.station_magnitude_id) is e.station_magnitudes[0]
        assert to(e.focal_mechanisms[0].triggering_origin_id) is origin
        assert to(mt.derived_origin_id) is origin
        assert to(mt.moment_magnitude_id) is magnitude
        assert e.preferred_origin() is origin
        assert e.preferred_magnitude() is magnitude
        assert e.preferred_focal_mechanism() is e.focal_mechanisms[0]

    @pytest.mark.parametrize("mode", ["set", "scoped", "bare"])
    def test_both_directions(self, mode):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # (ObsPy's id warnings)
            cat = self._catalog(mode)
            t = T.to_tables(cat)
            eid = t.events["event_id"].iloc[0]
            results = {
                "events": T.new_rows("events", "p", event_id=[eid], comments="x")
            }
            out = T.output_results(cat, t, results)
            mine, theirs = out.events[0], cat.events[0]
            assert mine.origins[0] is not theirs.origins[0]  # the copy
            assert mine.origins[0].arrivals[0].resource_id.id == "smi:x/o/arrival/0"
            assert theirs.origins[0].arrivals[0].resource_id is None
            self._assert_resolve_within(mine)
            self._assert_resolve_within(theirs)
            # (Frozen copies of the ordinary input's objects.)
            assert mine.picks[0] == theirs.picks[0]
            assert mine.amplitudes[0] == theirs.amplitudes[0]
            # Of a frozen input, objects that refer to nothing copied are
            # shared.
            frozen = T.to_catalog(cat)
            out = T.output_results(frozen, T.to_tables(frozen), results)
            self._assert_resolve_within(out.events[0])
            assert out.events[0].picks[0] is frozen.events[0].picks[0]
            assert out.events[0].amplitudes[0] is frozen.events[0].amplitudes[0]

    def test_other_events_keep_their_references(self):
        # An event that is not changed, sharing the copied origin, still
        # resolves its (unbound) reference to the caller's origin.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cat = self._catalog("set")
            origin = cat.events[0].origins[0]
            other = ev.Event(resource_id=ev.ResourceIdentifier("smi:x/e2"))
            other.origins = [origin]
            other.preferred_origin_id = "smi:x/o"
            cat.events.append(other)
            t = T.to_tables(cat)
            eid = t.events["event_id"].iloc[0]
            results = {
                "events": T.new_rows("events", "p", event_id=[eid], comments="x")
            }
            out = T.output_results(cat, t, results)
            assert out.events[0].origins[0] is not origin
            assert out.events[0].preferred_origin() is out.events[0].origins[0]
            assert other.preferred_origin() is origin


class TestPlanCache:
    def test_a_concurrent_caller_never_sees_a_partial_plan(self, monkeypatch):
        # A call for Arrival's plan made while Arrival's plan is being worked
        # out (as a second thread would make it) gets the full plan, never
        # a placeholder: the cache holds only complete plans.
        _obspy._PLANS.clear()
        seen = []
        calls = []

        class Hook(list):
            def __iter__(self):
                if not calls:
                    calls.append(1)
                    seen.append(_obspy._plan(ev.Arrival))
                return super().__iter__()

        monkeypatch.setattr(ev.Arrival, "_properties", Hook(ev.Arrival._properties))
        plan = _obspy._plan(ev.Arrival)
        assert "pick_id" in plan[0]
        assert seen == [plan]
        _obspy._PLANS.clear()

    def test_threads(self):
        # The real race, best effort (it shows rarely without the fix).
        import sys
        import threading

        cat = TestCopiedOriginReferences._catalog()
        t = T.to_tables(cat)
        switch = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            for _ in range(20):
                _obspy._PLANS.clear()
                outs = [None, None]
                barrier = threading.Barrier(2)

                def run(i, barrier=barrier, outs=outs):
                    barrier.wait()
                    outs[i] = T.output_results(cat, t, _one_origin(t))

                threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()
                for out in outs:
                    e = out.events[0]
                    pick = e.origins[-1].arrivals[0].pick_id.get_referred_object()
                    assert pick is e.picks[0]
        finally:
            sys.setswitchinterval(switch)


class TestOutputLists:
    """
    A pydantic output shares objects with the input but no list: appending
    to any of its lists never reaches the input (ObsPy outputs are frozen:
    tests/core/test_frozen.py).
    """

    @staticmethod
    def _lists(obj) -> dict:
        return {k: v for k, v in obj.__dict__.items() if type(v) is list}

    @pytest.mark.parametrize("kind", ["pydantic"])
    @pytest.mark.parametrize("changed", [False, True])
    def test_no_list_shared(self, full, kind, changed):
        source = full if kind == "obspy" else T.to_pydantic(T.to_tables(full))
        source.comments = [_objects.kit(kind).new("Comment", text="a catalog note")]
        t = T.to_tables(source)
        results = _results(t) if changed else {}
        before = T.to_tables(source)
        out = T.output_results(source, t, results)
        assert type(out) is type(source) and out is not source
        assert len(out.events) == len(source.events) > 1
        catalog_lists = self._lists(out)
        assert {"events", "comments"} <= set(catalog_lists)
        for name, values in catalog_lists.items():
            assert values is not getattr(source, name), name
        for mine, theirs in zip(out.events, source.events, strict=True):
            assert mine is not theirs
            lists = self._lists(mine)
            assert {"picks", "origins", "magnitudes", "amplitudes", "comments"} <= set(
                lists
            )
            for name, values in lists.items():
                assert values is not getattr(theirs, name), name
            # The elements stay shared (no copy).
            assert all(a is b for a, b in zip(mine.picks, theirs.picks, strict=True))
        # Appending to every output list leaves the input as it was.
        for event in out.events:
            for values in self._lists(event).values():
                values.append(values[0] if values else None)
        out.events.append(out.events[0])
        out.comments.append(None)
        assert_tables_equal(T.to_tables(source), before)

    @pytest.mark.parametrize("kind", ["obspy", "pydantic"])
    def test_single_event(self, full, kind):
        source = full if kind == "obspy" else T.to_pydantic(T.to_tables(full))
        event = source.events[0]
        out = T.output_results(event, T.to_tables(event), {})
        assert out is not event and out.picks is not event.picks
        assert out.picks == event.picks

    @pytest.mark.parametrize("kind", ["obspy", "pydantic"])
    def test_without_results_the_input_is_left(self, full, kind):
        source = full if kind == "obspy" else T.to_pydantic(T.to_tables(full))
        before = copy.deepcopy(source)
        picks = source.events[0].picks
        out = T.output_results(source, T.to_tables(source), {})
        assert out is not source and out.events[0].picks is not picks
        assert source == before and source.events[0].picks is picks

    def test_obspy_copy_ids_bind_to_the_copy(self, full):
        out = T.output_results(full, T.to_tables(full), {})
        assert out.events[0].resource_id is not full.events[0].resource_id
        assert out.events[0].resource_id.get_referred_object() is out.events[0]


class TestUpdateChildren:
    """`update_children()`: objects of the events changed by a function."""

    @pytest.mark.parametrize("kind", ["obspy", "frozen", "pydantic"])
    @pytest.mark.parametrize("single", [False, True])
    def test_only_the_named_objects_change(self, full, kind, single):
        source = {"obspy": T.to_obspy, "frozen": T.to_catalog}.get(kind, T.to_pydantic)(
            T.to_tables(full)
        )
        source = source.events[0] if single else source
        before = T.to_tables(source)
        row = before.origins.iloc[0]
        seen = []

        def deeper(origin):
            seen.append(origin.depth)
            return {"depth": origin.depth + 1000.0}

        out = T.update_children(
            source, "origins", {row["event_id"]: {row["resource_id"]: deeper}}
        )
        assert seen == [row["depth"]]
        assert T.object_kind(out) == ("pydantic" if kind == "pydantic" else "obspy")
        if kind != "pydantic":
            assert assert_frozen(out)
        assert isinstance(out, type(source)) or kind == "obspy"
        after = T.to_tables(out)
        want = before.origins
        want.loc[0, "depth"] += 1000.0
        pd.testing.assert_frame_equal(after.origins, want)
        for name in ("picks", "arrivals", "magnitudes", "events"):
            pd.testing.assert_frame_equal(getattr(after, name), getattr(before, name))
        # A changed object has lists of its own.
        new, old = (T.events_of(x)[0].origins[0] for x in (out, source))
        assert new is not old and new.arrivals and new.comments
        if kind == "pydantic":
            assert new.arrivals is not old.arrivals
            assert new.comments is not old.comments
        # The source is unchanged, and its unchanged objects are shared.
        pd.testing.assert_frame_equal(T.to_tables(source).origins, before.origins)
        if kind != "obspy":
            events, given = T.events_of(out), T.events_of(source)
            assert events[0] is not given[0]
            assert all(
                a is b for a, b in zip(events[0].picks, given[0].picks, strict=True)
            )

    def test_references_name_the_new_object(self, full):
        source = T.to_catalog(full)
        event = source[0]
        arrival = next(a for o in event.origins for a in o.arrivals)
        old = arrival.pick_id.get_referred_object()
        assert any(old is p for p in event.picks) and old.polarity != "negative"
        change = {arrival.pick_id.id: lambda pick: {"polarity": "negative"}}
        out = T.update_children(source, "picks", {event.resource_id.id: change})
        new = next(a for o in out[0].origins for a in o.arrivals)
        pick = new.pick_id.get_referred_object()
        assert pick.polarity == "negative"
        assert any(pick is p for p in out[0].picks)
        assert arrival.pick_id.get_referred_object() is old


class TestRepeatedObjects:
    @pytest.mark.parametrize(
        "table", ["origins", "picks", "focal_mechanisms", "magnitudes"]
    )
    def test_repeated_object_keeps_the_first(self, full, table):
        cat = copy.deepcopy(full)
        bad = cat.events[1]
        objs = getattr(bad, table)
        before = len(T.to_tables(cat).__dict__[table])
        twin = copy.copy(objs[0])  # the same id, another object
        objs.append(twin)
        rid = re.escape(objs[0].resource_id.id)
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            with pytest.warns(DuplicateWarning, match=rf"{table} {rid} \(event"):
                t = T.to_tables(cat)
        assert t.events["event_id"].tolist() == [e.resource_id.id for e in cat]
        assert len(getattr(t, table)) == before
        if table == "origins":
            # The repeat's arrivals leave with it.
            arrivals = t.arrivals[t.arrivals["event_id"] == bad.resource_id.id]
            n = sum(len(o.arrivals) for o in objs[:-1])
            assert len(arrivals) == n


class TestEventStreams:
    """Content ids of events without a resource id (not their position)."""

    @staticmethod
    def _anonymous(k):
        """An event without an id (its origin and pick have theirs)."""
        rid = ev.ResourceIdentifier
        e = ev.Event(
            origins=[
                ev.Origin(
                    resource_id=rid(f"smi:c/o/{k}"),
                    time=T0 + k,
                    latitude=1.0 + k,
                    longitude=2.0,
                )
            ],
            picks=[
                ev.Pick(
                    resource_id=rid(f"smi:c/p/{k}"),
                    time=T0 + k + 1,
                    waveform_id=_wid("A"),
                    phase_hint="P",
                )
            ],
            magnitudes=[ev.Magnitude(resource_id=rid(f"smi:c/m/{k}"), mag=1.5)],
        )
        e.resource_id = None
        return e

    def test_mapping_input_takes_event_id(self):
        events = pd.DataFrame({"event_id": ["a", "b"]})
        t = T.to_tables({"events": events})
        assert (t.events["source_id"] == "").all()
        assert t.events["event_id"].tolist() == ["a", "b"]

    def test_position_free_without_an_id(self):
        named = ev.Event(resource_id=ev.ResourceIdentifier("smi:local/event/1"))
        a, b = self._anonymous(0), self._anonymous(1)
        first = T.to_tables(ev.Catalog(events=[a, named, b])).events["event_id"]
        swapped = T.to_tables(ev.Catalog(events=[b, a, named])).events["event_id"]
        assert first.tolist() == [swapped[1], "smi:local/event/1", swapped[0]]
        doubled = T.to_tables(ev.Catalog(events=[a, copy.deepcopy(a)]))
        assert doubled.events["event_id"].tolist() == [first[0], first[0] + "#2"]

    def test_content_digest_golden(self):
        key = T.to_tables(self._anonymous(0)).events["event_id"].iloc[0]
        assert key == "smi:local/seis/tables/event/" + _objects.content_digest(
            self._anonymous(0)
        )
        assert _objects.content_digest(self._anonymous(0)) == "1920a3af841f9cb7"


def _digests(tables) -> list[str]:
    """The 16 hex digits of each event's stream (the digest of its picks)."""
    return [
        int(x).to_bytes(8, "little", signed=True).hex() for x in T.stream_ids(tables)
    ]


def _idless(obj):
    """``obj`` without a resource id (as an object made without one)."""
    obj.resource_id = None
    return obj


class TestDroppedPickArrivals:
    """Arrivals of a pick left out for its time leave with it."""

    def test_objects(self):
        far = UTCDateTime(2500, 1, 1)
        picks = [ev.Pick(time=T0), ev.Pick(time=far)]
        origin = ev.Origin(
            time=T0, arrivals=[ev.Arrival(pick_id=p.resource_id) for p in picks]
        )
        event = ev.Event(picks=picks, origins=[origin])
        with pytest.warns(TimeOutOfRangeWarning):
            t = T.to_tables(event)
        assert t.arrivals["pick_id"].tolist() == [picks[0].resource_id.id]
        for output in ("obspy", "pydantic"):
            back = as_kind(t, output).events[0]
            pick_ids = {p.resource_id.id for p in back.picks}
            named = {a.pick_id.id for o in back.origins for a in o.arrivals}
            assert named == pick_ids == {picks[0].resource_id.id}

    def test_frames(self):
        picks = pd.DataFrame(
            {
                "event_id": "a",
                "resource_id": ["p1", "p2"],
                "time": np.array(["2024-01-01", "2500-01-01"], dtype="datetime64[us]"),
            }
        )
        origins = pd.DataFrame({"event_id": ["a"], "resource_id": ["o"], "time": 0.0})
        arrivals = pd.DataFrame(
            {"event_id": "a", "origin_id": "o", "pick_id": ["p1", "p2"]}
        )
        frames = {"picks": picks, "origins": origins, "arrivals": arrivals}
        with pytest.warns(TimeOutOfRangeWarning):
            t = T.to_tables(frames)
        assert t.arrivals["pick_id"].tolist() == ["p1"]


class TestRepeatedIdBinding:
    """References to a repeated id bind to the first object, the one the
    tables keep."""

    def test_new_arrival_binds_to_the_first_pick(self):
        pick = ev.Pick(time=T0, waveform_id=_wid("A"))
        twin = copy.copy(pick)  # the same id, another time
        twin.time = T0 + 5
        event = ev.Event(picks=[pick, twin], origins=[ev.Origin(time=T0)])
        with pytest.warns(DuplicateWarning):
            t = T.to_tables(event)
        assert t.picks["time"].tolist() == [pd.Timestamp(T0.ns, unit="ns")]
        out = T.output_results(event, t, _one_origin(t))
        arrival = out.origins[-1].arrivals[0]
        assert arrival.pick_id.get_referred_object() is out.picks[0]

    def test_relinked_reference_binds_to_the_first_origin(self):
        # Both origins get copies (their arrivals get ids); the magnitude's
        # reference to their id is bound to the first copy.
        rid = ev.ResourceIdentifier
        origin = ev.Origin(resource_id=rid("smi:x/o"), time=T0)
        origin.arrivals = [_idless(ev.Arrival(phase="P"))]
        twin = copy.copy(origin)
        twin.arrivals = [_idless(ev.Arrival(phase="S"))]
        twin.time = T0 + 5
        event = ev.Event(
            resource_id=rid("smi:x/e"),
            picks=[ev.Pick(time=T0, waveform_id=_wid("A"))],
            origins=[origin, twin],
            magnitudes=[ev.Magnitude(mag=1.0, origin_id=rid("smi:x/o"))],
        )
        with pytest.warns(DuplicateWarning):
            t = T.to_tables(event)
        out = T.output_results(event, t, _one_origin(t))
        target = out.magnitudes[0].origin_id.get_referred_object()
        assert target is out.origins[0]
        assert target.time == T0


class TestSharedObjects:
    """An id-less object shared by two events: each output event's object
    carries the id its tables gave it."""

    @staticmethod
    def _catalog():
        pick = _idless(ev.Pick(time=T0, waveform_id=_wid("A")))
        origin = ev.Origin(time=T0, latitude=1.0)
        origin.arrivals = [_idless(ev.Arrival(phase="P"))]
        _idless(origin)
        events = [
            ev.Event(resource_id=ev.ResourceIdentifier(f"smi:x/{e}"))
            for e in ("e", "f")
        ]
        for event in events:
            event.picks = [pick]
            event.origins = [origin]
        return ev.Catalog(events=events)

    def test_each_event_carries_its_ids(self):
        # (Only ObsPy objects can lack an id.)
        cat = self._catalog()
        t = T.to_tables(cat)
        assert t.picks["resource_id"].tolist() == ["smi:x/e/pick/0", "smi:x/f/pick/0"]
        out = T.output_results(cat, t, _one_origin(t))
        assert out is not cat
        assert [p.resource_id for e in cat.events for p in e.picks] == [None, None]
        for event in out.events:
            eid = event.resource_id.id
            rows = {
                name: df.loc[df["event_id"] == eid, "resource_id"].tolist()
                for name, df in (("picks", t.picks), ("arrivals", t.arrivals))
            }
            assert [p.resource_id.id for p in event.picks] == rows["picks"]
            assert event.origins[0].resource_id.id == f"{eid}/origin/0"
            arrivals = [a.resource_id.id for o in event.origins for a in o.arrivals]
            assert arrivals[:1] == rows["arrivals"][:1]
            # The new arrival names the event's own pick.
            assert event.origins[-1].arrivals[0].pick_id.id == rows["picks"][0]
        assert len({id(e.picks[0]) for e in out.events}) == 2


class TestNeedOrigin:
    """``need_origin=False``: an unreadable reference origin leaves only
    itself (and its arrivals) out, not the event."""

    @staticmethod
    def _event():
        far = UTCDateTime(1500, 1, 1)
        pick = ev.Pick(time=T0)
        origin = ev.Origin(time=far, arrivals=[ev.Arrival(pick_id=pick.resource_id)])
        return ev.Event(
            picks=[pick], origins=[origin], preferred_origin_id=origin.resource_id
        )

    def test_default_skips_the_event(self):
        with pytest.warns(EventSkippedWarning):
            t = T.to_tables(self._event())
        assert len(t.events) == 0

    def test_objects(self):
        event = self._event()
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            with pytest.warns(
                TimeOutOfRangeWarning,
                match=re.escape(event.origins[0].resource_id.id),
            ):
                t = T.to_tables(event, need_origin=False)
        assert len(t.events) == len(t.picks) == 1
        assert len(t.origins) == len(t.arrivals) == 0
        assert t.events["preferred_origin_id"].tolist() == [""]
        back = T.to_obspy(t).events[0]
        assert back.preferred_origin_id is None and len(back.picks) == 1

    def test_frames(self):
        origins = pd.DataFrame(
            {
                "event_id": ["a", "b"],
                "resource_id": ["oa", "ob"],
                "time": np.array(["2024-01-01", "1500-01-01"], dtype="datetime64[us]"),
            }
        )
        arrivals = pd.DataFrame(
            {"event_id": ["b"], "origin_id": ["ob"], "pick_id": "p"}
        )
        picks = pd.DataFrame({"event_id": ["b"], "resource_id": ["p"], "time": 0.0})
        frames = {"origins": origins, "arrivals": arrivals, "picks": picks}
        with pytest.warns(EventSkippedWarning):
            assert T.to_tables(frames).events["event_id"].tolist() == ["a"]
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            with pytest.warns(TimeOutOfRangeWarning, match=r"origins ob"):
                t = T.to_tables(frames, need_origin=False)
        assert t.events["event_id"].tolist() == ["a", "b"]
        assert t.origins["resource_id"].tolist() == ["oa"]
        assert len(t.arrivals) == 0 and len(t.picks) == 1


def _notes(*event_ids) -> dict:
    """Results that add a comment to each of the events."""
    return {
        "events": pd.DataFrame(
            {"event_id": list(event_ids), "comments": [("note",)] * len(event_ids)}
        )
    }


class TestReferencesToCopies:
    """References in the output resolve to the output's objects, the first
    of a repeated id, wherever with_ids made copies."""

    def test_unchanged_first_origin_wins(self):
        # Only the second origin is copied (its arrival gets an id); the
        # magnitude, which resolved to it, binds to the first, unchanged.
        rid = ev.ResourceIdentifier
        first = ev.Origin(resource_id=rid("smi:r1/o"), time=T0)
        second = ev.Origin(resource_id=rid("smi:r1/o"), time=T0 + 5)
        second.arrivals = [_idless(ev.Arrival(phase="P"))]
        magnitude = ev.Magnitude(mag=1.0, origin_id=rid("smi:r1/o"))
        event = ev.Event(
            resource_id=rid("smi:r1/e"),
            origins=[first, second],
            magnitudes=[magnitude],
        )
        assert magnitude.origin_id.get_referred_object() is second
        with pytest.warns(DuplicateWarning):
            t = T.to_tables(event)
        out = T.output_results(event, t, _notes("smi:r1/e"))
        assert out.magnitudes[0].origin_id.get_referred_object() is out.origins[0]
        assert out.origins[0].time == T0
        assert magnitude.origin_id.get_referred_object() is second  # the caller's

    def test_existing_references_follow_copies(self):
        # e and f share an id-less pick and origin; f's amplitude and focal
        # mechanism name (and are bound to) them by f's ids of the tables.
        rid = ev.ResourceIdentifier
        pick = _idless(ev.Pick(time=T0, waveform_id=_wid("A")))
        origin = _idless(ev.Origin(time=T0, latitude=1.0))
        e, f = (ev.Event(resource_id=rid(f"smi:r2/{x}")) for x in "ef")
        for event in (e, f):
            event.picks, event.origins = [pick], [origin]
        pick_id, origin_id = rid("smi:r2/f/pick/0"), rid("smi:r2/f/origin/0")
        pick_id.set_referred_object(pick, warn=False)
        origin_id.set_referred_object(origin, warn=False)
        f.amplitudes = [ev.Amplitude(pick_id=pick_id)]
        f.focal_mechanisms = [ev.FocalMechanism(triggering_origin_id=origin_id)]
        cat = ev.Catalog(events=[e, f])
        t = T.to_tables(cat)
        out = T.output_results(cat, t, _notes("smi:r2/e", "smi:r2/f"))
        g = out.events[1]
        assert g.picks[0].resource_id.id == pick_id.id
        assert g.amplitudes[0].pick_id.get_referred_object() is g.picks[0]
        mechanism = g.focal_mechanisms[0]
        assert mechanism.triggering_origin_id.get_referred_object() is g.origins[0]

    def test_events_without_results_carry_their_ids(self):
        pick = _idless(ev.Pick(time=T0, waveform_id=_wid("A")))
        events = [
            ev.Event(resource_id=ev.ResourceIdentifier(f"smi:r3/{x}"), picks=[pick])
            for x in "ef"
        ]
        cat = ev.Catalog(events=events)
        t = T.to_tables(cat)
        out = T.output_results(cat, t, _notes("smi:r3/e"))
        assert [e.picks[0].resource_id.id for e in out] == [
            "smi:r3/e/pick/0",
            "smi:r3/f/pick/0",
        ]
        back = T.to_tables(out).picks["resource_id"].tolist()
        assert back == t.picks["resource_id"].tolist()


def test_alien_arrival_of_a_dropped_pick_skips_the_event():
    # The arrival names a pick left out for its time and an origin the
    # event does not have: the bad origin reference still skips the event.
    frames = {
        "origins": pd.DataFrame({"event_id": ["e"], "resource_id": ["o"], "time": 0.0}),
        "picks": pd.DataFrame(
            {
                "event_id": ["e"],
                "resource_id": ["p"],
                "time": np.array(["2500-01-01"], dtype="datetime64[us]"),
            }
        ),
        "arrivals": pd.DataFrame(
            {"event_id": ["e"], "origin_id": ["alien"], "pick_id": ["p"]}
        ),
    }
    with pytest.warns(EventSkippedWarning, match="not the event's"):
        t = T.to_tables(frames)
    assert len(t.events) == 0


def test_rebinding_leaves_the_callers_objects():
    # e and f share an id-less pick. f's own amplitude and origin (with an
    # arrival) name f's id of it, bound to it; an amplitude held by both
    # events names it too. The output's f holds copies rebound to its copy
    # of the pick; the caller's objects keep their references.
    rid = ev.ResourceIdentifier
    pick = _idless(ev.Pick(time=T0, waveform_id=_wid("A")))
    e, f = (ev.Event(resource_id=rid(f"smi:r5/{x}")) for x in "ef")
    e.picks = f.picks = [pick]

    def named():
        pick_id = rid("smi:r5/f/pick/0")
        pick_id.set_referred_object(pick, warn=False)
        return pick_id

    amplitude, both = ev.Amplitude(pick_id=named()), ev.Amplitude(pick_id=named())
    arrival = ev.Arrival(pick_id=named(), phase="P")
    origin = ev.Origin(time=T0, arrivals=[arrival])
    f.picks = [pick]
    f.amplitudes, f.origins = [amplitude, both], [origin]
    e.amplitudes = [both]
    cat = ev.Catalog(events=[e, f])
    out = T.output_results(cat, T.to_tables(cat), {})
    g = out.events[1]
    mine = g.picks[0]
    assert mine is not pick and mine.resource_id.id == "smi:r5/f/pick/0"
    held = (g.amplitudes[0], g.origins[0].arrivals[0], g.amplitudes[1])
    for obj in held:
        assert obj.pick_id.get_referred_object() is mine
    # The caller's objects are as they were.
    assert e.picks[0] is pick and f.picks[0] is pick and pick.resource_id is None
    assert f.amplitudes == [amplitude, both] and f.origins == [origin]
    assert origin.arrivals == [arrival] and e.amplitudes == [both]
    for obj in (amplitude, both, arrival):
        assert obj.pick_id.get_referred_object() is pick


def test_a_nested_object_shared_between_events_is_copied():
    # e and f share an id-less pick (so f gets a copy and is relinked) and,
    # through their distinct focal mechanisms, one moment tensor whose
    # reference names their origins' common id, bound to e's origin.
    rid = ev.ResourceIdentifier
    pick = _idless(ev.Pick(time=T0, waveform_id=_wid("A")))
    origins = [ev.Origin(resource_id=rid("smi:r6/o"), time=T0 + i) for i in range(2)]
    derived = rid("smi:r6/o")
    derived.set_referred_object(origins[0], warn=False)
    tensor = ev.MomentTensor(derived_origin_id=derived)
    e, f = (
        ev.Event(
            resource_id=rid(f"smi:r6/{x}"),
            picks=[pick],
            origins=[origin],
            focal_mechanisms=[ev.FocalMechanism(moment_tensor=tensor)],
        )
        for x, origin in zip("ef", origins, strict=True)
    )
    cat = ev.Catalog(events=[e, f])
    # (After the events, which scope their references to themselves.)
    derived.set_referred_object(origins[0], warn=False)
    out = T.output_results(cat, T.to_tables(cat), {})
    g = out.events[1]
    assert tensor.derived_origin_id.get_referred_object() is origins[0]
    mine = g.focal_mechanisms[0].moment_tensor
    assert mine is not tensor
    assert mine.derived_origin_id.get_referred_object() is g.origins[0]
    assert e.focal_mechanisms[0].moment_tensor is tensor
    assert f.focal_mechanisms[0].moment_tensor is tensor


def _random_shared_catalog(rnd):
    """
    Events sharing an id-less pick, each with its own origin (all with one
    id), and focal mechanisms, moment tensors, arrivals and amplitudes made
    for an event (referring to its pick and origin) or shared with an
    earlier event at random; and the ``id()`` of the objects so shared.
    """
    rid = ev.ResourceIdentifier
    pick = _idless(ev.Pick(time=T0, waveform_id=_wid("A")))
    pools = {name: [] for name in ("tensor", "mechanism", "arrival", "amplitude")}
    events, reused, bindings = [], set(), []
    for i in range(rnd.randint(2, 4)):
        origin = ev.Origin(resource_id=rid("smi:h/o"), time=T0 + i)

        def bound(name, obj):
            r = rid(name)
            bindings.append((r, obj))
            return r

        def get(slot, make):
            if pools[slot] and rnd.random() < 0.5:
                obj = rnd.choice(pools[slot])
                reused.add(id(obj))
                return obj
            obj = make()
            pools[slot].append(obj)
            return obj

        pick_id = f"smi:h/{i}/pick/0"  # (the event's id of the shared pick)
        tensor = get(
            "tensor",
            lambda o=origin: ev.MomentTensor(derived_origin_id=bound("smi:h/o", o)),
        )
        mechanism = get(
            "mechanism",
            lambda o=origin, t=tensor: ev.FocalMechanism(
                triggering_origin_id=bound("smi:h/o", o), moment_tensor=t
            ),
        )
        arrival = get("arrival", lambda p=pick_id: ev.Arrival(pick_id=bound(p, pick)))
        origin.arrivals = [arrival]
        amplitude = get(
            "amplitude", lambda p=pick_id: ev.Amplitude(pick_id=bound(p, pick))
        )
        events.append(
            ev.Event(
                resource_id=rid(f"smi:h/{i}"),
                picks=[pick],
                origins=[origin],
                focal_mechanisms=[mechanism],
                amplitudes=[amplitude],
            )
        )
    cat = ev.Catalog(events=events)
    # (After the events, which scope their references to themselves.)
    for r, obj in bindings:
        r.set_referred_object(obj, warn=False)
    return cat, reused


@settings(max_examples=60, deadline=None)
@given(st.randoms(use_true_random=False))
def test_relink_with_random_sharing(rnd):
    """In the output, every event's references to its own ids resolve
    within the event, at any depth, whatever is shared between events; the
    caller's events keep their objects."""
    cat, _ = _random_shared_catalog(rnd)
    t = T.to_tables(cat)
    before = [
        (e.focal_mechanisms[0], e.amplitudes[0], e.origins[0].arrivals[0]) for e in cat
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (ObsPy's "object no longer exists")
        out = T.output_results(cat, t, {})
        for event, old_event, handles in zip(out, cat, before, strict=True):
            lists = {
                "picks": {p.resource_id.id: p for p in event.picks},
                "origins": {o.resource_id.id: o for o in event.origins},
            }
            mechanism = event.focal_mechanisms[0]
            refs = [
                (mechanism.triggering_origin_id, "origins"),
                (mechanism.moment_tensor.derived_origin_id, "origins"),
                (event.origins[0].arrivals[0].pick_id, "picks"),
                (event.amplitudes[0].pick_id, "picks"),
            ]
            for ref, name in refs:
                target = lists[name].get(ref.id)
                if target is not None:  # (an id of the event's own)
                    assert ref.get_referred_object() is target
            # The caller's event keeps its objects.
            now = (
                old_event.focal_mechanisms[0],
                old_event.amplitudes[0],
                old_event.origins[0].arrivals[0],
            )
            assert all(a is b for a, b in zip(handles, now, strict=True))


def test_copies_and_attached_tables_own_their_frames():
    """A copy (``copy()``, ``copy.copy``, `attach()`) holds frames of its
    own: tables replaced from it leave it and the original as they were."""
    t = T.EventTables(picks=pd.DataFrame({"event_id": ["e"], "time": [0.0]}))
    new = T.attach(t, {})
    for other in (t.copy(), new, copy.copy(t)):
        assert vars(other) is not vars(t)
        picks = other.picks
        picks.loc[0, "station"] = "CHANGED"
        changed = other.replace(picks=picks)
        assert changed.picks["station"].tolist() == ["CHANGED"]
        assert other.picks["station"].tolist() == [""]
    assert t.picks["station"].tolist() == [""]


class TestImmutableAndReplace:
    """Event tables cannot be changed; `replace()` gives new ones."""

    def test_nothing_can_be_assigned_or_deleted(self, full_tables):
        t = full_tables.copy()
        with pytest.raises(AttributeError, match=r"tables\.replace\(picks=\.\.\.\)"):
            t.picks = t.picks
        with pytest.raises(AttributeError, match="immutable"):
            t.unread = frozenset()
        with pytest.raises(AttributeError, match="immutable"):
            t.note = "mine"
        with pytest.raises(AttributeError, match="immutable"):
            del t.picks
        # (not even past __setattr__: the table stays a data descriptor,
        # so the frame in __dict__ never shadows the copying read)
        with pytest.raises(AttributeError, match="immutable"):
            object.__setattr__(t, "picks", t.picks)
        assert t.picks is not t.picks
        pd.testing.assert_frame_equal(t.picks, full_tables.picks)

    def test_replace_keeps_the_other_tables_and_unread(self, full):
        t = T.to_tables(full, read_picks=False)
        origins = t.origins
        origins.loc[0, "latitude"] = -89.0
        new = t.replace(origins=origins)
        assert new is not t and isinstance(new, T.EventTables)
        assert new.origins["latitude"].iloc[0] == -89.0
        assert t.origins["latitude"].iloc[0] != -89.0
        assert new.unread == t.unread == frozenset(T.PICK_TABLES)
        for name in T.TABLES:
            if name != "origins":
                pd.testing.assert_frame_equal(getattr(new, name), getattr(t, name))
        assert t.replace().unread == t.unread

    def test_replace_without_tables_changes_nothing(self, full_tables):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            same = full_tables.replace()
        assert same is not full_tables
        for name in T.TABLES:
            pd.testing.assert_frame_equal(
                getattr(same, name), getattr(full_tables, name)
            )

    def test_replace_checks_the_links_of_the_kept_tables(self, full_tables):
        """Kept tables follow the new ones: an event whose arrivals lost
        their origin leaves every table, and ``preferred`` follows the
        events table; the original stays as it was."""
        t = full_tables
        gone = t.origins["resource_id"].iloc[0]  # event 0's, with arrivals
        event = t.origins["event_id"].iloc[0]
        with pytest.warns(EventSkippedWarning, match="not the event's"):
            new = t.replace(origins=t.origins.iloc[1:])
        for name in T.TABLES:
            assert event not in set(getattr(new, name)["event_id"])
            kept = getattr(t, name)
            kept = kept[kept["event_id"] != event].reset_index(drop=True)
            pd.testing.assert_frame_equal(getattr(new, name), kept)
        assert gone in set(t.origins["resource_id"])
        # another preferred origin
        events = t.events
        other = t.origins["resource_id"].iloc[1]
        events.loc[0, "preferred_origin_id"] = other
        moved = t.replace(events=events)
        flags = moved.origins.set_index("resource_id")["preferred"]
        assert flags[other] and not flags[gone]
        assert t.origins.set_index("resource_id")["preferred"][gone]

    def test_replace_normalizes_the_new_tables(self, full_tables):
        t = full_tables
        picks = t.picks.drop(columns=["onset"]).assign(mine=1)
        picks["polarity"] = picks["polarity"].astype(object)
        new_event = picks.iloc[:1].assign(event_id="smi:local/new", resource_id="")
        new = t.replace(picks=pd.concat([picks, new_event], ignore_index=True))
        assert list(new.picks.columns) == list(t.picks.columns)
        assert (new.picks["onset"] == "").all()
        assert new.picks.dtypes.equals(t.picks.dtypes)
        # an event only the new rows name is added, and the row gets an id
        assert new.events["event_id"].iloc[-1] == "smi:local/new"
        assert len(new.events) == len(t.events) + 1
        assert new.picks["resource_id"].iloc[-1] != ""

    def test_replace_refuses_what_the_constructor_refuses(self, full_tables):
        t = full_tables
        with pytest.raises(TypeError, match=r"not tables: \['pick'\]"):
            t.replace(pick=t.picks)
        for name, value in (("picks", [1, 2]), ("origins", None), ("events", [])):
            with pytest.raises(TypeError, match=f"{name}: must be a DataFrame"):
                t.replace(**{name: value})
        with pytest.raises(ValueError, match="polarity"):
            t.replace(picks=t.picks.assign(polarity="sideways"))
        with pytest.raises(ValueError, match="without an event_id"):
            t.replace(picks=t.picks.assign(event_id=""))

    def test_a_missing_table_is_a_missing_attribute(self):
        """(An instance without its frames, such as a pickle of another
        layout or a construction that failed part way.)"""
        bare = T.EventTables.__new__(T.EventTables)
        assert not hasattr(bare, "picks")
        assert getattr(bare, "picks", None) is None
        with pytest.raises(AttributeError, match="no attribute 'picks'") as info:
            bare.picks  # noqa: B018
        assert info.value.name == "picks" and info.value.obj is bare
        assert "picks" in dict(inspect.getmembers(T.EventTables))
        inspect.getmembers(bare)

    def test_pickle_and_deepcopy_give_independent_equal_tables(self, full):
        t = T.to_tables(full, read_picks=False)
        for other in (pickle.loads(pickle.dumps(t)), copy.deepcopy(t)):
            assert type(other) is T.EventTables and other.unread == t.unread
            assert set(vars(other)) == set(vars(t))
            for name in T.TABLES:
                pd.testing.assert_frame_equal(getattr(other, name), getattr(t, name))
            here = vars(other)["origins"]["latitude"].to_numpy()
            there = vars(t)["origins"]["latitude"].to_numpy()
            assert len(here) and not np.shares_memory(here, there)
            with pytest.raises(AttributeError, match="immutable"):
                other.origins = other.origins
            assert other.replace(origins=other.origins.iloc[:0]).origins.empty
            assert len(t.origins) == len(here)


class TestConcatAndSelect:
    """Join the tables of several catalogs, and keep some events."""

    def test_concat_is_the_whole_catalog(self, full, full_tables):
        parts = [ev.Catalog(full.events[:1]), T.to_tables(ev.Catalog(full.events[1:]))]
        both = T.concat_tables(parts)
        assert isinstance(both, T.EventTables)
        assert_tables_equal(both, full_tables)
        assert T.concat_tables([full_tables]).origins is not full_tables.origins
        empty = T.concat_tables([])
        assert all(len(df) == 0 for df in empty.as_dict().values())
        assert_tables_equal(empty, T.EventTables())
        unread = T.to_tables(ev.Catalog(full.events[:1]), read_picks=False)
        assert T.concat_tables([unread, parts[1]]).unread == unread.unread

    def test_concat_keeps_events_without_a_usable_origin(self):
        """An event whose only origin is out of range keeps its pick."""
        event = ev.Event(
            origins=[ev.Origin(time=UTCDateTime(2500, 1, 1))],
            picks=[ev.Pick(time=T0)],
        )
        with pytest.warns(TimeOutOfRangeWarning):
            both = T.concat_tables([ev.Catalog([event])])
        assert len(both.events) == 1 and len(both.picks) == 1
        assert both.origins.empty

    def test_concat_refuses_repeated_events(self, full):
        with pytest.raises(ValueError, match=r"1 event id.* more than one input: smi"):
            T.concat_tables([ev.Catalog(full.events[:2]), ev.Catalog(full.events[1:])])

    def test_select_is_the_sub_catalog(self, full, full_tables):
        ids = full_tables.events["event_id"]
        # The tables' order, whatever the order of the ids; repeats once.
        some = full_tables.select([ids[2], ids[0], ids[2]])
        assert_tables_equal(
            some, T.to_tables(ev.Catalog([full.events[0], full.events[2]]))
        )
        assert_tables_equal(
            full_tables.select(ids[1]), T.to_tables(ev.Catalog(full.events[1:2]))
        )
        assert_tables_equal(full_tables.select(ids), full_tables)
        assert len(full_tables.select([]).events) == 0
        assert len(full_tables.events) == len(full.events)
        with pytest.raises(
            ValueError, match=r"1 event id.* not events of the tables: x"
        ):
            full_tables.select([ids[0], "x"])
        with pytest.raises(ValueError, match=r"6 event id.*: a, b, c, d, e \.\.\."):
            full_tables.select(list("abcdef"))
        unread = T.to_tables(full, read_picks=False)
        assert unread.select(ids[:1]).unread == unread.unread
