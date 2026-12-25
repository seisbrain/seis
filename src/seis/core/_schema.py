"""
Column schemas of the event tables (`seis.core.tables.EventTables`).

Each table is a mapping of column name to kind, in column order. Names
follow obsplus (``picks_to_df``, ``arrivals_to_df``, ``events_to_df``) where
obsplus has the column, so the tables join directly with obsplus frames.
Every table has ``event_id`` and its own ``resource_id`` (the events table
has ``event_id``, unique, and ``source_id``); link columns are
``origin_id`` and ``pick_id``.

Kinds and missing values ("no value" is NaN):

``str``
    Text, ``""`` when missing (as obsplus). The pandas ``str`` dtype,
    Arrow-backed (``large_string``), which the bindings read without a
    copy.
``float``
    float64, NaN when missing. Counts are floats too, as in obsplus.
``time``
    ``datetime64[ns]``, NaT when missing. Times are UTC; ns precision.
``bool``
    numpy bool, False when missing (the ``preferred`` flags, ``is_new``).
``optional_bool``
    pandas nullable ``boolean`` (``<NA>`` when missing).
``comments``
    object: a tuple of comment texts (empty tuple for none).
``objects``
    object: a tuple of pydantic objects (empty tuple for none), for
    nested structures that no program reads (moment tensors, station
    magnitudes, ...), kept so that the tables lose nothing the pydantic
    schema holds. The tables, and objects built from them, hold their own
    copies.

Units are QuakeML's: depths and elevations in metres, epicentral distances
in degrees, horizontal slowness in s/degree, angles in degrees (takeoff
from the downward vertical, azimuth clockwise from north), uncertainties
in the unit of their value.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import pandas as pd

_CREATION = {
    "creation_time": "time",
    "author": "str",
    "author_uri": "str",
    "agency_id": "str",
    "agency_uri": "str",
    "version": "str",
    "comments": "comments",
}


#: The fields of a ``QuantityError``.
ERROR_FIELDS = (
    "uncertainty",
    "lower_uncertainty",
    "upper_uncertainty",
    "confidence_level",
)


def _errors(prefix: str) -> dict:
    """The four columns of a QuantityError, named ``<prefix>uncertainty`` ..."""
    return {f"{prefix}{name}": "float" for name in ERROR_FIELDS}


#: One row per event. ``event_id`` is unique: an event that repeats the
#: resource id of an earlier one (``cat + cat.copy()``) gets ``<id>#2``,
#: and an event without one ``smi:local/seis/tables/event/<digest>``, from the
#: event's content (`seis.core._objects.content_digest()`), never from
#: its position.
#: ``source_id`` is the event's own resource id (``""`` without one), which
#: may repeat; events built from the tables take it. ``preferred_*_id`` are the source
#: of truth for the preferred objects; the ``preferred`` flags of the other
#: tables mirror them.
#: ``is_new`` is seis's own (`OWN_FIELDS`): whether `seis.detect.associate()` found
#: the event.
EVENT_SCHEMA = MappingProxyType(
    {
        "event_id": "str",
        "source_id": "str",
        "event_type": "str",
        "event_type_certainty": "str",
        "event_description": "str",
        "event_description_type": "str",
        "other_event_descriptions": "objects",
        "station_magnitudes": "objects",
        "preferred_origin_id": "str",
        "preferred_magnitude_id": "str",
        "preferred_focal_mechanism_id": "str",
        "is_new": "bool",
        **_CREATION,
    }
)

# The fields of an origin's OriginQuality (the counts, ints in the
# objects, first), OriginUncertainty and its ConfidenceEllipsoid, in column
# order.
_QUALITY_COUNTS = (
    "associated_phase_count",
    "used_phase_count",
    "associated_station_count",
    "used_station_count",
    "depth_phase_count",
)
_QUALITY_OTHER = (
    "standard_error",
    "azimuthal_gap",
    "secondary_azimuthal_gap",
    "ground_truth_level",
    "minimum_distance",
    "maximum_distance",
    "median_distance",
)
_UNCERTAINTY = (
    "horizontal_uncertainty",
    "min_horizontal_uncertainty",
    "max_horizontal_uncertainty",
    "azimuth_max_horizontal_uncertainty",
    "preferred_description",
    "confidence_level",
)
_ELLIPSOID = (
    "semi_major_axis_length",
    "semi_minor_axis_length",
    "semi_intermediate_axis_length",
    "major_axis_plunge",
    "major_axis_azimuth",
    "major_axis_rotation",
)


def _nested(names) -> dict:
    """The columns of nested origin fields: text or float."""
    text = ("ground_truth_level", "preferred_description")
    return {n: "str" if n in text else "float" for n in names}


#: One row per origin. Errors come from the QuantityErrors (``<x>_uncertainty``,
#: ``<x>_lower_uncertainty``, ``<x>_upper_uncertainty``,
#: ``<x>_confidence_level``), OriginQuality, OriginUncertainty and its
#: ConfidenceEllipsoid. ``cluster``, ``cluster_size``, ``n_dt_p`` and
#: ``n_dt_s`` are seis's own (`OWN_FIELDS`): a relocation's cluster, the
#: number of events in it, and the numbers of P and S differential times
#: used, NaN for other origins.
ORIGIN_SCHEMA = MappingProxyType(
    {
        "event_id": "str",
        "resource_id": "str",
        "preferred": "bool",
        "time": "time",
        "latitude": "float",
        "longitude": "float",
        "depth": "float",
        **_errors("time_"),
        **_errors("latitude_"),
        **_errors("longitude_"),
        **_errors("depth_"),
        "depth_type": "str",
        "time_fixed": "optional_bool",
        "epicenter_fixed": "optional_bool",
        "reference_system_id": "str",
        "method_id": "str",
        "earth_model_id": "str",
        "origin_type": "str",
        "region": "str",
        "evaluation_mode": "str",
        "evaluation_status": "str",
        **_nested(_QUALITY_COUNTS + _QUALITY_OTHER + _UNCERTAINTY + _ELLIPSOID),
        "composite_times": "objects",
        "cluster": "float",
        "cluster_size": "float",
        "n_dt_p": "float",
        "n_dt_s": "float",
        **_CREATION,
    }
)

#: One row per pick (obsplus ``picks_to_df`` names).
PICK_SCHEMA = MappingProxyType(
    {
        "event_id": "str",
        "resource_id": "str",
        "time": "time",
        "network": "str",
        "station": "str",
        "location": "str",
        "channel": "str",
        "waveform_resource_uri": "str",
        "phase_hint": "str",
        "polarity": "str",
        "onset": "str",
        "evaluation_mode": "str",
        "evaluation_status": "str",
        **_errors(""),
        "backazimuth": "float",
        **_errors("backazimuth_"),
        "horizontal_slowness": "float",
        **_errors("horizontal_slowness_"),
        "slowness_method_id": "str",
        "method_id": "str",
        "filter_id": "str",
        **_CREATION,
    }
)

#: One row per arrival (obsplus ``arrivals_to_df`` names), linked to its
#: origin and pick. ``takeoff_azimuth`` is seis's own (`OWN_FIELDS`):
#: the azimuth (degrees clockwise from north) in which the ray leaves the
#: source, where a program traces rays (NonLinLoc in 3D models); QuakeML's
#: ``azimuth`` is the geographic azimuth from the source to the station.
ARRIVAL_SCHEMA = MappingProxyType(
    {
        "event_id": "str",
        "origin_id": "str",
        "resource_id": "str",
        "pick_id": "str",
        "phase": "str",
        "time_correction": "float",
        "azimuth": "float",
        "distance": "float",
        "takeoff_angle": "float",
        **_errors("takeoff_angle_"),
        "takeoff_azimuth": "float",
        "time_residual": "float",
        "horizontal_slowness_residual": "float",
        "backazimuth_residual": "float",
        "time_weight": "float",
        "horizontal_slowness_weight": "float",
        "backazimuth_weight": "float",
        "earth_model_id": "str",
        **_CREATION,
    }
)

#: One row per amplitude (obsplus ``amplitudes_to_df`` names; the time
#: window is ``reference``, ``time_begin`` and ``time_end``).
AMPLITUDE_SCHEMA = MappingProxyType(
    {
        "event_id": "str",
        "resource_id": "str",
        "generic_amplitude": "float",
        **_errors(""),
        "type": "str",
        "category": "str",
        "unit": "str",
        "period": "float",
        **_errors("period_"),
        "snr": "float",
        "reference": "time",
        "time_begin": "float",
        "time_end": "float",
        "scaling_time": "time",
        **_errors("scaling_time_"),
        "pick_id": "str",
        "network": "str",
        "station": "str",
        "location": "str",
        "channel": "str",
        "waveform_resource_uri": "str",
        "magnitude_hint": "str",
        "method_id": "str",
        "filter_id": "str",
        "evaluation_mode": "str",
        "evaluation_status": "str",
        **_CREATION,
    }
)

#: One row per focal mechanism: both nodal planes, the principal axes and
#: the quality attributes. ``quality`` (a grade, "A" best), ``probability``,
#: ``n_acceptable`` (the number of acceptable mechanisms) and ``sp_misfit`` (of
#: the S/P ratios, log10) are seis's own (`OWN_FIELDS`), filled by programs that
#: grade their mechanisms (HASH).
FOCAL_MECHANISM_SCHEMA = MappingProxyType(
    {
        "event_id": "str",
        "resource_id": "str",
        "preferred": "bool",
        "triggering_origin_id": "str",
        "strike_1": "float",
        "dip_1": "float",
        "rake_1": "float",
        "strike_2": "float",
        "dip_2": "float",
        "rake_2": "float",
        "preferred_plane": "float",
        "t_azimuth": "float",
        "t_plunge": "float",
        "t_length": "float",
        "p_azimuth": "float",
        "p_plunge": "float",
        "p_length": "float",
        "n_azimuth": "float",
        "n_plunge": "float",
        "n_length": "float",
        "azimuthal_gap": "float",
        "station_polarity_count": "float",
        "misfit": "float",
        "station_distribution_ratio": "float",
        "quality": "str",
        "probability": "float",
        "n_acceptable": "float",
        "sp_misfit": "float",
        "method_id": "str",
        "evaluation_mode": "str",
        "evaluation_status": "str",
        "moment_tensor": "objects",
        "waveform_ids": "objects",
        **_CREATION,
    }
)

#: One row per (network) magnitude.
MAGNITUDE_SCHEMA = MappingProxyType(
    {
        "event_id": "str",
        "resource_id": "str",
        "preferred": "bool",
        "magnitude": "float",
        **_errors("magnitude_"),
        "magnitude_type": "str",
        "origin_id": "str",
        "method_id": "str",
        "station_count": "float",
        "azimuthal_gap": "float",
        "evaluation_mode": "str",
        "evaluation_status": "str",
        "station_magnitude_contributions": "objects",
        **_CREATION,
    }
)

#: The pydantic class held by each ``objects`` column.
OBJECT_CLASSES = MappingProxyType(
    {
        "other_event_descriptions": "EventDescription",
        "station_magnitudes": "StationMagnitude",
        "composite_times": "CompositeTime",
        "moment_tensor": "MomentTensor",
        "waveform_ids": "WaveformStreamID",
        "station_magnitude_contributions": "StationMagnitudeContribution",
    }
)

#: Fields of the pydantic schema that the tables do not hold (lost
#: only when objects are built from tables): the catalog's own attributes,
#: the ids (rebuilt as ``<parent id>/comment/<i>``) and creation info of
#: comments, and ``WaveformStreamID.seed_string`` (rebuilt from the codes). A test
#: derives this list from a catalog with every field set, so it cannot
#: drift.
UNREPRESENTED = (
    "Catalog.comments",
    "Catalog.creation_info",
    "Catalog.description",
    "Catalog.resource_id",
    "Comment.creation_info",
    "Comment.resource_id",
    "WaveformStreamID.seed_string",
)

#: The QuakeML namespace of seis's own fields: ObsPy objects hold them in
#: ``extra`` under it (QuakeML writes them as elements of this namespace).
NAMESPACE = "https://seisbrain.github.io/seis"

#: The principal-axis columns of the focal mechanisms table, which are
#: also seis's own fields (`OWN_FIELDS`): QuakeML's ``principalAxes``
#: needs the T and P axes, each with azimuth, plunge and length (the
#: eigenvalue, N·m), so an object holds the axes there only when they are
#: complete, and otherwise (such as HASH's double couples, which have no
#: moment) as own fields.
AXIS_FIELDS = tuple(f"{a}_{n}" for a in "tpn" for n in ("azimuth", "plunge", "length"))

#: seis's own fields, which QuakeML lacks or cannot hold, by table (numbers, 1 for
#: True, or text where the schema says ``"str"``): ObsPy objects hold them in
#: ``extra`` (`NAMESPACE`), pydantic objects (which have no ``extra``) as a
#: comment ``"seis:<name>=<value>"`` (`OWN_FIELD_TAG`).
OWN_FIELDS = MappingProxyType(
    {
        "events": ("is_new",),
        "arrivals": ("takeoff_azimuth",),
        "origins": ("cluster", "cluster_size", "n_dt_p", "n_dt_s"),
        "focal_mechanisms": (
            "quality",
            "probability",
            "n_acceptable",
            "sp_misfit",
            *AXIS_FIELDS,
        ),
    }
)

#: The table of the objects of each class that have own fields.
OWN_FIELD_CLASSES = MappingProxyType(
    {
        "Event": "events",
        "Arrival": "arrivals",
        "Origin": "origins",
        "FocalMechanism": "focal_mechanisms",
    }
)

#: The start of the text of a comment that holds one of seis's own fields
#: in a pydantic object.
OWN_FIELD_TAG = "seis:"

#: The schema of each table of `seis.core.tables.EventTables`.
SCHEMAS = MappingProxyType(
    {
        "events": EVENT_SCHEMA,
        "origins": ORIGIN_SCHEMA,
        "picks": PICK_SCHEMA,
        "arrivals": ARRIVAL_SCHEMA,
        "amplitudes": AMPLITUDE_SCHEMA,
        "focal_mechanisms": FOCAL_MECHANISM_SCHEMA,
        "magnitudes": MAGNITUDE_SCHEMA,
    }
)

#: Table names, in the order of `SCHEMAS`.
TABLES = tuple(SCHEMAS)

#: Columns beside its own that a table of events, picks, ... of obsplus or of seis
#: can have: they are left out without a warning. An events table can hold the
#: origins and magnitudes too.
MORE_COLUMNS = MappingProxyType(
    {
        "events": (
            *ORIGIN_SCHEMA,
            "magnitude",
            "magnitude_type",
            # obsplus.events_to_df()
            "duration_magnitude",
            "local_magnitude",
            "moment_magnitude",
            "p_phase_count",
            "p_pick_count",
            "s_phase_count",
            "s_pick_count",
            "station_count",
            "stations",
            "updated",
            "vertical_uncertainty",
            # seis.catalog.decluster()
            "cluster_id",
            "is_mainshock",
            "nearest_neighbor_distance",
            "parent_event_id",
            "rescaled_distance",
            "rescaled_time",
            # seis.catalog.event_planes() and fault_planes()
            "dip",
            "membership",
            "n_events",
            "normal_uncertainty",
            "planarity",
            "plane_fraction",
            "plane_id",
            "strike",
            # seis.catalog.fit_etas() and simulate_etas()
            "background_probability",
            "expected_aftershocks",
            "is_background",
            "n_aftershocks",
            "parent_probability",
            # seis.locate.growclust.io.read_catalog()
            "catalog_depth",
            "catalog_latitude",
            "catalog_longitude",
            "event_number",
            "n_pairs",
            "relocated",
            "rms_p",
            "rms_s",
        ),
        # obsplus.picks_to_df(), arrivals_to_df(), amplitudes_to_df() and
        # magnitudes_to_df()
        "picks": (
            "event_time",
            "seed_id",
            # seis.source.hash.io.read_fpfit_phase() and read_scedc_phase()
            "azimuth",
            "azimuth_uncertainty",
            "epicentral_distance",
            "takeoff_angle",
            "takeoff_angle_uncertainty",
            "weight",
        ),
        "arrivals": (
            "channel",
            "location",
            "network",
            "origin_time",
            "seed_id",
            "station",
        ),
        "amplitudes": ("event_time", "seed_id"),
        "magnitudes": ("event_time", "seed_id"),
    }
)


#: Allowed values of the enumerated text columns: the QuakeML enumerations
#: as obsplus's pydantic schema spells them (a test keeps them equal to its
#: ``Literal`` types; ``""`` is always allowed). Other values raise
#: ``ValueError``, so that objects built without validation stay valid.
ENUMS = MappingProxyType(
    {
        "polarity": (  # PickPolarity
            "positive",
            "negative",
            "undecidable",
        ),
        "onset": (  # PickOnset
            "emergent",
            "impulsive",
            "questionable",
        ),
        "evaluation_mode": (  # EvaluationMode
            "manual",
            "automatic",
        ),
        "evaluation_status": (  # EvaluationStatus
            "preliminary",
            "confirmed",
            "reviewed",
            "final",
            "rejected",
        ),
        "event_type": (  # EventType
            "not existing",
            "not reported",
            "earthquake",
            "anthropogenic event",
            "collapse",
            "cavity collapse",
            "mine collapse",
            "building collapse",
            "explosion",
            "accidental explosion",
            "chemical explosion",
            "controlled explosion",
            "experimental explosion",
            "industrial explosion",
            "mining explosion",
            "quarry blast",
            "road cut",
            "blasting levee",
            "nuclear explosion",
            "induced or triggered event",
            "rock burst",
            "reservoir loading",
            "fluid injection",
            "fluid extraction",
            "crash",
            "plane crash",
            "train crash",
            "boat crash",
            "other event",
            "atmospheric event",
            "sonic boom",
            "sonic blast",
            "acoustic noise",
            "thunder",
            "avalanche",
            "snow avalanche",
            "debris avalanche",
            "hydroacoustic event",
            "ice quake",
            "slide",
            "landslide",
            "rockslide",
            "meteorite",
            "volcanic eruption",
        ),
        "event_type_certainty": (  # EventTypeCertainty
            "known",
            "suspected",
        ),
        "event_description_type": (  # EventDescriptionType
            "felt report",
            "Flinn-Engdahl region",
            "local time",
            "tectonic summary",
            "nearest cities",
            "earthquake name",
            "region name",
        ),
        "origin_type": (  # OriginType
            "hypocenter",
            "centroid",
            "amplitude",
            "macroseismic",
            "rupture start",
            "rupture end",
        ),
        "preferred_description": (  # OriginUncertaintyDescription
            "horizontal uncertainty",
            "uncertainty ellipse",
            "confidence ellipsoid",
        ),
        "depth_type": (  # OriginDepthType
            "from location",
            "from moment tensor inversion",
            "from modeling of broad-band P waveforms",
            "constrained by depth phases",
            "constrained by direct phases",
            "constrained by depth and direct phases",
            "operator assigned",
            "other",
        ),
        "category": (  # AmplitudeCategory
            "point",
            "mean",
            "duration",
            "period",
            "integral",
            "other",
        ),
        "unit": (  # AmplitudeUnit
            "m",
            "s",
            "m/s",
            "m/(s*s)",
            "m*s",
            "dimensionless",
            "other",
        ),
    }
)


def empty_table(name: str) -> pd.DataFrame:
    """An empty table with the columns and dtypes of schema ``name``."""
    schema = SCHEMAS[name]
    return pd.DataFrame({c: _empty_column(kind) for c, kind in schema.items()})


def _empty_column(kind: str):
    if kind == "str":
        return pd.Series([], dtype=str)
    if kind == "time":
        return np.array([], dtype="datetime64[ns]")
    if kind == "bool":
        return np.array([], dtype=bool)
    if kind == "optional_bool":
        return pd.array([], dtype="boolean")
    if kind in ("comments", "objects"):
        return np.array([], dtype=object)
    return np.array([], dtype=np.float64)


__all__ = [
    "AMPLITUDE_SCHEMA",
    "ARRIVAL_SCHEMA",
    "AXIS_FIELDS",
    "ENUMS",
    "EVENT_SCHEMA",
    "FOCAL_MECHANISM_SCHEMA",
    "MAGNITUDE_SCHEMA",
    "MORE_COLUMNS",
    "NAMESPACE",
    "OBJECT_CLASSES",
    "ORIGIN_SCHEMA",
    "OWN_FIELDS",
    "OWN_FIELD_CLASSES",
    "OWN_FIELD_TAG",
    "PICK_SCHEMA",
    "SCHEMAS",
    "TABLES",
    "UNREPRESENTED",
    "empty_table",
]


class EventsAndPicks(NamedTuple):
    """What a file of events and their picks holds, as written."""

    #: A row for each event.
    events: pd.DataFrame
    #: A row for each pick, which names its event.
    picks: pd.DataFrame
