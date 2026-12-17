//! The QuakeML 1.2 basic event description (BED) as ObsPy 1.5.2 reads and
//! writes it: every class ObsPy builds, its attributes, the element (or
//! attribute) each is read from, how its text is converted, and the order
//! and rules of ObsPy's writer (``obspy.io.quakeml.core.Unpickler`` and
//! ``Pickler``).
//!
//! Fields are listed in the order ObsPy's writer writes them. A
//! [`Kind::Value`] field (``<time><value>...</value><uncertainty>...``)
//! fills two columns: the value and its ``<attr>_errors`` (a
//! ``QuantityError``).

/// The classes, as indices of [`CLASSES`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Cls {
    /// ``QuantityError`` of a float or time value.
    Error,
    /// ``QuantityError`` of an integer value (``CompositeTime``): its
    /// uncertainties are integers.
    IntError,
    CreationInfo,
    Comment,
    WaveformStreamId,
    EventDescription,
    CompositeTime,
    OriginQuality,
    ConfidenceEllipsoid,
    OriginUncertainty,
    Arrival,
    Origin,
    StationMagnitudeContribution,
    Magnitude,
    StationMagnitude,
    Pick,
    TimeWindow,
    Amplitude,
    Axis,
    PrincipalAxes,
    NodalPlane,
    NodalPlanes,
    SourceTimeFunction,
    Tensor,
    DataUsed,
    MomentTensor,
    FocalMechanism,
    Event,
    Catalog,
}

/// The number of classes.
pub const N_CLASSES: usize = 29;

impl Cls {
    /// Every class, children before the classes holding them (the order in
    /// which objects can be built).
    pub const ALL: [Cls; N_CLASSES] = [
        Cls::Error,
        Cls::IntError,
        Cls::CreationInfo,
        Cls::Comment,
        Cls::WaveformStreamId,
        Cls::EventDescription,
        Cls::CompositeTime,
        Cls::OriginQuality,
        Cls::ConfidenceEllipsoid,
        Cls::OriginUncertainty,
        Cls::Arrival,
        Cls::Origin,
        Cls::StationMagnitudeContribution,
        Cls::Magnitude,
        Cls::StationMagnitude,
        Cls::Pick,
        Cls::TimeWindow,
        Cls::Amplitude,
        Cls::Axis,
        Cls::PrincipalAxes,
        Cls::NodalPlane,
        Cls::NodalPlanes,
        Cls::SourceTimeFunction,
        Cls::Tensor,
        Cls::DataUsed,
        Cls::MomentTensor,
        Cls::FocalMechanism,
        Cls::Event,
        Cls::Catalog,
    ];

    /// The definition of the class.
    #[must_use]
    pub fn def(self) -> &'static ClassDef {
        &CLASSES[self as usize]
    }

    /// The index of the class in [`Cls::ALL`] and a store's tables.
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }
}

/// How the value of a numeric or time field is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Num {
    /// Python's ``float()``.
    Float,
    /// Python's ``int()``.
    Int,
    /// ObsPy's ``UTCDateTime()``.
    Time,
}

/// Which matching child element a single-object field reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Card {
    /// The first; none if there is none.
    First,
    /// The only one; ObsPy refuses more than one (``NotImplementedError``).
    One,
    /// The first; an empty object if there is none (ObsPy's
    /// ``OriginUncertainty.confidence_ellipsoid`` and the axes of
    /// ``PrincipalAxes``).
    OrEmpty,
}

/// When ObsPy's writer writes a field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Write {
    /// When it is set (not None).
    Set,
    /// Always (an empty element when it is None).
    Always,
    /// When it is truthy (an object with a field set, non-empty text).
    Truthy,
}

/// How a field is read, and what its column holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The element's text (``None`` if empty).
    Text,
    /// The element's text, ``""`` if missing or empty (ObsPy's ``or ''``).
    TextOrEmpty,
    /// A resource id: the element's text.
    Rid,
    /// A resource id, ``""`` if missing or empty.
    RidOrEmpty,
    /// The element's text converted (a warning and None if it cannot be).
    Number(Num),
    /// ``Amplitude.snr``: read as text, converted by ObsPy's setter with
    /// ``float()``, which raises if it cannot.
    SetterFloat,
    /// ``"true"``/``"1"`` or ``"false"``/``"0"`` (any case), else None.
    Bool,
    /// One of an enumeration's values (any case), else None with a
    /// warning.
    Enum(Enumeration),
    /// ``Event.event_type``: an enumeration whose bad values drop the
    /// event.
    EventType,
    /// ``<tag><value>...</value>`` and its errors (two columns).
    Value(Num),
    /// One child object.
    Child(Cls, Card),
    /// Every matching child, in document order.
    List(Cls),
    /// The first ``waveformID`` (a ``WaveformStreamID``).
    WaveformId,
    /// Every ``waveformID``.
    WaveformIds,
    /// The ``publicID`` attribute (``resource_id``).
    PublicId,
    /// The ``id`` attribute of a comment (``resource_id``).
    CommentId,
    /// The ``preferredPlane`` attribute: ``int()`` of it, None if it
    /// cannot be converted (no warning).
    PreferredPlane,
    /// A code attribute of a ``WaveformStreamID`` (``""`` if missing for
    /// the network and station, None for the location and channel).
    CodeAttr { or_empty: bool },
    /// The text of the ``waveformID`` element itself (its resource URI).
    OwnText,
}

/// One attribute of a class.
#[derive(Debug, Clone, Copy)]
pub struct Field {
    /// ObsPy's attribute name.
    pub attr: &'static str,
    /// The element (or attribute) name in QuakeML.
    pub tag: &'static str,
    pub kind: Kind,
    pub write: Write,
}

/// A class of ObsPy's event objects.
#[derive(Debug)]
pub struct ClassDef {
    /// ObsPy's class name.
    pub name: &'static str,
    pub fields: &'static [Field],
    /// Whether ObsPy's reader gives its objects ``extra``.
    pub extra: bool,
    /// Whether the writer leaves the element out when it has no child
    /// elements.
    pub skip_empty: bool,
}

impl ClassDef {
    /// The number of columns of the class's table.
    #[must_use]
    pub fn n_columns(&self) -> usize {
        self.fields
            .iter()
            .map(|f| 1 + usize::from(matches!(f.kind, Kind::Value(_))))
            .sum()
    }
}

/// An enumeration of QuakeML (ObsPy's ``obspy.core.event.header``).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Enumeration {
    /// ObsPy's name of it.
    pub name: &'static str,
    pub values: &'static [&'static str],
}

impl Enumeration {
    /// ObsPy's ``Enum(value)``: the value whose lower case is
    /// ``value.lower()``, else None.
    #[must_use]
    pub fn lookup(&self, value: &str) -> Option<&'static str> {
        let lower = value.to_lowercase();
        self.values
            .iter()
            .find(|v| v.to_lowercase() == lower)
            .copied()
    }
}

macro_rules! enumeration {
    ($name:ident, $($v:literal),+ $(,)?) => {
        /// The enumeration of ObsPy's name.
        #[allow(non_upper_case_globals)]
        pub const $name: Enumeration = Enumeration {
            name: stringify!($name),
            values: &[$($v),+],
        };
    };
}

enumeration!(
    AmplitudeCategory,
    "point",
    "mean",
    "duration",
    "period",
    "integral",
    "other"
);
enumeration!(
    AmplitudeUnit,
    "m",
    "s",
    "m/s",
    "m/(s*s)",
    "m*s",
    "dimensionless",
    "other"
);
enumeration!(
    DataUsedWaveType,
    "P waves",
    "body waves",
    "surface waves",
    "mantle waves",
    "combined",
    "unknown"
);
enumeration!(EvaluationMode, "manual", "automatic");
enumeration!(
    EvaluationStatus,
    "preliminary",
    "confirmed",
    "reviewed",
    "final",
    "rejected"
);
enumeration!(
    EventDescriptionType,
    "felt report",
    "Flinn-Engdahl region",
    "local time",
    "tectonic summary",
    "nearest cities",
    "earthquake name",
    "region name"
);
enumeration!(
    EventType,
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
    "volcanic eruption"
);
enumeration!(EventTypeCertainty, "known", "suspected");
enumeration!(MTInversionType, "general", "zero trace", "double couple");
enumeration!(MomentTensorCategory, "teleseismic", "regional");
enumeration!(
    OriginDepthType,
    "from location",
    "from moment tensor inversion",
    "from modeling of broad-band P waveforms",
    "constrained by depth phases",
    "constrained by direct phases",
    "constrained by depth and direct phases",
    "operator assigned",
    "other"
);
enumeration!(
    OriginType,
    "hypocenter",
    "centroid",
    "amplitude",
    "macroseismic",
    "rupture start",
    "rupture end"
);
enumeration!(
    OriginUncertaintyDescription,
    "horizontal uncertainty",
    "uncertainty ellipse",
    "confidence ellipsoid"
);
enumeration!(PickOnset, "emergent", "impulsive", "questionable");
enumeration!(PickPolarity, "positive", "negative", "undecidable");
enumeration!(
    SourceTimeFunctionType,
    "box car",
    "triangle",
    "trapezoid",
    "unknown"
);

/// ObsPy's ``EventType`` maps the exact text ``other`` to this value.
pub const EVENT_TYPE_OTHER: (&str, &str) = ("other", "other event");

const fn f(attr: &'static str, tag: &'static str, kind: Kind) -> Field {
    Field {
        attr,
        tag,
        kind,
        write: Write::Set,
    }
}

const fn always(attr: &'static str, tag: &'static str, kind: Kind) -> Field {
    Field {
        attr,
        tag,
        kind,
        write: Write::Always,
    }
}

const fn truthy(attr: &'static str, tag: &'static str, kind: Kind) -> Field {
    Field {
        attr,
        tag,
        kind,
        write: Write::Truthy,
    }
}

const FLOAT: Kind = Kind::Number(Num::Float);
const INT: Kind = Kind::Number(Num::Int);
const TIME: Kind = Kind::Number(Num::Time);
const VALUE: Kind = Kind::Value(Num::Float);
const PUBLIC_ID: Field = f("resource_id", "publicID", Kind::PublicId);
const COMMENTS: Field = f("comments", "comment", Kind::List(Cls::Comment));
const CREATION_INFO: Field = f(
    "creation_info",
    "creationInfo",
    Kind::Child(Cls::CreationInfo, Card::One),
);
const EVALUATION_MODE: Field = f(
    "evaluation_mode",
    "evaluationMode",
    Kind::Enum(EvaluationMode),
);
const EVALUATION_STATUS: Field = f(
    "evaluation_status",
    "evaluationStatus",
    Kind::Enum(EvaluationStatus),
);

const fn class(
    name: &'static str,
    fields: &'static [Field],
    extra: bool,
    skip_empty: bool,
) -> ClassDef {
    ClassDef {
        name,
        fields,
        extra,
        skip_empty,
    }
}

/// The classes, indexed by [`Cls`].
pub static CLASSES: [ClassDef; N_CLASSES] = [
    class(
        "QuantityError",
        &[
            f("uncertainty", "uncertainty", FLOAT),
            f("lower_uncertainty", "lowerUncertainty", FLOAT),
            f("upper_uncertainty", "upperUncertainty", FLOAT),
            f("confidence_level", "confidenceLevel", FLOAT),
        ],
        true,
        false,
    ),
    class(
        "QuantityError",
        &[
            f("uncertainty", "uncertainty", INT),
            f("lower_uncertainty", "lowerUncertainty", INT),
            f("upper_uncertainty", "upperUncertainty", INT),
            f("confidence_level", "confidenceLevel", FLOAT),
        ],
        true,
        false,
    ),
    class(
        "CreationInfo",
        &[
            f("agency_id", "agencyID", Kind::Text),
            f("agency_uri", "agencyURI", Kind::Rid),
            f("author", "author", Kind::Text),
            f("author_uri", "authorURI", Kind::Rid),
            f("creation_time", "creationTime", TIME),
            f("version", "version", Kind::Text),
        ],
        true,
        true,
    ),
    class(
        "Comment",
        &[
            f("resource_id", "id", Kind::CommentId),
            always("text", "text", Kind::Text),
            CREATION_INFO,
        ],
        true,
        false,
    ),
    class(
        "WaveformStreamID",
        &[
            f(
                "network_code",
                "networkCode",
                Kind::CodeAttr { or_empty: true },
            ),
            f(
                "station_code",
                "stationCode",
                Kind::CodeAttr { or_empty: true },
            ),
            f(
                "location_code",
                "locationCode",
                Kind::CodeAttr { or_empty: false },
            ),
            f(
                "channel_code",
                "channelCode",
                Kind::CodeAttr { or_empty: false },
            ),
            f("resource_uri", "", Kind::OwnText),
        ],
        false,
        false,
    ),
    class(
        "EventDescription",
        &[
            f("text", "text", Kind::Text),
            f("type", "type", Kind::Enum(EventDescriptionType)),
        ],
        true,
        false,
    ),
    class(
        "CompositeTime",
        &[
            f("year", "year", Kind::Value(Num::Int)),
            f("month", "month", Kind::Value(Num::Int)),
            f("day", "day", Kind::Value(Num::Int)),
            f("hour", "hour", Kind::Value(Num::Int)),
            f("minute", "minute", Kind::Value(Num::Int)),
            f("second", "second", VALUE),
        ],
        true,
        true,
    ),
    class(
        "OriginQuality",
        &[
            f("associated_phase_count", "associatedPhaseCount", INT),
            f("used_phase_count", "usedPhaseCount", INT),
            f("associated_station_count", "associatedStationCount", INT),
            f("used_station_count", "usedStationCount", INT),
            f("depth_phase_count", "depthPhaseCount", INT),
            f("standard_error", "standardError", FLOAT),
            f("azimuthal_gap", "azimuthalGap", FLOAT),
            f("secondary_azimuthal_gap", "secondaryAzimuthalGap", FLOAT),
            f("ground_truth_level", "groundTruthLevel", Kind::Text),
            f("minimum_distance", "minimumDistance", FLOAT),
            f("maximum_distance", "maximumDistance", FLOAT),
            f("median_distance", "medianDistance", FLOAT),
        ],
        true,
        true,
    ),
    class(
        "ConfidenceEllipsoid",
        &[
            f("semi_major_axis_length", "semiMajorAxisLength", FLOAT),
            f("semi_minor_axis_length", "semiMinorAxisLength", FLOAT),
            f(
                "semi_intermediate_axis_length",
                "semiIntermediateAxisLength",
                FLOAT,
            ),
            f("major_axis_plunge", "majorAxisPlunge", FLOAT),
            f("major_axis_azimuth", "majorAxisAzimuth", FLOAT),
            f("major_axis_rotation", "majorAxisRotation", FLOAT),
        ],
        true,
        true,
    ),
    class(
        "OriginUncertainty",
        &[
            f(
                "preferred_description",
                "preferredDescription",
                Kind::Enum(OriginUncertaintyDescription),
            ),
            f("horizontal_uncertainty", "horizontalUncertainty", FLOAT),
            f(
                "min_horizontal_uncertainty",
                "minHorizontalUncertainty",
                FLOAT,
            ),
            f(
                "max_horizontal_uncertainty",
                "maxHorizontalUncertainty",
                FLOAT,
            ),
            f(
                "azimuth_max_horizontal_uncertainty",
                "azimuthMaxHorizontalUncertainty",
                FLOAT,
            ),
            f("confidence_level", "confidenceLevel", FLOAT),
            f(
                "confidence_ellipsoid",
                "confidenceEllipsoid",
                Kind::Child(Cls::ConfidenceEllipsoid, Card::OrEmpty),
            ),
        ],
        true,
        true,
    ),
    class(
        "Arrival",
        &[
            PUBLIC_ID,
            always("pick_id", "pickID", Kind::RidOrEmpty),
            always("phase", "phase", Kind::TextOrEmpty),
            f("time_correction", "timeCorrection", FLOAT),
            f("azimuth", "azimuth", FLOAT),
            f("distance", "distance", FLOAT),
            f("takeoff_angle", "takeoffAngle", VALUE),
            f("time_residual", "timeResidual", FLOAT),
            f(
                "horizontal_slowness_residual",
                "horizontalSlownessResidual",
                FLOAT,
            ),
            f("backazimuth_residual", "backazimuthResidual", FLOAT),
            f("time_weight", "timeWeight", FLOAT),
            f(
                "horizontal_slowness_weight",
                "horizontalSlownessWeight",
                FLOAT,
            ),
            f("backazimuth_weight", "backazimuthWeight", FLOAT),
            f("earth_model_id", "earthModelID", Kind::Rid),
            COMMENTS,
            CREATION_INFO,
        ],
        true,
        false,
    ),
    class(
        "Origin",
        &[
            PUBLIC_ID,
            always("time", "time", Kind::Value(Num::Time)),
            always("latitude", "latitude", VALUE),
            always("longitude", "longitude", VALUE),
            f("depth", "depth", VALUE),
            f("depth_type", "depthType", Kind::Enum(OriginDepthType)),
            f("time_fixed", "timeFixed", Kind::Bool),
            f("epicenter_fixed", "epicenterFixed", Kind::Bool),
            f("reference_system_id", "referenceSystemID", Kind::Rid),
            f("method_id", "methodID", Kind::Rid),
            f("earth_model_id", "earthModelID", Kind::Rid),
            f(
                "composite_times",
                "compositeTime",
                Kind::List(Cls::CompositeTime),
            ),
            truthy(
                "quality",
                "quality",
                Kind::Child(Cls::OriginQuality, Card::One),
            ),
            f("origin_type", "type", Kind::Enum(OriginType)),
            f("region", "region", Kind::Text),
            EVALUATION_MODE,
            EVALUATION_STATUS,
            COMMENTS,
            CREATION_INFO,
            f(
                "origin_uncertainty",
                "originUncertainty",
                Kind::Child(Cls::OriginUncertainty, Card::One),
            ),
            f("arrivals", "arrival", Kind::List(Cls::Arrival)),
        ],
        true,
        false,
    ),
    class(
        "StationMagnitudeContribution",
        &[
            f("station_magnitude_id", "stationMagnitudeID", Kind::Rid),
            f("weight", "weight", FLOAT),
            f("residual", "residual", FLOAT),
        ],
        true,
        false,
    ),
    class(
        "Magnitude",
        &[
            PUBLIC_ID,
            always("mag", "mag", VALUE),
            f("magnitude_type", "type", Kind::Text),
            f("origin_id", "originID", Kind::Rid),
            f("method_id", "methodID", Kind::Rid),
            f("station_count", "stationCount", INT),
            f("azimuthal_gap", "azimuthalGap", FLOAT),
            EVALUATION_MODE,
            EVALUATION_STATUS,
            f(
                "station_magnitude_contributions",
                "stationMagnitudeContribution",
                Kind::List(Cls::StationMagnitudeContribution),
            ),
            COMMENTS,
            CREATION_INFO,
        ],
        true,
        false,
    ),
    class(
        "StationMagnitude",
        &[
            PUBLIC_ID,
            always("origin_id", "originID", Kind::RidOrEmpty),
            always("mag", "mag", VALUE),
            f("station_magnitude_type", "type", Kind::Text),
            f("amplitude_id", "amplitudeID", Kind::Rid),
            f("method_id", "methodID", Kind::Rid),
            f("waveform_id", "waveformID", Kind::WaveformId),
            COMMENTS,
            CREATION_INFO,
        ],
        true,
        false,
    ),
    class(
        "Pick",
        &[
            PUBLIC_ID,
            always("time", "time", Kind::Value(Num::Time)),
            always("waveform_id", "waveformID", Kind::WaveformId),
            f("filter_id", "filterID", Kind::Rid),
            f("method_id", "methodID", Kind::Rid),
            f("horizontal_slowness", "horizontalSlowness", VALUE),
            f("backazimuth", "backazimuth", VALUE),
            f("slowness_method_id", "slownessMethodID", Kind::Rid),
            f("onset", "onset", Kind::Enum(PickOnset)),
            f("phase_hint", "phaseHint", Kind::Text),
            f("polarity", "polarity", Kind::Enum(PickPolarity)),
            EVALUATION_MODE,
            EVALUATION_STATUS,
            COMMENTS,
            CREATION_INFO,
        ],
        true,
        false,
    ),
    class(
        "TimeWindow",
        &[
            f("reference", "reference", TIME),
            f("begin", "begin", FLOAT),
            f("end", "end", FLOAT),
        ],
        true,
        false,
    ),
    class(
        "Amplitude",
        &[
            PUBLIC_ID,
            always("generic_amplitude", "genericAmplitude", VALUE),
            f("type", "type", Kind::Text),
            f("category", "category", Kind::Enum(AmplitudeCategory)),
            f("unit", "unit", Kind::Enum(AmplitudeUnit)),
            f("method_id", "methodID", Kind::Rid),
            f("period", "period", VALUE),
            f("snr", "snr", Kind::SetterFloat),
            f(
                "time_window",
                "timeWindow",
                Kind::Child(Cls::TimeWindow, Card::First),
            ),
            f("pick_id", "pickID", Kind::Rid),
            f("waveform_id", "waveformID", Kind::WaveformId),
            f("filter_id", "filterID", Kind::Rid),
            f("scaling_time", "scalingTime", Kind::Value(Num::Time)),
            f("magnitude_hint", "magnitudeHint", Kind::Text),
            EVALUATION_MODE,
            EVALUATION_STATUS,
            COMMENTS,
            CREATION_INFO,
        ],
        true,
        false,
    ),
    class(
        "Axis",
        &[
            f("azimuth", "azimuth", VALUE),
            f("plunge", "plunge", VALUE),
            f("length", "length", VALUE),
        ],
        true,
        false,
    ),
    class(
        "PrincipalAxes",
        &[
            always("t_axis", "tAxis", Kind::Child(Cls::Axis, Card::OrEmpty)),
            always("p_axis", "pAxis", Kind::Child(Cls::Axis, Card::OrEmpty)),
            truthy("n_axis", "nAxis", Kind::Child(Cls::Axis, Card::OrEmpty)),
        ],
        true,
        false,
    ),
    class(
        "NodalPlane",
        &[
            f("strike", "strike", VALUE),
            f("dip", "dip", VALUE),
            f("rake", "rake", VALUE),
        ],
        true,
        false,
    ),
    class(
        "NodalPlanes",
        &[
            truthy(
                "nodal_plane_1",
                "nodalPlane1",
                Kind::Child(Cls::NodalPlane, Card::First),
            ),
            truthy(
                "nodal_plane_2",
                "nodalPlane2",
                Kind::Child(Cls::NodalPlane, Card::First),
            ),
            truthy("preferred_plane", "preferredPlane", Kind::PreferredPlane),
        ],
        true,
        true,
    ),
    class(
        "SourceTimeFunction",
        &[
            f("type", "type", Kind::Enum(SourceTimeFunctionType)),
            f("duration", "duration", FLOAT),
            f("rise_time", "riseTime", FLOAT),
            f("decay_time", "decayTime", FLOAT),
        ],
        true,
        false,
    ),
    class(
        "Tensor",
        &[
            f("m_rr", "Mrr", VALUE),
            f("m_tt", "Mtt", VALUE),
            f("m_pp", "Mpp", VALUE),
            f("m_rt", "Mrt", VALUE),
            f("m_rp", "Mrp", VALUE),
            f("m_tp", "Mtp", VALUE),
        ],
        true,
        false,
    ),
    class(
        "DataUsed",
        &[
            f("wave_type", "waveType", Kind::Enum(DataUsedWaveType)),
            f("station_count", "stationCount", INT),
            f("component_count", "componentCount", INT),
            f("shortest_period", "shortestPeriod", FLOAT),
            f("longest_period", "longestPeriod", FLOAT),
        ],
        true,
        false,
    ),
    class(
        "MomentTensor",
        &[
            PUBLIC_ID,
            f("derived_origin_id", "derivedOriginID", Kind::Rid),
            f("data_used", "dataUsed", Kind::List(Cls::DataUsed)),
            f("moment_magnitude_id", "momentMagnitudeID", Kind::Rid),
            f("scalar_moment", "scalarMoment", VALUE),
            truthy("tensor", "tensor", Kind::Child(Cls::Tensor, Card::First)),
            f("variance", "variance", FLOAT),
            f("variance_reduction", "varianceReduction", FLOAT),
            f("double_couple", "doubleCouple", FLOAT),
            f("clvd", "clvd", FLOAT),
            f("iso", "iso", FLOAT),
            f("greens_function_id", "greensFunctionID", Kind::Rid),
            f("filter_id", "filterID", Kind::Rid),
            truthy(
                "source_time_function",
                "sourceTimeFunction",
                Kind::Child(Cls::SourceTimeFunction, Card::First),
            ),
            f("method_id", "methodID", Kind::Rid),
            f("category", "category", Kind::Enum(MomentTensorCategory)),
            f(
                "inversion_type",
                "inversionType",
                Kind::Enum(MTInversionType),
            ),
            COMMENTS,
            CREATION_INFO,
        ],
        true,
        false,
    ),
    class(
        "FocalMechanism",
        &[
            PUBLIC_ID,
            f("waveform_id", "waveformID", Kind::WaveformIds),
            f("triggering_origin_id", "triggeringOriginID", Kind::Rid),
            f("azimuthal_gap", "azimuthalGap", FLOAT),
            f("station_polarity_count", "stationPolarityCount", INT),
            f("misfit", "misfit", FLOAT),
            f(
                "station_distribution_ratio",
                "stationDistributionRatio",
                FLOAT,
            ),
            f(
                "nodal_planes",
                "nodalPlanes",
                Kind::Child(Cls::NodalPlanes, Card::First),
            ),
            f(
                "principal_axes",
                "principalAxes",
                Kind::Child(Cls::PrincipalAxes, Card::First),
            ),
            f("method_id", "methodID", Kind::Rid),
            f(
                "moment_tensor",
                "momentTensor",
                Kind::Child(Cls::MomentTensor, Card::First),
            ),
            EVALUATION_MODE,
            EVALUATION_STATUS,
            COMMENTS,
            CREATION_INFO,
        ],
        true,
        false,
    ),
    class(
        "Event",
        &[
            PUBLIC_ID,
            f("preferred_origin_id", "preferredOriginID", Kind::Rid),
            f("preferred_magnitude_id", "preferredMagnitudeID", Kind::Rid),
            f(
                "preferred_focal_mechanism_id",
                "preferredFocalMechanismID",
                Kind::Rid,
            ),
            f("event_type", "type", Kind::EventType),
            f(
                "event_type_certainty",
                "typeCertainty",
                Kind::Enum(EventTypeCertainty),
            ),
            f(
                "event_descriptions",
                "description",
                Kind::List(Cls::EventDescription),
            ),
            COMMENTS,
            CREATION_INFO,
            f("origins", "origin", Kind::List(Cls::Origin)),
            f("magnitudes", "magnitude", Kind::List(Cls::Magnitude)),
            f(
                "station_magnitudes",
                "stationMagnitude",
                Kind::List(Cls::StationMagnitude),
            ),
            f("picks", "pick", Kind::List(Cls::Pick)),
            f("amplitudes", "amplitude", Kind::List(Cls::Amplitude)),
            f(
                "focal_mechanisms",
                "focalMechanism",
                Kind::List(Cls::FocalMechanism),
            ),
        ],
        true,
        false,
    ),
    class(
        "Catalog",
        &[
            PUBLIC_ID,
            truthy("description", "description", Kind::Text),
            COMMENTS,
            CREATION_INFO,
            f("events", "event", Kind::List(Cls::Event)),
        ],
        true,
        false,
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_are_in_build_order() {
        for (i, c) in Cls::ALL.iter().enumerate() {
            assert_eq!(c.index(), i);
            for field in c.def().fields {
                if let Kind::Child(child, _) | Kind::List(child) = field.kind {
                    assert!(
                        child.index() < i,
                        "{} holds {}",
                        c.def().name,
                        child.def().name
                    );
                }
            }
        }
    }

    #[test]
    fn enumerations_ignore_case() {
        assert_eq!(PickOnset.lookup("IMPULSIVE"), Some("impulsive"));
        assert_eq!(
            EventDescriptionType.lookup("flinn-engdahl REGION"),
            Some("Flinn-Engdahl region")
        );
        assert_eq!(PickPolarity.lookup("bad"), None);
        assert_eq!(Cls::Origin.def().n_columns(), 25);
    }

    #[test]
    fn field_makers_set_when_to_write() {
        // (Run here too: the tables above call them at compile time.)
        assert_eq!(f("a", "b", Kind::Text).write, Write::Set);
        assert_eq!(always("a", "b", FLOAT).write, Write::Always);
        assert_eq!(truthy("a", "b", INT).write, Write::Truthy);
        assert!(class("X", &[], true, false).extra);
        assert_eq!(TIME, Kind::Number(Num::Time));
    }
}
