//! What the reader keeps of a StationXML document: the network, station
//! and channel epochs with the attributes seis needs, every response as
//! ObsPy's reader would hold it, and where the networks, stations and
//! channels are (so that some of them can be written).

use std::ops::Range;

use seis_response::model::C;

/// A network.
#[derive(Debug, Clone, PartialEq)]
pub struct Network {
    /// The code (``code`` attribute, stripped).
    pub code: String,
    /// ``startDate`` (nanoseconds since 1970, as ``UTCDateTime._ns``).
    pub start: Option<i128>,
    /// ``endDate``.
    pub end: Option<i128>,
    /// Its byte range.
    pub element: Range<usize>,
    /// Its stations (indices into [`Document::stations`]).
    pub stations: Range<usize>,
}

/// A station.
#[derive(Debug, Clone, PartialEq)]
pub struct Station {
    /// The code (stripped).
    pub code: String,
    /// ``startDate``.
    pub start: Option<i128>,
    /// ``endDate``.
    pub end: Option<i128>,
    /// ``Latitude``.
    pub latitude: f64,
    /// ``Longitude``.
    pub longitude: f64,
    /// ``Elevation``.
    pub elevation: f64,
    /// ``Site/Name`` as ObsPy reads it (``None``: no name element).
    pub site_name: Option<String>,
    /// Its byte range.
    pub element: Range<usize>,
    /// The network it belongs to.
    pub network: usize,
    /// Its channels (indices into [`Document::channels`]).
    pub channels: Range<usize>,
    /// The byte ranges of its ``Channel`` children (read or not).
    pub children: Vec<Range<usize>>,
    /// For each ``Channel`` child in order, the index of the channel read
    /// from it, or `None` (an empty channel, or one ObsPy drops).
    pub child_channels: Vec<Option<usize>>,
}

/// A channel epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct Channel {
    /// The channel code (stripped).
    pub code: String,
    /// The location code (stripped).
    pub location: String,
    /// ``startDate``.
    pub start: Option<i128>,
    /// ``endDate``.
    pub end: Option<i128>,
    /// ``Latitude``.
    pub latitude: f64,
    /// ``Longitude``.
    pub longitude: f64,
    /// ``Elevation``.
    pub elevation: f64,
    /// ``Depth``.
    pub depth: f64,
    /// ``Azimuth`` (NaN: none).
    pub azimuth: f64,
    /// ``Dip`` (NaN: none).
    pub dip: f64,
    /// ``SampleRate`` (NaN: none).
    pub sample_rate: f64,
    /// The station it belongs to.
    pub station: usize,
    /// Its response (index into [`Document::responses`]), if it has one.
    pub response: Option<usize>,
}

/// A channel ObsPy drops with a warning (its coordinates are incomplete).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dropped {
    /// The ``locationCode`` attribute as written (not stripped).
    pub location: Option<String>,
    /// The ``code`` attribute as written.
    pub code: Option<String>,
    /// The station's ``code`` attribute as written.
    pub station_code: Option<String>,
}

/// The instrument sensitivity of a response, as ObsPy reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct Sensitivity {
    /// ``Value`` (``None``: missing or not a number).
    pub value: Option<f64>,
    /// ``Frequency``.
    pub frequency: Option<f64>,
    /// ``InputUnits/Name``.
    pub input_units: Option<String>,
    /// ``OutputUnits/Name``.
    pub output_units: Option<String>,
}

/// The decimation of a stage, as ObsPy reads it (each `None` when missing).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Decimation {
    /// ``InputSampleRate``.
    pub input_rate: Option<f64>,
    /// ``Factor``.
    pub factor: Option<i64>,
    /// ``Offset``.
    pub offset: Option<i64>,
    /// ``Delay``.
    pub delay: Option<f64>,
    /// ``Correction``.
    pub correction: Option<f64>,
}

impl Decimation {
    /// Whether every value is given.
    #[must_use]
    pub fn complete(&self) -> bool {
        self.input_rate.is_some()
            && self.factor.is_some()
            && self.offset.is_some()
            && self.delay.is_some()
            && self.correction.is_some()
    }

    /// Whether no value is given.
    #[must_use]
    pub fn absent(&self) -> bool {
        *self == Self::default()
    }
}

/// The filter of a stage, as ObsPy reads it.
#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    /// A gain-only stage (ObsPy's ``ResponseStage``).
    Gain,
    /// ``PolesZeros``.
    PolesZeros {
        /// ``PzTransferFunctionType`` (one of ObsPy's three).
        transfer: String,
        /// ``NormalizationFactor``.
        normalization_factor: f64,
        /// ``NormalizationFrequency``.
        normalization_frequency: f64,
        /// The zeros.
        zeros: Vec<C>,
        /// The poles.
        poles: Vec<C>,
    },
    /// ``Coefficients``.
    Coefficients {
        /// ``CfTransferFunctionType`` (one of ObsPy's three).
        transfer: String,
        /// ``Numerator`` values.
        numerator: Vec<f64>,
        /// ``Denominator`` values.
        denominator: Vec<f64>,
    },
    /// ``ResponseList``.
    List {
        /// Frequencies.
        frequency: Vec<f64>,
        /// Amplitudes.
        amplitude: Vec<f64>,
        /// Phases (degrees).
        phase: Vec<f64>,
    },
    /// ``FIR``.
    Fir {
        /// ``Symmetry`` as written (``None``: missing).
        symmetry: Option<String>,
        /// ``NumeratorCoefficient`` values.
        coefficients: Vec<f64>,
    },
    /// ``Polynomial``.
    Polynomial {
        /// ``Coefficient`` values.
        coefficients: Vec<f64>,
    },
}

/// A response stage, as ObsPy reads it (units after ObsPy's
/// ``Response._attempt_to_fix_units``).
#[derive(Debug, Clone, PartialEq)]
pub struct Stage {
    /// The ``number`` attribute.
    pub number: i64,
    /// ``StageGain/Value``.
    pub gain: Option<f64>,
    /// ``StageGain/Frequency``.
    pub gain_frequency: Option<f64>,
    /// ``Decimation``.
    pub decimation: Decimation,
    /// Input units.
    pub input_units: Option<String>,
    /// Output units.
    pub output_units: Option<String>,
    /// The filter.
    pub filter: Filter,
}

/// A channel's response, as ObsPy reads it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Response {
    /// ``InstrumentSensitivity``.
    pub sensitivity: Option<Sensitivity>,
    /// The coefficients of ``InstrumentPolynomial`` (empty: none).
    pub polynomial: Vec<f64>,
    /// The units of its input and of its output.
    pub polynomial_units: [Option<String>; 2],
    /// The stages, in document order (stages without child nodes are
    /// skipped, as ObsPy does).
    pub stages: Vec<Stage>,
}

impl Response {
    /// Whether the file says nothing in it (``<Response/>``).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty() && self.polynomial.is_empty() && self.sensitivity.is_none()
    }
}

/// A parsed StationXML document.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Document {
    /// The networks, in document order.
    pub networks: Vec<Network>,
    /// The stations of all networks, in document order.
    pub stations: Vec<Station>,
    /// The channels of all stations, in document order.
    pub channels: Vec<Channel>,
    /// The responses of the channels.
    pub responses: Vec<Response>,
    /// Channels ObsPy drops with a warning, in document order.
    pub dropped: Vec<Dropped>,
    /// The dates that the format does not allow, which are read as none: the
    /// attribute, its text and the code of what has it.
    pub noted: Vec<(String, String, String)>,
}

impl Document {
    /// The SEED id of channel `c`.
    #[must_use]
    pub fn seed_id(&self, c: &Channel) -> String {
        let station = &self.stations[c.station];
        let network = &self.networks[station.network].code;
        format!("{network}.{}.{}.{}", station.code, c.location, c.code)
    }
}
