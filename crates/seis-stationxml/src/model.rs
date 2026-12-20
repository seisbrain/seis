//! What the reader keeps of a StationXML document: the network, station
//! and channel epochs with the attributes seis needs, every response as
//! ObsPy's reader would hold it, and the byte ranges of every element (so
//! that the rest can be read later by ObsPy's own reader).

use std::ops::Range;

use seis_response::model::C;

use crate::time::Time;

/// Where an element is in the document.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Place {
    /// The whole element.
    pub element: Range<usize>,
    /// Its start tag.
    pub tag: Range<usize>,
    /// Its qualified name (for the end tag).
    pub qname: String,
}

/// A network.
#[derive(Debug, Clone, PartialEq)]
pub struct Network {
    /// The code (``code`` attribute, stripped).
    pub code: String,
    /// ``startDate``.
    pub start: Time,
    /// ``endDate``.
    pub end: Time,
    /// Where it is.
    pub place: Place,
    /// Its stations (indices into [`Document::stations`]).
    pub stations: Range<usize>,
    /// The byte ranges of its ``Station`` children.
    pub children: Vec<Range<usize>>,
}

/// A station.
#[derive(Debug, Clone, PartialEq)]
pub struct Station {
    /// The code (stripped).
    pub code: String,
    /// ``startDate``.
    pub start: Time,
    /// ``endDate``.
    pub end: Time,
    /// ``Latitude``.
    pub latitude: f64,
    /// ``Longitude``.
    pub longitude: f64,
    /// ``Elevation``.
    pub elevation: f64,
    /// ``Site/Name`` as ObsPy reads it (``None``: no name element).
    pub site_name: Option<String>,
    /// Where it is.
    pub place: Place,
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
    pub start: Time,
    /// ``endDate``.
    pub end: Time,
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
    /// Where it is.
    pub place: Place,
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
    /// Whether there is an ``InstrumentPolynomial``.
    pub polynomial: bool,
    /// The stages, in document order (stages without child nodes are
    /// skipped, as ObsPy does).
    pub stages: Vec<Stage>,
}

/// A parsed StationXML document.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Document {
    /// The root's ``schemaVersion`` attribute.
    pub version: Option<String>,
    /// Where the root element is.
    pub root: Place,
    /// The byte ranges of the root's ``Network`` children.
    pub root_children: Vec<Range<usize>>,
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
    /// Texts that ObsPy converts with ``UTCDateTime`` and fails on if they
    /// are not times (equipment calibration dates, data availability).
    pub checked_times: Vec<String>,
    /// Whether an ``Identifier`` or ``sourceID`` is not a URI, which ObsPy
    /// warns of when it reads it.
    pub not_uris: bool,
}

impl Document {
    /// Every time attribute that is still text, in a fixed order (networks,
    /// stations, channels; start before end).
    pub fn times_mut(&mut self) -> impl Iterator<Item = &mut Time> {
        let n = self
            .networks
            .iter_mut()
            .flat_map(|x| [&mut x.start, &mut x.end]);
        let s = self
            .stations
            .iter_mut()
            .flat_map(|x| [&mut x.start, &mut x.end]);
        let c = self
            .channels
            .iter_mut()
            .flat_map(|x| [&mut x.start, &mut x.end]);
        n.chain(s).chain(c)
    }

    /// The texts of the time attributes not converted by the reader, in the
    /// order of [`Document::resolve_times`].
    #[must_use]
    pub fn time_texts(&mut self) -> Vec<String> {
        self.times_mut()
            .filter_map(|t| match t {
                Time::Text(s) => Some(s.clone()),
                _ => None,
            })
            .collect()
    }

    /// Replace the time attributes still text by `values` (in the order of
    /// [`Document::time_texts`]; `None`: not a time).
    ///
    /// # Panics
    ///
    /// If `values` does not have one value per text.
    pub fn resolve_times(&mut self, values: &[Option<i128>]) {
        let mut it = values.iter();
        for t in self.times_mut() {
            if matches!(t, Time::Text(_)) {
                *t = match it.next().expect("one value per text") {
                    Some(ns) => Time::Ns(*ns),
                    None => Time::None,
                };
            }
        }
        assert!(it.next().is_none(), "one value per text");
    }
}
