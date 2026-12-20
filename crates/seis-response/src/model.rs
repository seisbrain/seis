//! The response model: the stages of FDSN StationXML (and of ObsPy's
//! ``Response``) as plain Rust values, independent of ObsPy, so that any
//! reader can build it.

use crate::units::Unit;

/// A complex number.
pub type C = rustfft::num_complex::Complex64;

/// The stage kind codes of the columnar response format of the bindings
/// (``seis._seis.response``), shared by every producer of those columns.
pub mod codes {
    /// A gain-only stage.
    pub const GAIN: i64 = 0;
    /// Poles and zeros, ``LAPLACE (RADIANS/SECOND)``.
    pub const PZ_LAPLACE_RADIANS: i64 = 1;
    /// Poles and zeros, ``LAPLACE (HERTZ)``.
    pub const PZ_LAPLACE_HERTZ: i64 = 2;
    /// Poles and zeros, ``DIGITAL (Z-TRANSFORM)``.
    pub const PZ_DIGITAL: i64 = 3;
    /// Coefficients, ``ANALOG (RADIANS/SECOND)``.
    pub const CF_ANALOG_RADIANS: i64 = 4;
    /// Coefficients, ``ANALOG (HERTZ)``.
    pub const CF_ANALOG_HERTZ: i64 = 5;
    /// Coefficients, ``DIGITAL``.
    pub const CF_DIGITAL: i64 = 6;
    /// FIR, symmetry ``NONE``.
    pub const FIR_NONE: i64 = 7;
    /// FIR, symmetry ``ODD``.
    pub const FIR_ODD: i64 = 8;
    /// FIR, symmetry ``EVEN``.
    pub const FIR_EVEN: i64 = 9;
    /// A response list.
    pub const LIST: i64 = 10;
    /// A polynomial.
    pub const POLYNOMIAL: i64 = 11;
}

/// The overall sensitivity of a response (StationXML
/// ``InstrumentSensitivity``).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sensitivity {
    /// The sensitivity (output units per input unit).
    pub value: f64,
    /// The frequency at which it is given, in Hz (0 when not given, as
    /// ObsPy passes it to evalresp).
    pub frequency: f64,
}

/// The gain of a stage at a frequency (StationXML ``StageGain``).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gain {
    /// The gain.
    pub value: f64,
    /// The frequency at which it is given, in Hz.
    pub frequency: f64,
}

/// What response evaluation needs of a stage's decimation (StationXML
/// ``Decimation``).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decimation {
    /// The sampling rate at the stage's input, in Hz.
    pub input_rate: f64,
    /// The time shift applied to correct the stage's delay, in seconds.
    pub correction: f64,
}

/// The transfer function type of a poles-and-zeros stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PzTransfer {
    /// ``LAPLACE (RADIANS/SECOND)``: `s = 2 pi i f`.
    LaplaceRadians,
    /// ``LAPLACE (HERTZ)``: `s = i f`.
    LaplaceHertz,
    /// ``DIGITAL (Z-TRANSFORM)``: `z = exp(2 pi i f / input rate)`.
    Digital,
}

/// The transfer function type of a coefficients stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CfTransfer {
    /// ``ANALOG (RADIANS/SECOND)``: polynomials in `s = 2 pi i f`.
    AnalogRadians,
    /// ``ANALOG (HERTZ)``: polynomials in `s = i f`.
    AnalogHertz,
    /// ``DIGITAL``: polynomials in `z^-1`.
    Digital,
}

/// The symmetry of FIR coefficients (only half of a symmetric filter is
/// listed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Symmetry {
    /// All coefficients are listed.
    None,
    /// Odd number of coefficients: the first `(n + 1) / 2` are listed.
    Odd,
    /// Even number of coefficients: the first `n / 2` are listed.
    Even,
}

/// The filter of a stage.
#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    /// No filter: the stage is its gain.
    Gain,
    /// Poles and zeros.
    PolesZeros {
        /// Laplace (rad/s or Hz) or digital.
        transfer: PzTransfer,
        /// A0, the factor that normalizes the filter at
        /// `normalization_frequency`.
        normalization_factor: f64,
        /// The frequency of A0, in Hz.
        normalization_frequency: f64,
        /// The zeros.
        zeros: Vec<C>,
        /// The poles.
        poles: Vec<C>,
    },
    /// Numerator and denominator coefficients, in ascending powers of
    /// `z^-1` (digital) or `s` (analog).
    Coefficients {
        /// Analog (rad/s or Hz) or digital.
        transfer: CfTransfer,
        /// Numerator coefficients.
        numerator: Vec<f64>,
        /// Denominator coefficients.
        denominator: Vec<f64>,
    },
    /// FIR coefficients (StationXML ``FIR``).
    Fir {
        /// Which coefficients are listed.
        symmetry: Symmetry,
        /// The (listed) coefficients.
        coefficients: Vec<f64>,
    },
    /// Amplitude and phase at listed frequencies (StationXML
    /// ``ResponseList``).
    List {
        /// Frequencies in Hz, strictly increasing.
        frequency: Vec<f64>,
        /// Amplitudes.
        amplitude: Vec<f64>,
        /// Phases in degrees.
        phase: Vec<f64>,
    },
    /// A polynomial (StationXML ``Polynomial``), coefficients in
    /// ascending order; only the first two take part in the frequency
    /// response.
    Polynomial {
        /// The coefficients.
        coefficients: Vec<f64>,
    },
}

/// One stage of a response.
#[derive(Debug, Clone, PartialEq)]
pub struct Stage {
    /// The stage sequence number.
    pub sequence: i64,
    /// The filter.
    pub filter: Filter,
    /// The stage gain, if given.
    pub gain: Option<Gain>,
    /// The decimation, if given (needed by digital filters).
    pub decimation: Option<Decimation>,
    /// The unit of the stage's input.
    pub input_units: Unit,
    /// The unit of the stage's output.
    pub output_units: Unit,
}

/// An instrument response: its stages and overall sensitivity.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Response {
    /// The stages, in any order (they are evaluated by sequence number).
    pub stages: Vec<Stage>,
    /// The overall sensitivity, if given.
    pub sensitivity: Option<Sensitivity>,
    /// The coefficients of the polynomial of the whole instrument (StationXML
    /// ``InstrumentPolynomial``), in ascending order; empty without one. Used
    /// where there are no stages.
    pub polynomial: Vec<f64>,
}

impl Stage {
    /// A stage of `filter` with sequence number `sequence` and no gain,
    /// decimation or units.
    #[must_use]
    pub fn new(sequence: i64, filter: Filter) -> Self {
        Self {
            sequence,
            filter,
            gain: None,
            decimation: None,
            input_units: Unit::default(),
            output_units: Unit::default(),
        }
    }

    /// This stage with gain `value` at `frequency`.
    #[must_use]
    pub fn with_gain(mut self, value: f64, frequency: f64) -> Self {
        self.gain = Some(Gain { value, frequency });
        self
    }

    /// This stage with input rate `input_rate` (Hz) and delay correction
    /// `correction` (s).
    #[must_use]
    pub fn with_decimation(mut self, input_rate: f64, correction: f64) -> Self {
        self.decimation = Some(Decimation {
            input_rate,
            correction,
        });
        self
    }

    /// This stage with input unit `unit`.
    #[must_use]
    pub fn with_input_units(mut self, unit: Unit) -> Self {
        self.input_units = unit;
        self
    }

    /// This stage with output unit `unit`.
    #[must_use]
    pub fn with_output_units(mut self, unit: Unit) -> Self {
        self.output_units = unit;
        self
    }
}
