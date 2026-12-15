//! Responses as the columns of the response bindings
//! (``aseis._aseis.response``), with the rules ObsPy's ``Response`` objects
//! get in ``aseis.inventory._compile.compile_responses``: stage selection,
//! ObsPy's handling of incomplete decimations, the overall input units for
//! a first stage without units.
//!
//! A response is compiled here only when the result is the same as
//! compiling the ``Response`` ObsPy reads from the same XML
//! ([`compilable`]); the others (no stages, a polynomial first stage, an
//! unknown FIR symmetry, an incomplete decimation ObsPy fills from
//! ``Response.get_sampling_rates`` or refuses) are compiled from ObsPy's
//! objects by the caller.

use aseis_response::model::C;
use aseis_response::model::codes;

use crate::model::{Filter, Response, Stage};

/// One compiled stage (see the binding's ``parse_responses``).
#[derive(Debug, Clone, PartialEq)]
pub struct Compiled {
    /// Stage kind code ([`codes`]).
    pub kind: i64,
    /// Sequence number.
    pub sequence: i64,
    /// Gain (NaN: none).
    pub gain: f64,
    /// Gain frequency (NaN: none).
    pub gain_frequency: f64,
    /// A0 of poles and zeros (NaN otherwise).
    pub a0: f64,
    /// Normalization frequency of poles and zeros (NaN otherwise).
    pub normalization_frequency: f64,
    /// Decimation input rate (NaN: no decimation).
    pub input_rate: f64,
    /// Decimation correction (NaN: none).
    pub correction: f64,
    /// Input units.
    pub input_units: Option<String>,
    /// FIR, numerator or polynomial coefficients.
    pub coefficients: Vec<f64>,
    /// Denominator coefficients.
    pub denominators: Vec<f64>,
    /// Zeros.
    pub zeros: Vec<C>,
    /// Poles.
    pub poles: Vec<C>,
    /// Response list frequencies.
    pub list_frequency: Vec<f64>,
    /// Response list amplitudes.
    pub list_amplitude: Vec<f64>,
    /// Response list phases.
    pub list_phase: Vec<f64>,
}

/// A compiled response.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledResponse {
    /// Overall sensitivity (NaN: none).
    pub sensitivity: f64,
    /// Its frequency (0 when not given).
    pub sensitivity_frequency: f64,
    /// The selected stages.
    pub stages: Vec<Compiled>,
}

/// Python's truth value of an optional float (``None`` and 0 are false).
fn truthy(v: Option<f64>) -> bool {
    v.is_some_and(|v| v != 0.0)
}

fn is_digital_pz(s: &Stage) -> bool {
    matches!(&s.filter, Filter::PolesZeros { transfer, .. } if transfer == "DIGITAL (Z-TRANSFORM)")
}

/// Whether [`compile`] gives the same columns as compiling ObsPy's
/// ``Response`` (otherwise the caller uses ObsPy's objects): the response
/// has stages, the first is not a polynomial (ObsPy's polynomial paths),
/// FIR symmetries are known, and each decimation is complete, absent, or
/// that of a non-digital poles-and-zeros stage with a gain.
#[must_use]
pub fn compilable(r: &Response) -> bool {
    if r.stages.is_empty() || matches!(r.stages[0].filter, Filter::Polynomial { .. }) {
        return false;
    }
    r.stages.iter().all(|s| {
        let symmetry_ok = match &s.filter {
            Filter::Fir { symmetry, .. } => {
                matches!(symmetry.as_deref(), Some("NONE" | "ODD" | "EVEN"))
            }
            _ => true,
        };
        let d = &s.decimation;
        let pz_filled = matches!(s.filter, Filter::PolesZeros { .. }) && truthy(s.gain);
        let decimation_ok =
            d.complete() || (pz_filled && !is_digital_pz(s)) || (!pz_filled && d.absent());
        symmetry_ok && decimation_ok
    })
}

/// The stages of `r` from `start` to `end` (sequence numbers) as columns.
///
/// # Panics
///
/// If `r` is not [`compilable`].
#[must_use]
pub fn compile(r: &Response, start: Option<i64>, end: Option<i64>) -> CompiledResponse {
    assert!(compilable(r), "a compilable response");
    let (sensitivity, sensitivity_frequency, overall_units) = match &r.sensitivity {
        None => (f64::NAN, 0.0, None),
        Some(s) => (
            s.value.unwrap_or(f64::NAN),
            s.frequency.filter(|f| *f != 0.0).unwrap_or(0.0),
            s.input_units.as_deref(),
        ),
    };
    let stages = r
        .stages
        .iter()
        .filter(|s| start.is_none_or(|a| s.number >= a) && end.is_none_or(|b| s.number <= b))
        .map(|s| stage(s, overall_units, r.sensitivity.is_some()))
        .collect();
    CompiledResponse {
        sensitivity,
        sensitivity_frequency,
        stages,
    }
}

fn stage(s: &Stage, overall_units: Option<&str>, has_sensitivity: bool) -> Compiled {
    let nan = f64::NAN;
    let mut c = Compiled {
        kind: codes::GAIN,
        sequence: s.number,
        gain: nan,
        gain_frequency: nan,
        a0: nan,
        normalization_frequency: nan,
        input_rate: nan,
        correction: nan,
        input_units: None,
        coefficients: Vec::new(),
        denominators: Vec::new(),
        zeros: Vec::new(),
        poles: Vec::new(),
        list_frequency: Vec::new(),
        list_amplitude: Vec::new(),
        list_phase: Vec::new(),
    };
    match &s.filter {
        Filter::Gain => {}
        Filter::PolesZeros {
            transfer,
            normalization_factor,
            normalization_frequency,
            zeros,
            poles,
        } => {
            c.kind = match transfer.as_str() {
                "LAPLACE (RADIANS/SECOND)" => codes::PZ_LAPLACE_RADIANS,
                "LAPLACE (HERTZ)" => codes::PZ_LAPLACE_HERTZ,
                _ => codes::PZ_DIGITAL,
            };
            c.a0 = *normalization_factor;
            c.normalization_frequency = *normalization_frequency;
            c.zeros.clone_from(zeros);
            c.poles.clone_from(poles);
        }
        Filter::Coefficients {
            transfer,
            numerator,
            denominator,
        } => {
            c.kind = match transfer.as_str() {
                "ANALOG (RADIANS/SECOND)" => codes::CF_ANALOG_RADIANS,
                "ANALOG (HERTZ)" => codes::CF_ANALOG_HERTZ,
                _ => codes::CF_DIGITAL,
            };
            c.coefficients.clone_from(numerator);
            c.denominators.clone_from(denominator);
        }
        Filter::List {
            frequency,
            amplitude,
            phase,
        } => {
            c.kind = codes::LIST;
            c.list_frequency.clone_from(frequency);
            c.list_amplitude.clone_from(amplitude);
            c.list_phase.clone_from(phase);
        }
        Filter::Fir {
            symmetry,
            coefficients,
        } => {
            c.kind = match symmetry.as_deref() {
                Some("ODD") => codes::FIR_ODD,
                Some("EVEN") => codes::FIR_EVEN,
                _ => codes::FIR_NONE,
            };
            c.coefficients.clone_from(coefficients);
        }
        Filter::Polynomial { coefficients } => {
            c.kind = codes::POLYNOMIAL;
            c.coefficients.clone_from(coefficients);
        }
    }
    let d = &s.decimation;
    if d.complete() {
        c.input_rate = d.input_rate.expect("complete");
        c.correction = d.correction.expect("complete");
    } else if matches!(s.filter, Filter::PolesZeros { .. }) && truthy(s.gain) {
        // ObsPy fills the decimation of a poles-and-zeros stage with a gain
        // (its rate is used only by digital stages, not compiled here).
        c.correction = 0.0;
    }
    if let (Some(g), Some(f)) = (s.gain, s.gain_frequency) {
        c.gain = g;
        c.gain_frequency = f;
    }
    let own = s.input_units.as_deref().filter(|u| !u.is_empty());
    let units = match own {
        Some(u) => Some(u),
        None if s.number == 1 && has_sensitivity => overall_units,
        None => None,
    };
    c.input_units = units.filter(|u| !u.is_empty()).map(str::to_owned);
    c
}
