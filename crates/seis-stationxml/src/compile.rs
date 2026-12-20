//! Responses as the columns of the response bindings
//! (``seis._seis.response``), by the rules of ObsPy's ``Response`` (stage
//! selection, the overall input units for a first stage without units, the
//! rate of a digital poles-and-zeros stage without a decimation).

use seis_response::model::C;
use seis_response::model::codes;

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
    /// Output units.
    pub output_units: Option<String>,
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
    /// The coefficients of the instrument polynomial (empty: none).
    pub polynomial: Vec<f64>,
}

/// Python's truth value of an optional float (``None`` and 0 are false).
fn truthy(v: Option<f64>) -> bool {
    v.is_some_and(|v| v != 0.0)
}

/// The stages of `r` from `start` to `end` (sequence numbers) as columns, and
/// its instrument polynomial. The error says what it lacks.
pub fn compile(
    r: &Response,
    start: Option<i64>,
    end: Option<i64>,
) -> Result<CompiledResponse, String> {
    if r.stages.is_empty() && r.polynomial.is_empty() {
        return Err(if r.sensitivity.is_some() {
            "the response has an overall sensitivity and no stages: remove_sensitivity() \
             divides by it"
                .into()
        } else {
            "the response is empty".into()
        });
    }
    let (sensitivity, sensitivity_frequency, overall_units) = match &r.sensitivity {
        None => (f64::NAN, 0.0, None),
        Some(s) => (
            s.value.unwrap_or(f64::NAN),
            s.frequency.filter(|f| *f != 0.0).unwrap_or(0.0),
            s.input_units.as_deref(),
        ),
    };
    let chosen = || {
        r.stages
            .iter()
            .filter(|s| start.is_none_or(|a| s.number >= a) && end.is_none_or(|b| s.number <= b))
    };
    let of_samples = chosen()
        .min_by_key(|s| s.number)
        .is_some_and(|s| matches!(s.filter, Filter::Polynomial { .. }));
    let stages = chosen()
        .map(|s| {
            stage(r, s, overall_units, of_samples).map_err(|e| format!("stage {}: {e}", s.number))
        })
        .collect::<Result<_, _>>()?;
    Ok(CompiledResponse {
        sensitivity,
        sensitivity_frequency,
        stages,
        // (one of the whole instrument counts for a response without stages,
        // not for one of which none are selected)
        polynomial: if r.stages.is_empty() {
            r.polynomial.clone()
        } else {
            Vec::new()
        },
    })
}

/// The sampling rate at the input of stage `s` of `r`: its own or, where the
/// file gives none, that of the output of the last stage before it with a
/// rate or else of the input of the first after it, as ObsPy's
/// ``Response.get_sampling_rates``.
fn input_rate(r: &Response, s: &Stage) -> Option<f64> {
    let rate = |s: &Stage| s.decimation.input_rate.filter(|rate| *rate != 0.0);
    // (stage 0 is the whole instrument)
    let with_rate = || {
        r.stages
            .iter()
            .filter(|t| t.number != 0 && rate(t).is_some())
    };
    let before = || with_rate().filter(|t| t.number < s.number);
    let after = || with_rate().filter(|t| t.number > s.number);
    rate(s)
        .or_else(|| {
            let last = before().max_by_key(|t| t.number)?;
            let factor = last.decimation.factor.filter(|f| *f != 0);
            Some(rate(last)? / factor.unwrap_or(1) as f64)
        })
        .or_else(|| rate(after().min_by_key(|t| t.number)?))
}

/// The columns of stage `s` of `r`. `of_samples`: the stages take the samples
/// back to a polynomial, for which a gain needs no frequency.
fn stage(
    r: &Response,
    s: &Stage,
    overall_units: Option<&str>,
    of_samples: bool,
) -> Result<Compiled, String> {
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
        output_units: s.output_units.clone(),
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
                Some("NONE") => codes::FIR_NONE,
                Some("ODD") => codes::FIR_ODD,
                Some("EVEN") => codes::FIR_EVEN,
                Some(other) => return Err(format!("an unknown FIR symmetry, {other:?}")),
                None => return Err("a FIR filter without its symmetry".into()),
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
        // ObsPy fills the decimation of a poles-and-zeros stage with a gain;
        // only a digital one needs its rate.
        c.correction = 0.0;
        if c.kind == codes::PZ_DIGITAL {
            c.input_rate = input_rate(r, s).ok_or("no stage gives a sampling rate")?;
        }
    } else if !d.absent() {
        return Err("a decimation without all of its five values".into());
    }
    let at = s.gain_frequency.or(of_samples.then_some(0.0));
    if let (Some(g), Some(f)) = (s.gain, at) {
        c.gain = g;
        c.gain_frequency = f;
    }
    let own = s.input_units.as_deref().filter(|u| !u.is_empty());
    let units = match own {
        Some(u) => Some(u),
        None if s.number == 1 => overall_units,
        None => None,
    };
    c.input_units = units.filter(|u| !u.is_empty()).map(str::to_owned);
    Ok(c)
}
