//! How a response is evaluated: the stages taking part, each stage's
//! scalar factor and shape, and the unit conversion, following evalresp's
//! rules as established by black-box probes through ObsPy (see
//! `PORTING.md`, "Stage normalization").

use crate::error::{ResponseError, Result};
use crate::model::{CfTransfer, Filter, PzTransfer, Response, Sensitivity, Stage, Symmetry};
use crate::shape::Shape;
use crate::spline::{Spline, unwrap_degrees};
use crate::units::{Motion, UnitKind};

/// The units of the evaluated response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Output {
    /// From displacement (``"DISP"``).
    Displacement,
    /// From velocity (``"VEL"``).
    Velocity,
    /// From acceleration (``"ACC"``).
    Acceleration,
    /// From the response's own input units (``"DEF"``).
    Default,
}

impl Output {
    /// ``"DISP"``, ``"VEL"``, ``"ACC"`` or ``"DEF"`` (case-insensitive).
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_uppercase().as_str() {
            "DISP" => Ok(Self::Displacement),
            "VEL" => Ok(Self::Velocity),
            "ACC" => Ok(Self::Acceleration),
            "DEF" => Ok(Self::Default),
            _ => Err(ResponseError::invalid(format!(
                "output must be one of 'DISP', 'VEL', 'ACC' or 'DEF', not {name:?}"
            ))),
        }
    }

    fn motion(self) -> Option<Motion> {
        match self {
            Self::Displacement => Some(Motion::Displacement),
            Self::Velocity => Some(Motion::Velocity),
            Self::Acceleration => Some(Motion::Acceleration),
            Self::Default => None,
        }
    }
}

/// What to evaluate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// The output units.
    pub output: Output,
    /// The first stage (sequence number) taking part.
    pub start_stage: Option<i64>,
    /// The last stage (sequence number) taking part.
    pub end_stage: Option<i64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            output: Output::Velocity,
            start_stage: None,
            end_stage: None,
        }
    }
}

/// A response as a scalar times a product of shapes times `(2 pi i f)^power`.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// The product of the stages' scalar factors and the unit scale.
    pub scalar: f64,
    /// The stages' shapes, in stage order.
    pub shapes: Vec<Shape>,
    /// The power of `2 pi i f` that converts the units (negative: divide,
    /// and 0 at 0 Hz).
    pub power: i32,
    /// The product of the stage gains (a polynomial's `g / c1`) differs
    /// from the reported sensitivity by more than 5% (evalresp's warning,
    /// which ignores the gain frequencies).
    pub sensitivity_mismatch: bool,
    /// A two-coefficient polynomial stage has a constant term, which a
    /// frequency response ignores (ObsPy warns).
    pub polynomial_offset: bool,
    /// The input is ground motion, taken to SI (see
    /// [`Unit::ground`](crate::units::Unit::ground)).
    pub ground_motion: bool,
}

fn finite(what: &str, v: f64) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(ResponseError::invalid(format!(
            "{what} is not finite ({v})"
        )))
    }
}

fn all_finite(what: &str, v: &[f64]) -> Result<()> {
    match v.iter().find(|x| !x.is_finite()) {
        Some(x) => Err(ResponseError::invalid(format!("{what} include {x}"))),
        None => Ok(()),
    }
}

fn rate(stage: &Stage) -> Result<f64> {
    match stage.decimation {
        Some(d) if d.input_rate.is_finite() && d.input_rate > 0.0 => Ok(d.input_rate),
        _ => Err(ResponseError::invalid(
            "a digital filter needs a finite, positive decimation input sample rate",
        )),
    }
}

fn correction(stage: &Stage) -> Result<f64> {
    finite(
        "the decimation correction",
        stage.decimation.map_or(0.0, |d| d.correction),
    )
}

/// The scalar of a stage whose gain `g` is normalized at its gain
/// frequency `gf`: `g / |h(gf)|`, which needs `|h(gf)| > 0` (and
/// `|h(sf)| > 0` when `check_sf`, as evalresp).
fn normalized(g: f64, gf: f64, sf: Option<f64>, h: &dyn Fn(f64) -> f64) -> Result<f64> {
    let at_gf = h(gf);
    let ok = |v: f64| v.is_finite() && v > 0.0;
    if !ok(at_gf) || sf.is_some_and(|sf| !ok(h(sf))) {
        return Err(ResponseError::invalid(format!(
            "cannot normalize the stage at its gain frequency {gf} Hz: its response there (or \
             at the sensitivity frequency) is {at_gf}"
        )));
    }
    Ok(g / at_gf)
}

/// The scalar and shape of one stage. `sf` is the frequency the gain
/// frequency is compared with (see [`plan`]); `has_sens` says whether a
/// sensitivity is given.
fn stage_factor(
    stage: &Stage,
    gain: Option<(f64, f64)>,
    sf: f64,
    has_sens: bool,
) -> Result<(f64, Option<Shape>, bool)> {
    let gain = gain
        .map(|(g, f)| {
            if g == 0.0 {
                // evalresp: "Illegal RESP format".
                return Err(ResponseError::invalid("the stage gain is 0"));
            }
            Ok((
                finite("the stage gain", g)?,
                finite("the stage gain frequency", f)?,
            ))
        })
        .transpose()?;
    // The gain frequency equals the one it is compared with.
    let at_sf = |gf: f64| sf == gf;
    let check_sf = has_sens.then_some(sf);
    match &stage.filter {
        Filter::Gain => match gain {
            Some((g, _)) => Ok((g, None, false)),
            None => Err(ResponseError::invalid(
                "the stage has neither a filter nor a gain",
            )),
        },
        Filter::Polynomial { coefficients } => {
            all_finite("the polynomial coefficients", coefficients)?;
            let g = gain.map_or(1.0, |(g, _)| g);
            match coefficients.as_slice() {
                [_] => Ok((g, None, false)),
                [c0, c1] if *c1 != 0.0 => Ok((g * (1.0 / c1), None, *c0 != 0.0)),
                [_, _] => Err(ResponseError::invalid(
                    "the polynomial's linear coefficient is 0",
                )),
                c => Err(ResponseError::invalid(format!(
                    "polynomial stages with {} coefficients are not implemented (only 1 or 2, \
                     as ObsPy)",
                    c.len()
                ))),
            }
        }
        Filter::List {
            frequency,
            amplitude,
            phase,
        } => {
            // The phase is unwrapped before the spline (ObsPy PR #3803).
            let shape = Shape::List {
                amplitude: Spline::new(frequency, amplitude)?,
                phase: Spline::new(frequency, &unwrap_degrees(phase))?,
            };
            Ok((gain.map_or(1.0, |(g, _)| g), Some(shape), false))
        }
        Filter::PolesZeros {
            transfer,
            normalization_factor,
            normalization_frequency,
            zeros,
            poles,
        } => {
            for z in zeros.iter().chain(poles) {
                finite("the poles and zeros", z.re)?;
                finite("the poles and zeros", z.im)?;
            }
            // evalresp ignores A0 of a digital stage with neither poles nor
            // zeros (its response is 1).
            let empty_digital =
                *transfer == PzTransfer::Digital && zeros.is_empty() && poles.is_empty();
            let (zeros, poles) = (zeros.clone(), poles.clone());
            let shape = match transfer {
                PzTransfer::LaplaceRadians | PzTransfer::LaplaceHertz => Shape::Laplace {
                    hertz: *transfer == PzTransfer::LaplaceHertz,
                    zeros,
                    poles,
                },
                PzTransfer::Digital => Shape::ZPlane {
                    rate: rate(stage)?,
                    zeros,
                    poles,
                },
            };
            let a0 = || {
                if empty_digital {
                    Ok(1.0)
                } else {
                    finite("the normalization factor A0", *normalization_factor)
                }
            };
            let scalar = match gain {
                None => a0()?,
                Some((g, gf)) if *normalization_frequency == gf && at_sf(gf) => a0()? * g,
                Some((g, gf)) => normalized(g, gf, check_sf, &|f| shape.at(f).norm())?,
            };
            Ok((scalar, Some(shape), false))
        }
        Filter::Fir {
            symmetry,
            coefficients,
        } => fir(stage, *symmetry, coefficients, gain, &at_sf),
        Filter::Coefficients {
            transfer,
            numerator,
            denominator,
        } => {
            all_finite("the coefficients", numerator)?;
            all_finite("the coefficients", denominator)?;
            if *transfer == CfTransfer::Digital && denominator.is_empty() {
                return fir(stage, Symmetry::None, numerator, gain, &at_sf);
            }
            if numerator.is_empty() {
                return Err(ResponseError::invalid(
                    "a coefficients stage with denominators needs numerators",
                ));
            }
            let shape = match transfer {
                CfTransfer::Digital => Shape::Rational {
                    rate: rate(stage)?,
                    numerator: numerator.clone(),
                    denominator: denominator.clone(),
                },
                CfTransfer::AnalogRadians | CfTransfer::AnalogHertz => Shape::AnalogRational {
                    hertz: *transfer == CfTransfer::AnalogHertz,
                    numerator: numerator.clone(),
                    denominator: denominator.clone(),
                },
            };
            let scalar = match gain {
                None => 1.0,
                Some((g, gf)) if at_sf(gf) => g,
                Some((g, gf)) => normalized(g, gf, check_sf, &|f| shape.at(f).norm())?,
            };
            Ok((scalar, Some(shape), false))
        }
    }
}

/// A FIR stage: coefficients not declared symmetric are normalized to a
/// sum of 1 when the sum is outside [0.98, 1.02] (and is not 0);
/// symmetric (declared, or exactly palindromic) filters are zero-phase,
/// the others are shifted by the decimation correction.
fn fir(
    stage: &Stage,
    symmetry: Symmetry,
    listed: &[f64],
    gain: Option<(f64, f64)>,
    at_sf: &dyn Fn(f64) -> bool,
) -> Result<(f64, Option<Shape>, bool)> {
    all_finite("the FIR coefficients", listed)?;
    let g = gain.map_or(1.0, |(g, _)| g);
    if listed.is_empty() {
        return Ok((g, None, false));
    }
    let taps: Vec<f64> = match symmetry {
        Symmetry::None => listed.to_vec(),
        Symmetry::Odd => listed
            .iter()
            .chain(listed.iter().rev().skip(1))
            .copied()
            .collect(),
        Symmetry::Even => listed.iter().chain(listed.iter().rev()).copied().collect(),
    };
    let palindrome = symmetry == Symmetry::None && taps.iter().eq(taps.iter().rev());
    let sum_norm = if symmetry == Symmetry::None {
        let sum = taps.iter().fold(0.0, |s, &t| s + t);
        // (Outside [0.98, 1.02], both ends included, as evalresp.)
        if !(0.98..=1.02).contains(&sum) && sum != 0.0 {
            1.0 / sum
        } else {
            1.0
        }
    } else {
        1.0
    };
    let zero_phase = symmetry != Symmetry::None || palindrome;
    let shape = Shape::Fir {
        rate: rate(stage)?,
        taps,
        zero_phase,
        correction: if zero_phase { 0.0 } else { correction(stage)? },
    };
    let scalar = match gain {
        Some((_, gf)) if !at_sf(gf) => {
            // g h / |h(gf)| with h the sum-normalized filter.
            let at_gf = normalized(1.0, gf, None, &|f| shape.at(f).norm() * sum_norm.abs())?;
            g * sum_norm * at_gf
        }
        _ => g * sum_norm,
    };
    Ok((scalar, Some(shape), false))
}

/// Whether the sensitivity of the stages differs from the reported one by more
/// than 5%.
fn mismatch(of_stages: f64, reported: f64) -> bool {
    (of_stages - reported).abs() > 0.05 * reported.abs()
}

/// The stages of `response` that `opts` selects, by sequence number.
fn selected<'a>(response: &'a Response, opts: &Options) -> Vec<&'a Stage> {
    let mut stages: Vec<&Stage> = response
        .stages
        .iter()
        .filter(|s| opts.start_stage.is_none_or(|a| s.sequence >= a))
        .filter(|s| opts.end_stage.is_none_or(|b| s.sequence <= b))
        .collect();
    stages.sort_by_key(|s| s.sequence);
    stages
}

/// What a sensor with a polynomial records (air pressure, temperature, mass
/// positions): ``sum(c_i (x / gain)^i)`` of the samples ``x``, in the units
/// of its input. It has no spectrum to divide by.
#[derive(Debug, Clone, PartialEq)]
pub struct Polynomial {
    gain: f64,
    coefficients: Vec<f64>,
    /// See [`Plan::sensitivity_mismatch`]; false unless there are two
    /// coefficients.
    pub sensitivity_mismatch: bool,
}

impl Polynomial {
    /// The polynomial of `response`, if its first selected stage is one: of
    /// what that stage gives, the samples over the gains of the later stages.
    /// One that gives counts has the digitizer in it: then only the stages
    /// that take counts follow it. Without stages, the polynomial of the
    /// whole instrument, of the samples.
    pub fn of(response: &Response, opts: &Options) -> Result<Option<Self>> {
        let stages = selected(response, opts);
        let (gain, coefficients) = match stages.split_first() {
            None if response.stages.is_empty() && !response.polynomial.is_empty() => {
                (1.0, &response.polynomial)
            }
            Some((first, later)) => {
                let Filter::Polynomial { coefficients } = &first.filter else {
                    return Ok(None);
                };
                let again = |s: &&&Stage| matches!(s.filter, Filter::Polynomial { .. });
                if let Some(s) = later.iter().find(again) {
                    return Err(ResponseError::invalid(format!(
                        "stage {}: a second polynomial",
                        s.sequence
                    )));
                }
                let counts = first.output_units.kind == UnitKind::Counts;
                let gains = later
                    .iter()
                    .filter(|s| !counts || s.input_units.kind == UnitKind::Counts)
                    .filter_map(|s| s.gain.map(|g| g.value));
                (gains.product(), coefficients)
            }
            None => return Ok(None),
        };
        all_finite("the polynomial coefficients", coefficients)?;
        if finite("the gain of the stages after the polynomial", gain)? == 0.0 {
            return Err(ResponseError::invalid("the stage gain is 0"));
        }
        if coefficients.iter().skip(1).all(|c| *c == 0.0) {
            return Err(ResponseError::invalid(
                "the polynomial does not depend on its input",
            ));
        }
        let line = match coefficients[..] {
            [_, c1] => response.sensitivity.map(|s| (gain / c1, s.value)),
            _ => None,
        };
        Ok(Some(Self {
            gain,
            coefficients: coefficients.clone(),
            sensitivity_mismatch: line.is_some_and(|(of_stages, s)| mismatch(of_stages, s)),
        }))
    }

    /// Replaces the samples by what the sensor recorded.
    pub fn apply(&self, data: &mut [f64]) {
        for x in data {
            let v = *x / self.gain;
            *x = self.coefficients.iter().rev().fold(0.0, |s, c| s * v + c);
        }
    }
}

/// The plan of `response` for `opts` (see the module docs).
pub fn plan(response: &Response, opts: &Options) -> Result<Plan> {
    let mut stages = selected(response, opts);
    if stages.is_empty() {
        return Err(ResponseError::invalid(
            "no stages to evaluate (none, or none between start_stage and end_stage)",
        ));
    }
    if let Some(w) = stages.windows(2).find(|w| w[0].sequence == w[1].sequence) {
        return Err(ResponseError::invalid(format!(
            "stage {} appears more than once",
            w[0].sequence
        )));
    }
    let unit = stages[0].input_units;
    // evalresp takes the gain of a stage numbered 0 for the sensitivity
    // (when there is none): a gain-only stage 0 is dropped, and a filter
    // numbered 0 stays without its gain.
    let sens = response.sensitivity.or_else(|| {
        stages
            .iter()
            .find(|s| s.sequence == 0)
            .and_then(|s| s.gain)
            .map(|g| Sensitivity {
                value: g.value,
                frequency: g.frequency,
            })
    });
    stages.retain(|s| {
        !(s.sequence == 0 && matches!(s.filter, Filter::Gain | Filter::Polynomial { .. }))
    });
    if let Some(s) = sens {
        finite("the sensitivity", s.value)?;
        finite("the sensitivity frequency", s.frequency)?;
        if s.value == 0.0 {
            // evalresp: "Illegal RESP format".
            return Err(ResponseError::invalid("the sensitivity is 0"));
        }
    }
    // The frequency evalresp compares gain frequencies with: the
    // sensitivity's or, without one, the gain frequency of the last stage
    // with a non-zero one (0 Hz if none).
    let sf = sens.map_or_else(
        || {
            stages
                .iter()
                .rev()
                .filter(|s| s.sequence != 0)
                .filter_map(|s| s.gain.map(|g| g.frequency))
                .find(|&f| f != 0.0)
                .unwrap_or(0.0)
        },
        |s| s.frequency,
    );
    let lone = stages.len() == 1;
    let mut scalar = 1.0;
    // The overall gain evalresp compares with the sensitivity: the product
    // of the stage gains (a polynomial's g / c1), whatever their
    // frequencies.
    let mut nominal = 1.0;
    let mut shapes = Vec::with_capacity(stages.len());
    let mut polynomial_offset = false;
    for stage in &stages {
        let mut gain = stage
            .gain
            .filter(|_| stage.sequence != 0)
            .map(|g| (g.value, g.frequency));
        let polynomial = matches!(stage.filter, Filter::Polynomial { .. });
        // A lone stage without a gain takes the sensitivity's (but not a
        // polynomial).
        if gain.is_none() && lone && stage.sequence != 0 && !polynomial {
            gain = sens.map(|s| (s.value, s.frequency));
        }
        let (s, shape, offset) = stage_factor(stage, gain, sf, sens.is_some()).map_err(|e| {
            ResponseError::invalid(format!("stage {}: {}", stage.sequence, e.message()))
        })?;
        nominal *= if polynomial {
            s
        } else {
            gain.map_or(1.0, |(g, _)| g)
        };
        scalar *= s;
        shapes.extend(shape);
        polynomial_offset |= offset;
    }
    let sensitivity_mismatch = sens.is_some_and(|s| mismatch(nominal, s.value));
    let power = match (opts.output.motion(), unit.kind) {
        (None, _) => 0,
        (Some(out), UnitKind::Motion(m)) => m.order() - out.order(),
        (Some(Motion::Velocity), _) => 0,
        (Some(_), kind) => {
            return Err(ResponseError::invalid(format!(
                "the response's input unit is {} and cannot be converted to {}; use \
                 output='DEF'",
                if kind == UnitKind::Unknown {
                    "unknown"
                } else {
                    "not a motion"
                },
                if opts.output == Output::Displacement {
                    "displacement"
                } else {
                    "acceleration"
                }
            )));
        }
    };
    Ok(Plan {
        scalar: scalar * unit.scale,
        shapes,
        power,
        sensitivity_mismatch,
        polynomial_offset,
        ground_motion: unit.ground,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::C;
    use crate::units::Unit;

    fn pz(transfer: PzTransfer, a0: f64, nf: f64) -> Filter {
        Filter::PolesZeros {
            transfer,
            normalization_factor: a0,
            normalization_frequency: nf,
            zeros: vec![C::new(0.0, 0.0)],
            poles: vec![C::new(-1.0, 1.0), C::new(-1.0, -1.0)],
        }
    }

    fn response(stages: Vec<Stage>, sens: Option<(f64, f64)>) -> Response {
        Response {
            stages,
            sensitivity: sens.map(|(value, frequency)| Sensitivity { value, frequency }),
            polynomial: vec![],
        }
    }

    fn def() -> Options {
        Options {
            output: Output::Default,
            ..Options::default()
        }
    }

    fn one(stage: Stage, sens: Option<(f64, f64)>) -> Result<Plan> {
        plan(&response(vec![stage], sens), &def())
    }

    fn shape_norm(p: &Plan, f: f64) -> f64 {
        p.shapes.iter().map(|s| s.at(f).norm()).product()
    }

    #[test]
    fn outputs() {
        assert_eq!(Output::parse("disp").unwrap(), Output::Displacement);
        assert_eq!(Output::parse("VEL").unwrap(), Output::Velocity);
        assert_eq!(Output::parse("Acc").unwrap(), Output::Acceleration);
        assert_eq!(Output::parse("def").unwrap(), Output::Default);
        assert!(Output::parse("speed").is_err());
        assert_eq!(Options::default().output, Output::Velocity);
    }

    #[test]
    fn poles_zeros_gain_rules() {
        let st =
            |gf: f64| Stage::new(1, pz(PzTransfer::LaplaceRadians, 2.5, 1.0)).with_gain(3.0, gf);
        // Gain frequency = normalization frequency = sensitivity frequency:
        // A0 g as given.
        assert_eq!(one(st(1.0), Some((7.5, 1.0))).unwrap().scalar, 7.5);
        // Without a sensitivity, its own gain frequency counts.
        assert_eq!(one(st(1.0), None).unwrap().scalar, 7.5);
        // Otherwise normalized to g at the gain frequency.
        for (gf, sens) in [(2.0, None), (1.0, Some((7.5, 5.0)))] {
            let p = one(st(gf), sens).unwrap();
            assert!((p.scalar * shape_norm(&p, gf) - 3.0).abs() < 1e-12);
        }
        // No gain: A0.
        let p = one(Stage::new(1, pz(PzTransfer::LaplaceHertz, 2.5, 1.0)), None).unwrap();
        assert_eq!(p.scalar, 2.5);
        // A response of 0 at the gain (or sensitivity) frequency.
        let zero_at_dc = |gf| one(st(gf), None);
        assert!(zero_at_dc(0.0).is_err());
        assert!(one(st(2.0), Some((7.5, 0.0))).is_err());
        // A non-finite A0 where it is used.
        let bad = Stage::new(1, pz(PzTransfer::LaplaceRadians, f64::NAN, 1.0)).with_gain(3.0, 1.0);
        assert!(one(bad, None).is_err());
        let mut nan_pole = pz(PzTransfer::LaplaceRadians, 1.0, 1.0);
        if let Filter::PolesZeros { poles, .. } = &mut nan_pole {
            poles.push(C::new(f64::NAN, 0.0));
        }
        assert!(one(Stage::new(1, nan_pole), None).is_err());
        // Digital poles and zeros need a sample rate.
        let dig = Stage::new(1, pz(PzTransfer::Digital, 1.0, 1.0)).with_gain(2.0, 1.0);
        assert!(one(dig.clone(), None).is_err());
        assert!(one(dig.clone().with_decimation(0.0, 0.0), None).is_err());
        let p = one(dig.with_decimation(100.0, 0.5), None).unwrap();
        assert!(matches!(p.shapes[0], Shape::ZPlane { rate: 100.0, .. }));
    }

    fn fir_stage(taps: &[f64], symmetry: Symmetry) -> Stage {
        Stage::new(
            2,
            Filter::Fir {
                symmetry,
                coefficients: taps.to_vec(),
            },
        )
        .with_decimation(100.0, 0.02)
    }

    fn fir_of(p: &Plan) -> (&[f64], bool, f64) {
        match &p.shapes[0] {
            Shape::Fir {
                taps,
                zero_phase,
                correction,
                ..
            } => (taps, *zero_phase, *correction),
            s => panic!("{s:?}"),
        }
    }

    #[test]
    fn fir_rules() {
        // Raw taps summing to 4: divided by the sum.
        let p = one(
            fir_stage(&[1.0, 2.0, 1.0, 0.0], Symmetry::None).with_gain(1.0, 0.0),
            None,
        )
        .unwrap();
        assert_eq!(p.scalar, 0.25);
        let (taps, zero_phase, correction) = fir_of(&p);
        assert_eq!((taps.len(), zero_phase, correction), (4, false, 0.02));
        // Within 2% of 1: kept; a sum of 0: kept.
        for taps in [[0.5, 0.51, 0.0], [1.0, -1.0, 0.0]] {
            let p = one(fir_stage(&taps, Symmetry::None).with_gain(2.0, 0.0), None).unwrap();
            assert_eq!(p.scalar, 2.0);
        }
        // An exact palindrome is zero-phase (no correction).
        let p = one(
            fir_stage(&[0.25, 0.5, 0.25], Symmetry::None).with_gain(1.0, 0.0),
            None,
        )
        .unwrap();
        assert!(fir_of(&p).1);
        assert_eq!(fir_of(&p).2, 0.0);
        // Declared symmetric halves: expanded, never sum-normalized.
        let p = one(
            fir_stage(&[1.0, 2.0], Symmetry::Odd).with_gain(1.0, 0.0),
            None,
        )
        .unwrap();
        assert_eq!(fir_of(&p).0, &[1.0, 2.0, 1.0]);
        assert_eq!(p.scalar, 1.0);
        let p = one(
            fir_stage(&[1.0, 2.0], Symmetry::Even).with_gain(1.0, 0.0),
            None,
        )
        .unwrap();
        assert_eq!(fir_of(&p).0, &[1.0, 2.0, 2.0, 1.0]);
        // A gain frequency other than the sensitivity's: |H(gf)| = g.
        let st = fir_stage(&[0.6, 0.3, 0.1], Symmetry::None).with_gain(4.0, 20.0);
        let p = one(st.clone(), Some((4.0, 1.0))).unwrap();
        assert!((p.scalar * shape_norm(&p, 20.0) - 4.0).abs() < 1e-12);
        // ... and with a sum to normalize.
        let st2 = fir_stage(&[3.0, 1.5, 0.5], Symmetry::None).with_gain(4.0, 20.0);
        let p2 = one(st2, Some((4.0, 1.0))).unwrap();
        assert!((p2.scalar * shape_norm(&p2, 20.0) - 4.0).abs() < 1e-12);
        // A zero response at the gain frequency.
        let st = fir_stage(&[0.0, 0.0], Symmetry::None).with_gain(1.0, 50.0);
        assert!(one(st, Some((1.0, 1.0))).is_err());
        // No taps: the gain alone; no gain: 1.
        let p = one(fir_stage(&[], Symmetry::None).with_gain(3.0, 0.0), None).unwrap();
        assert_eq!((p.scalar, p.shapes.len()), (3.0, 0));
        let p = plan(
            &response(
                vec![
                    fir_stage(&[0.6, 0.4], Symmetry::None),
                    Stage::new(3, Filter::Gain).with_gain(2.0, 0.0),
                ],
                None,
            ),
            &def(),
        )
        .unwrap();
        assert_eq!(p.scalar, 2.0);
        // Non-finite taps or correction; no sample rate.
        assert!(one(fir_stage(&[f64::NAN], Symmetry::None), None).is_err());
        let mut st = fir_stage(&[0.6, 0.4], Symmetry::None);
        st.decimation = Some(crate::model::Decimation {
            input_rate: 100.0,
            correction: f64::INFINITY,
        });
        assert!(one(st, None).is_err());
        let mut st = fir_stage(&[0.6, 0.4], Symmetry::None);
        st.decimation = None;
        assert!(one(st, None).is_err());
    }

    fn cf(transfer: CfTransfer, num: &[f64], den: &[f64]) -> Stage {
        Stage::new(
            1,
            Filter::Coefficients {
                transfer,
                numerator: num.to_vec(),
                denominator: den.to_vec(),
            },
        )
        .with_decimation(100.0, 0.0)
    }

    #[test]
    fn coefficient_rules() {
        // Digital numerators only: a FIR filter (sum-normalized).
        let p = one(
            cf(CfTransfer::Digital, &[2.0, 2.0], &[]).with_gain(1.0, 0.0),
            None,
        )
        .unwrap();
        assert_eq!(p.scalar, 0.25);
        assert!(matches!(p.shapes[0], Shape::Fir { .. }));
        // IIR: g at the sensitivity frequency, else normalized.
        let st = cf(CfTransfer::Digital, &[1.0, 0.5], &[1.0, -0.5]);
        let p = one(st.clone().with_gain(2.0, 1.0), Some((2.0, 1.0))).unwrap();
        assert_eq!(p.scalar, 2.0);
        assert!(matches!(p.shapes[0], Shape::Rational { .. }));
        let p = one(st.clone().with_gain(2.0, 5.0), Some((2.0, 1.0))).unwrap();
        assert!((p.scalar * shape_norm(&p, 5.0) - 2.0).abs() < 1e-12);
        assert_eq!(one(st, None).unwrap().scalar, 1.0);
        // Analog (seis evaluates N(s) / D(s)), also without denominators.
        for transfer in [CfTransfer::AnalogRadians, CfTransfer::AnalogHertz] {
            let p = one(
                cf(transfer, &[1.0, 2.0], &[3.0, 1.0]).with_gain(1.0, 0.0),
                None,
            )
            .unwrap();
            assert!(matches!(p.shapes[0], Shape::AnalogRational { .. }));
            let p = one(cf(transfer, &[1.0, 2.0], &[]), None).unwrap();
            assert!(matches!(p.shapes[0], Shape::AnalogRational { .. }));
        }
        // Denominators without numerators; non-finite values.
        assert!(one(cf(CfTransfer::Digital, &[], &[1.0]), None).is_err());
        assert!(one(cf(CfTransfer::Digital, &[f64::NAN], &[]), None).is_err());
        assert!(one(cf(CfTransfer::Digital, &[1.0], &[f64::NAN]), None).is_err());
    }

    #[test]
    fn list_gain_and_polynomial_rules() {
        let list = |phase: Vec<f64>| Filter::List {
            frequency: vec![1.0, 2.0, 3.0, 4.0],
            amplitude: vec![1.0, 1.0, 1.0, 1.0],
            phase,
        };
        let p = one(Stage::new(1, list(vec![0.0; 4])).with_gain(5.0, 1.0), None).unwrap();
        assert_eq!(p.scalar, 5.0);
        // The phase is unwrapped first: 170 -> -170 continues to 190.
        let p = one(
            Stage::new(1, list(vec![150.0, 170.0, -170.0, -150.0])),
            None,
        )
        .unwrap();
        assert!(p.shapes[0].at(2.5).arg().cos() < -0.999);
        assert!(one(Stage::new(1, list(vec![0.0; 3])), None).is_err());
        // Gain stages.
        assert_eq!(
            one(Stage::new(1, Filter::Gain).with_gain(4.0, 0.0), None)
                .unwrap()
                .scalar,
            4.0
        );
        assert!(one(Stage::new(1, Filter::Gain), None).is_err());
        assert!(one(Stage::new(1, Filter::Gain).with_gain(f64::NAN, 0.0), None).is_err());
        assert!(one(Stage::new(1, Filter::Gain).with_gain(1.0, f64::NAN), None).is_err());
        // Polynomials: 1 coefficient, 2 (1 / c1, offset noted), others fail.
        let poly = |c: &[f64]| {
            Stage::new(
                1,
                Filter::Polynomial {
                    coefficients: c.to_vec(),
                },
            )
        };
        let p = one(poly(&[3.0]).with_gain(2.0, 0.0), None).unwrap();
        assert_eq!((p.scalar, p.polynomial_offset), (2.0, false));
        let p = one(poly(&[1.0, 4.0]), None).unwrap();
        assert_eq!((p.scalar, p.polynomial_offset), (0.25, true));
        assert!(!one(poly(&[0.0, 4.0]), None).unwrap().polynomial_offset);
        assert!(one(poly(&[1.0, 0.0]), None).is_err());
        assert!(one(poly(&[1.0, 2.0, 3.0]), None).is_err());
        assert!(one(poly(&[]), None).is_err());
        assert!(one(poly(&[f64::NAN]), None).is_err());
    }

    #[test]
    fn stage_selection_and_sensitivity() {
        let g = |seq, v| Stage::new(seq, Filter::Gain).with_gain(v, 0.0);
        let r = response(vec![g(3, 5.0), g(1, 2.0), g(2, 3.0)], None);
        assert_eq!(plan(&r, &def()).unwrap().scalar, 30.0);
        let sel = |a, b| {
            plan(
                &r,
                &Options {
                    start_stage: a,
                    end_stage: b,
                    ..def()
                },
            )
        };
        assert_eq!(sel(Some(2), None).unwrap().scalar, 15.0);
        assert_eq!(sel(None, Some(2)).unwrap().scalar, 6.0);
        assert!(sel(Some(4), None).is_err());
        assert!(plan(&response(vec![g(1, 1.0), g(1, 2.0)], None), &def()).is_err());
        assert!(plan(&response(vec![], None), &def()).is_err());
        // A gain-only stage 0 is the sensitivity to evalresp: left out.
        let r0 = response(vec![g(0, 100.0), g(1, 2.0)], None);
        assert_eq!(plan(&r0, &def()).unwrap().scalar, 2.0);
        let poly0 = Stage::new(
            0,
            Filter::Polynomial {
                coefficients: vec![0.0, 9.0],
            },
        );
        assert_eq!(
            plan(&response(vec![poly0, g(1, 2.0)], None), &def())
                .unwrap()
                .scalar,
            2.0
        );
        // A poles-and-zeros stage 0 stays, without its gain.
        let pz0 = Stage::new(0, pz(PzTransfer::LaplaceRadians, 2.0, 1.0)).with_gain(9.0, 1.0);
        let r = response(vec![pz0.clone(), g(1, 2.0)], None);
        assert_eq!(plan(&r, &def()).unwrap().scalar, 4.0);
        let r = response(vec![pz0], Some((5.0, 1.0)));
        assert_eq!(plan(&r, &def()).unwrap().scalar, 2.0);
        // Without a sensitivity, a stage 0's gain is one: here at 5 Hz.
        let st = || Stage::new(1, pz(PzTransfer::LaplaceRadians, 2.0, 1.0)).with_gain(3.0, 1.0);
        let g0 = |f| Stage::new(0, Filter::Gain).with_gain(100.0, f);
        let r = response(vec![g0(1.0), st()], None);
        assert_eq!(plan(&r, &def()).unwrap().scalar, 6.0);
        // (At 0 Hz, where the stage's response is 0, as evalresp.)
        assert!(plan(&response(vec![g0(0.0), st()], None), &def()).is_err());
        let p = plan(&response(vec![g0(5.0), st()], None), &def()).unwrap();
        assert!((p.scalar * shape_norm(&p, 1.0) - 3.0).abs() < 1e-12);
        assert!(p.sensitivity_mismatch);
        // A lone stage without a gain takes the sensitivity's.
        let st = Stage::new(1, pz(PzTransfer::LaplaceRadians, 2.0, 1.0));
        let p = one(st.clone(), Some((6.0, 1.0))).unwrap();
        assert_eq!(p.scalar, 12.0);
        let p = one(st, Some((6.0, 5.0))).unwrap();
        assert!((p.scalar * shape_norm(&p, 5.0) - 6.0).abs() < 1e-12);
        // Mismatch: the gains' product more than 5% from the sensitivity.
        assert!(
            !one(g(1, 2.0), Some((2.09, 1.0)))
                .unwrap()
                .sensitivity_mismatch
        );
        assert!(
            one(g(1, 2.0), Some((2.2, 1.0)))
                .unwrap()
                .sensitivity_mismatch
        );
        assert!(one(g(1, 2.0), Some((f64::NAN, 1.0))).is_err());
        assert!(one(g(1, 2.0), Some((2.0, f64::INFINITY))).is_err());
        // Errors name the stage.
        let e = one(Stage::new(7, Filter::Gain), None).unwrap_err();
        assert!(e.message().starts_with("stage 7: "), "{e}");
    }

    #[test]
    fn edge_rules() {
        // Zero gains and a zero sensitivity are refused, as evalresp.
        let g = |seq, v| Stage::new(seq, Filter::Gain).with_gain(v, 0.0);
        assert!(one(g(1, 0.0), None).is_err());
        assert!(one(g(1, 2.0), Some((0.0, 1.0))).is_err());
        // The FIR sum is normalized outside [0.98, 1.02], ends included.
        for (taps, scalar) in [
            ([0.51, 0.51], 1.0),
            ([0.49, 0.49], 1.0),
            ([0.5, 0.52], 1.0),
            ([0.5, 0.5201], 1.0 / 1.0201),
        ] {
            let p = one(fir_stage(&taps, Symmetry::None).with_gain(1.0, 0.0), None).unwrap();
            assert_eq!(p.scalar, scalar, "{taps:?}");
        }
        // A lone polynomial without a gain does not take the sensitivity's.
        let poly = Stage::new(
            1,
            Filter::Polynomial {
                coefficients: vec![0.0, 2.0],
            },
        );
        let p = one(poly, Some((7.0, 1.0))).unwrap();
        assert_eq!(p.scalar, 0.5);
        assert!(p.sensitivity_mismatch);
        // A digital stage with neither poles nor zeros: A0 is ignored.
        let empty = Filter::PolesZeros {
            transfer: PzTransfer::Digital,
            normalization_factor: 2.0,
            normalization_frequency: 1.0,
            zeros: vec![],
            poles: vec![],
        };
        let st = Stage::new(1, empty)
            .with_gain(3.0, 1.0)
            .with_decimation(100.0, 0.0);
        let p = one(st.clone(), Some((3.0, 1.0))).unwrap();
        assert_eq!((p.scalar, p.sensitivity_mismatch), (3.0, false));
        assert_eq!(one(Stage { gain: None, ..st }, None).unwrap().scalar, 1.0);
        // The mismatch ignores frequencies: a poles-and-zeros stage with
        // gain 2 and A0 10 matches a sensitivity of 2.
        let st = Stage::new(1, pz(PzTransfer::LaplaceRadians, 10.0, 1.0)).with_gain(2.0, 1.0);
        assert!(
            !one(st.clone(), Some((2.0, 1.0)))
                .unwrap()
                .sensitivity_mismatch
        );
        assert!(one(st, Some((20.0, 1.0))).unwrap().sensitivity_mismatch);
        // An IIR stage whose response is 0 at the sensitivity frequency.
        let iir = cf(CfTransfer::Digital, &[1.0, -1.0], &[1.0, 0.5]).with_gain(1.0, 1.0);
        assert!(one(iir.clone(), Some((1.0, 0.0))).is_err());
        assert!(one(iir, None).is_ok());
    }

    #[test]
    fn units_and_conversion() {
        let st = |u: &str| {
            Stage::new(1, Filter::Gain)
                .with_gain(2.0, 0.0)
                .with_input_units(Unit::parse(Some(u)))
        };
        let pl = |u: &str, out| {
            plan(
                &response(vec![st(u)], None),
                &Options {
                    output: out,
                    ..def()
                },
            )
        };
        // Motion inputs: the power of 2 pi i f between input and output.
        assert_eq!(pl("M/S", Output::Displacement).unwrap().power, 1);
        assert_eq!(pl("M/S", Output::Velocity).unwrap().power, 0);
        assert_eq!(pl("M/S", Output::Acceleration).unwrap().power, -1);
        assert_eq!(pl("M", Output::Acceleration).unwrap().power, -2);
        assert_eq!(pl("M/S**2", Output::Displacement).unwrap().power, 2);
        assert_eq!(pl("M/S", Output::Default).unwrap().power, 0);
        // The unit scale of the first stage.
        assert_eq!(pl("NM/S", Output::Velocity).unwrap().scalar, 2e9);
        // Other and unknown inputs: VEL as DEF, DISP and ACC refused.
        for u in ["PA", "COUNTS", "furlongs"] {
            assert_eq!(pl(u, Output::Velocity).unwrap().power, 0);
            assert_eq!(pl(u, Output::Default).unwrap().power, 0);
            let e = pl(u, Output::Displacement).unwrap_err();
            assert!(e.message().contains("displacement"), "{e}");
            let e = pl(u, Output::Acceleration).unwrap_err();
            assert!(e.message().contains("acceleration"), "{e}");
        }
        assert!(
            pl("PA", Output::Displacement)
                .unwrap_err()
                .message()
                .contains("not a motion")
        );
        assert!(
            pl("furlongs", Output::Displacement)
                .unwrap_err()
                .message()
                .contains("unknown")
        );
    }

    fn polynomial(sequence: i64, coefficients: &[f64]) -> Stage {
        Stage::new(
            sequence,
            Filter::Polynomial {
                coefficients: coefficients.to_vec(),
            },
        )
    }

    fn gain(sequence: i64, value: f64) -> Stage {
        Stage::new(sequence, Filter::Gain).with_gain(value, 0.0)
    }

    #[test]
    fn a_polynomial_that_gives_counts_has_the_digitizer_in_it() {
        let named = |s: Stage, from, to| {
            s.with_input_units(Unit::parse(Some(from)))
                .with_output_units(Unit::parse(Some(to)))
        };
        let of = |to, c: &[f64], reported| {
            let stages = vec![
                named(polynomial(1, c), "PA", to),
                named(gain(2, 1000.0), "V", "COUNTS"),
                named(gain(3, 2.0), "counts", "COUNTS"),
            ];
            let r = response(stages, reported);
            let p = Polynomial::of(&r, &Options::default()).unwrap().unwrap();
            (p.gain, p.sensitivity_mismatch)
        };
        let line = [800.0, 0.5];
        for (to, gain) in [("COUNTS", 2.0), ("count", 2.0), ("V", 2000.0), ("", 2000.0)] {
            assert_eq!(of(to, &line, None), (gain, false));
            // (the sensitivity of the stages is the gain over 0.5)
            for (reported, far) in [(2.0, false), (2.09, false), (2.11, true), (-2.0, true)] {
                assert_eq!(of(to, &line, Some((gain * reported, 0.0))), (gain, far));
            }
        }
        assert_eq!(of("V", &[1.0, 2.0, 3.0], Some((1.0, 0.0))), (2000.0, false));
    }

    #[test]
    fn polynomials_of_the_samples() {
        let of = |r: &Response, opts: &Options| {
            let mut x = vec![0.0, 20.0, -40.0];
            Polynomial::of(r, opts).map(|p| {
                p.map(|p| {
                    p.apply(&mut x);
                    x
                })
            })
        };
        let def = Options::default();
        // 1 + 2 v + 3 v^2 of the sensor's output, v = x / (4 * 5).
        let stages = vec![gain(3, 5.0), polynomial(1, &[1.0, 2.0, 3.0]), gain(2, 4.0)];
        let mut r = response(stages, Some((7.0, 0.0)));
        assert_eq!(of(&r, &def).unwrap(), Some(vec![1.0, 6.0, 9.0]));
        // Without the last stage.
        let opts = Options {
            end_stage: Some(2),
            ..def
        };
        assert_eq!(of(&r, &opts).unwrap(), Some(vec![1.0, 86.0, 281.0]));
        // Without the first one it is a gain.
        let opts = Options {
            start_stage: Some(2),
            ..def
        };
        assert_eq!(of(&r, &opts).unwrap(), None);
        // The polynomial of the instrument counts where there are no stages.
        r.polynomial = vec![1.0, 0.5];
        assert_eq!(of(&r, &def).unwrap(), Some(vec![1.0, 6.0, 9.0]));
        r.stages.clear();
        assert_eq!(of(&r, &def).unwrap(), Some(vec![1.0, 11.0, -19.0]));
        for (stages, why) in [
            (vec![polynomial(1, &[1.0])], "does not depend"),
            (vec![polynomial(1, &[1.0, 0.0])], "does not depend"),
            (vec![polynomial(1, &[1.0, f64::NAN])], "include NaN"),
            (
                vec![polynomial(1, &[0.0, 1.0]), polynomial(2, &[0.0, 1.0])],
                "stage 2: a second polynomial",
            ),
            (
                vec![polynomial(1, &[0.0, 1.0]), gain(2, 0.0)],
                "the stage gain is 0",
            ),
            (
                vec![polynomial(1, &[0.0, 1.0]), gain(2, f64::INFINITY)],
                "is not finite",
            ),
        ] {
            let e = Polynomial::of(&response(stages, None), &def).unwrap_err();
            assert!(e.message().contains(why), "{}", e.message());
        }
    }
}
