//! The reader: FDSN StationXML to a [`Document`], as ObsPy 1.5.2's
//! ``obspy.io.stationxml.core._read_stationxml`` reads it.
//!
//! Each value is read with the conversion ObsPy applies to it
//! (``_tag2obj``, ``_read_floattype``, ``_read_floattype_list``,
//! ``_attr2obj``), and the first matching child is used where ObsPy uses
//! ``find``. Where ObsPy raises, the reader returns
//! [`ErrorKind::Invalid`]; where it would warn or where the outcome is not
//! decided here, [`ErrorKind::Unsupported`], so that the caller can read
//! the document with ObsPy instead.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::*;
use seis_response::model::C;

use crate::error::{Error, ErrorKind, Result};
use crate::model::{
    Channel, Decimation, Document, Dropped, Filter, Network, Response, Sensitivity, Stage, Station,
};
use crate::text::{Num, parse_utc, py_float, py_int, py_strip};
use seis_xml::{Binding, check_document};

type Elem<'a> = seis_xml::Elem<'a, ErrorKind>;
type Tok<'a> = seis_xml::Tok<'a, ErrorKind>;
type Xml<'a> = seis_xml::Xml<'a, ErrorKind>;

fn invalid(at: usize, msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::Invalid, at, msg)
}

fn unsupported(at: usize, msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, at, msg)
}

// --------------------------------------------------------------------------
// values as ObsPy converts them
// --------------------------------------------------------------------------

fn float_or(n: Num<f64>, at: usize, what: &str) -> Result<Option<f64>> {
    match n {
        Num::Ok(v) => Ok(Some(v)),
        Num::Invalid => Ok(None),
        Num::Unsure => Err(unsupported(at, format!("{what}: non-ASCII number"))),
    }
}

/// ``_tag2obj(parent, tag, float)``: the element's text as a float, `None`
/// if it has none or is not a number.
fn tag_float(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<Option<f64>> {
    match x.text(e)? {
        None => Ok(None),
        Some(t) => float_or(py_float(&t), e.start, e.local),
    }
}

/// ``_tag2obj(parent, tag, int)``.
fn tag_int(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<Option<i64>> {
    match x.text(e)? {
        None => Ok(None),
        Some(t) => match py_int(&t) {
            Num::Ok(v) => Ok(Some(v)),
            Num::Invalid => Ok(None),
            Num::Unsure => Err(unsupported(
                e.start,
                format!("{}: unusual integer", e.local),
            )),
        },
    }
}

/// ``_tag2obj(parent, tag, str)`` of a present element (``""`` for an
/// element without text).
fn tag_str(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<String> {
    Ok(x.text(e)?.map(Cow::into_owned).unwrap_or_default())
}

/// The ``minusError``/``plusError`` attribute ObsPy converts with
/// ``float()`` (raising on anything else).
fn check_float_attr(e: &Elem<'_>, name: &str) -> Result<()> {
    if let Some(v) = e.attr_ref(name)? {
        match py_float(&v) {
            Num::Ok(_) => {}
            Num::Invalid => return Err(invalid(e.start, format!("{name}={v:?} is not a number"))),
            Num::Unsure => return Err(unsupported(e.start, format!("{name}: non-ASCII number"))),
        }
    }
    Ok(())
}

/// ``_read_floattype``: the value of a present element; ObsPy warns and
/// takes `None` for text that is not a number or NaN (Unsupported here).
fn floattype(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<f64> {
    floattype_in(x, e, f64::NEG_INFINITY, f64::INFINITY)
}

/// [`floattype`] of a type with bounds (``Latitude``, ``Azimuth``, ...),
/// which ObsPy enforces.
fn floattype_in(x: &mut Xml<'_>, e: &Elem<'_>, min: f64, max: f64) -> Result<f64> {
    let text = x.text(e)?;
    let v = match text.as_deref().map(py_float) {
        Some(Num::Ok(v)) if !v.is_nan() => v,
        _ => {
            return Err(unsupported(
                e.start,
                format!("{} is not a number (ObsPy warns)", e.local),
            ));
        }
    };
    if !(min <= v && v <= max) {
        return Err(invalid(
            e.start,
            format!("{} = {v} is out of bounds ({min}, {max})", e.local),
        ));
    }
    check_float_attr(e, "minusError")?;
    check_float_attr(e, "plusError")?;
    Ok(v)
}

/// An integer attribute ObsPy converts with ``int()`` (raising).
fn check_int_attr(e: &Elem<'_>, name: &str) -> Result<()> {
    if let Some(v) = e.attr_ref(name)? {
        match py_int(&v) {
            Num::Ok(_) => {}
            Num::Invalid => {
                return Err(invalid(e.start, format!("{name}={v:?} is not an integer")));
            }
            Num::Unsure => return Err(unsupported(e.start, format!("{name}: unusual integer"))),
        }
    }
    Ok(())
}

/// An item of ``_read_floattype_list``: ``cls(float(elem.text))``
/// (raising, also for NaN, which is outside the class's bounds), and the
/// integer attribute `number` (``number`` or ``i``).
fn list_float(x: &mut Xml<'_>, e: &Elem<'_>, number: &str) -> Result<f64> {
    check_int_attr(e, number)?;
    match x.text(e)?.as_deref().map(py_float) {
        Some(Num::Ok(v)) if !v.is_nan() => Ok(v),
        Some(Num::Unsure) => Err(unsupported(
            e.start,
            format!("{}: non-ASCII number", e.local),
        )),
        _ => Err(invalid(e.start, format!("{} is not a number", e.local))),
    }
}

/// Call `f` on the first child named `name` (others skipped).
struct First(Vec<&'static str>);

impl First {
    fn new() -> Self {
        Self(Vec::new())
    }

    /// Whether `e` is the first FDSN child named `name` seen.
    fn take(&mut self, e: &Elem<'_>, name: &'static str) -> bool {
        if e.is(name) && !self.0.contains(&name) {
            self.0.push(name);
            true
        } else {
            false
        }
    }
}

/// The text of the first child `name` of `e`, as ``_tag2obj(e, name,
/// str)`` (``None`` without one).
fn child_str(x: &mut Xml<'_>, e: &Elem<'_>, name: &'static str) -> Result<Option<String>> {
    let mut out = None;
    let mut first = First::new();
    x.children(e, |x, c| {
        if first.take(&c, name) {
            out = Some(tag_str(x, &c)?);
            Ok(())
        } else {
            x.skip(&c)
        }
    })?;
    Ok(out)
}

/// A code attribute (required, stripped as ObsPy does).
fn code(e: &Elem<'_>, name: &str) -> Result<String> {
    match e.attr(name)? {
        None => Err(invalid(e.start, format!("<{}> without {name}", e.local))),
        Some(v) => Ok(py_strip(&v).to_owned()),
    }
}

// --------------------------------------------------------------------------
// responses
// --------------------------------------------------------------------------

/// ``Zero``/``Pole``: ``Real`` and ``Imaginary`` are required elements;
/// a missing value is 0 unless both are.
fn pole_or_zero(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<C> {
    let mut first = First::new();
    let (mut re, mut im) = (None, None);
    let (mut has_re, mut has_im) = (false, false);
    x.children(e, |x, c| {
        if first.take(&c, "Real") {
            has_re = true;
            re = tag_float(x, &c)?;
        } else if first.take(&c, "Imaginary") {
            has_im = true;
            im = tag_float(x, &c)?;
        } else {
            x.skip(&c)?;
        }
        Ok(())
    })?;
    if !(has_re && has_im) {
        return Err(invalid(
            e.start,
            format!("{} without Real or Imaginary", e.local),
        ));
    }
    if re.is_none() && im.is_none() {
        return Err(invalid(e.start, format!("{} without a value", e.local)));
    }
    // (``real or 0``: a missing value or a zero of either sign is +0.)
    let value = |v: Option<f64>| v.filter(|v| *v != 0.0).unwrap_or(0.0);
    Ok(C::new(value(re), value(im)))
}

/// The parts of a stage's filter element (``PolesZeros``, ...).
struct Parsed {
    filter: Filter,
    input_units: Option<String>,
    output_units: Option<String>,
}

/// ``InputUnits``/``OutputUnits``: the ``Name`` (``None`` without one).
fn units(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<Option<String>> {
    child_str(x, e, "Name")
}

/// The polynomial fields ObsPy reads (``Polynomial`` stages and
/// ``InstrumentPolynomial``), checked; the coefficients.
fn polynomial_child(
    x: &mut Xml<'_>,
    c: &Elem<'_>,
    first: &mut First,
    coefficients: &mut Vec<f64>,
) -> Result<bool> {
    if first.take(c, "FrequencyLowerBound") || first.take(c, "FrequencyUpperBound") {
        floattype(x, c)?;
    } else if c.is("Coefficient") {
        coefficients.push(list_float(x, c, "number")?);
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// The transfer function types of poles and zeros and of coefficients
/// (radians, hertz, digital).
const PZ_TYPES: [&str; 3] = [
    "LAPLACE (RADIANS/SECOND)",
    "LAPLACE (HERTZ)",
    "DIGITAL (Z-TRANSFORM)",
];
const CF_TYPES: [&str; 3] = ["ANALOG (RADIANS/SECOND)", "ANALOG (HERTZ)", "DIGITAL"];

/// A transfer function type as ObsPy's permissive setters read it
/// (``PolesZerosResponseStage.pz_transfer_function_type``, ...).
fn transfer_type(
    e: &Elem<'_>,
    value: Option<&str>,
    analog: &str,
    radian: &str,
    names: [&str; 3],
) -> Result<String> {
    let Some(value) = value else {
        return Err(invalid(
            e.start,
            format!("{} without a transfer function type", e.local),
        ));
    };
    if !value.is_ascii() {
        return Err(unsupported(e.start, "non-ASCII transfer function type"));
    }
    let v = value.to_ascii_lowercase();
    let k = if v.contains(analog) {
        if v.contains(radian) {
            0
        } else if v.contains("hertz") || v.contains("hz") {
            1
        } else {
            return Err(invalid(
                e.start,
                format!("transfer function type {value:?}"),
            ));
        }
    } else if v.contains("digital") {
        2
    } else {
        return Err(invalid(
            e.start,
            format!("transfer function type {value:?}"),
        ));
    };
    Ok(names[k].to_owned())
}

fn filter(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<Parsed> {
    let mut first = First::new();
    let (mut input_units, mut output_units) = (None, None);
    let mut transfer = None;
    let (mut a0, mut nf) = (None, None);
    let (mut zeros, mut poles) = (Vec::new(), Vec::new());
    let (mut numerator, mut denominator) = (Vec::new(), Vec::new());
    let (mut lf, mut la, mut lp) = (Vec::new(), Vec::new(), Vec::new());
    let mut symmetry = None;
    let mut coefficients = Vec::new();
    let kind = e.local;
    x.children(e, |x, c| {
        if first.take(&c, "InputUnits") {
            input_units = units(x, &c)?;
        } else if first.take(&c, "OutputUnits") {
            output_units = units(x, &c)?;
        } else if kind == "PolesZeros" {
            if first.take(&c, "PzTransferFunctionType") {
                transfer = Some(tag_str(x, &c)?);
            } else if first.take(&c, "NormalizationFactor") {
                a0 = Some(tag_float(x, &c)?);
            } else if first.take(&c, "NormalizationFrequency") {
                nf = Some(floattype(x, &c)?);
            } else if c.is("Zero") {
                zeros.push(pole_or_zero(x, &c)?);
            } else if c.is("Pole") {
                poles.push(pole_or_zero(x, &c)?);
            } else {
                x.skip(&c)?;
            }
        } else if kind == "Coefficients" {
            if first.take(&c, "CfTransferFunctionType") {
                transfer = Some(tag_str(x, &c)?);
            } else if c.is("Numerator") {
                numerator.push(list_float(x, &c, "number")?);
            } else if c.is("Denominator") {
                denominator.push(list_float(x, &c, "number")?);
            } else {
                x.skip(&c)?;
            }
        } else if kind == "ResponseList" {
            if c.is("ResponseListElement") {
                let mut f = First::new();
                let mut v = [None; 3];
                x.children(&c, |x, g| {
                    for (k, (name, bound)) in [
                        ("Frequency", f64::INFINITY),
                        ("Amplitude", f64::INFINITY),
                        ("Phase", 360.0),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        if f.take(&g, name) {
                            v[k] = Some(floattype_in(x, &g, -bound, bound)?);
                            return Ok(());
                        }
                    }
                    x.skip(&g)
                })?;
                let [Some(fr), Some(am), Some(ph)] = v else {
                    return Err(invalid(c.start, "ResponseListElement without a value"));
                };
                lf.push(fr);
                la.push(am);
                lp.push(ph);
            } else {
                x.skip(&c)?;
            }
        } else if kind == "FIR" {
            if first.take(&c, "Symmetry") {
                symmetry = Some(tag_str(x, &c)?);
            } else if c.is("NumeratorCoefficient") {
                coefficients.push(list_float(x, &c, "i")?);
            } else {
                x.skip(&c)?;
            }
        } else if !polynomial_child(x, &c, &mut first, &mut coefficients)? {
            x.skip(&c)?;
        }
        Ok(())
    })?;
    let filter = match kind {
        "PolesZeros" => {
            let transfer = transfer_type(e, transfer.as_deref(), "laplace", "radian", PZ_TYPES)?;
            // Without a factor (missing or not a number), ObsPy 1.5
            // calculates one from the poles and zeros with numpy, or raises.
            let Some(a0) = a0.flatten() else {
                return Err(unsupported(
                    e.start,
                    "PolesZeros without a NormalizationFactor (ObsPy calculates it)",
                ));
            };
            let Some(nf) = nf else {
                return Err(invalid(
                    e.start,
                    "PolesZeros without NormalizationFrequency",
                ));
            };
            Filter::PolesZeros {
                transfer,
                normalization_factor: a0,
                normalization_frequency: nf,
                zeros,
                poles,
            }
        }
        "Coefficients" => Filter::Coefficients {
            transfer: transfer_type(e, transfer.as_deref(), "analog", "rad", CF_TYPES)?,
            numerator,
            denominator,
        },
        "ResponseList" => Filter::List {
            frequency: lf,
            amplitude: la,
            phase: lp,
        },
        "FIR" => Filter::Fir {
            symmetry,
            coefficients,
        },
        _ => Filter::Polynomial { coefficients },
    };
    Ok(Parsed {
        filter,
        input_units,
        output_units,
    })
}

/// The filter elements in ObsPy's order of precedence.
const FILTERS: [&str; 5] = [
    "PolesZeros",
    "Coefficients",
    "ResponseList",
    "FIR",
    "Polynomial",
];

fn stage(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<Option<Stage>> {
    let number = match e.attr("number")?.as_deref().map(py_int) {
        Some(Num::Ok(v)) => Some(v),
        Some(Num::Unsure) => return Err(unsupported(e.start, "unusual stage number")),
        _ => None,
    };
    let mut first = First::new();
    let (mut gain, mut gain_frequency) = (None, None);
    let mut decimation = Decimation::default();
    let mut filters: [Option<Parsed>; 5] = [None, None, None, None, None];
    let (_, nodes) = x.children(e, |x, c| {
        if first.take(&c, "StageGain") {
            let mut f = First::new();
            x.children(&c, |x, g| {
                if f.take(&g, "Value") {
                    gain = tag_float(x, &g)?;
                } else if f.take(&g, "Frequency") {
                    gain_frequency = tag_float(x, &g)?;
                } else {
                    x.skip(&g)?;
                }
                Ok(())
            })?;
            return Ok(());
        }
        if first.take(&c, "Decimation") {
            let mut f = First::new();
            x.children(&c, |x, g| {
                if f.take(&g, "InputSampleRate") {
                    decimation.input_rate = Some(floattype(x, &g)?);
                } else if f.take(&g, "Factor") {
                    decimation.factor = tag_int(x, &g)?;
                } else if f.take(&g, "Offset") {
                    decimation.offset = tag_int(x, &g)?;
                } else if f.take(&g, "Delay") {
                    decimation.delay = Some(floattype(x, &g)?);
                } else if f.take(&g, "Correction") {
                    decimation.correction = Some(floattype(x, &g)?);
                } else {
                    x.skip(&g)?;
                }
                Ok(())
            })?;
            return Ok(());
        }
        for (k, name) in FILTERS.into_iter().enumerate() {
            if first.take(&c, name) {
                filters[k] = Some(filter(x, &c)?);
                return Ok(());
            }
        }
        x.skip(&c)
    })?;
    if nodes == 0 {
        // ``if not len(stage): continue``, whatever its number
        return Ok(None);
    }
    let number = number.ok_or_else(|| invalid(e.start, "Stage without an integer number"))?;
    let (filter, input_units, output_units) = match filters.into_iter().flatten().next() {
        Some(p) => (p.filter, p.input_units, p.output_units),
        None if gain.is_some() && gain_frequency.is_some() => (Filter::Gain, None, None),
        None => {
            return Err(invalid(
                e.start,
                "Could not find a valid Response Stage Type.",
            ));
        }
    };
    Ok(Some(Stage {
        number,
        gain,
        gain_frequency,
        decimation,
        input_units,
        output_units,
        filter,
    }))
}

/// ``Response._attempt_to_fix_units``: units of gain-only stages from
/// their neighbours, and of the first stage from the sensitivity.
fn fix_units(r: &mut Response) {
    let truthy = |u: &Option<String>| u.as_deref().is_some_and(|s| !s.is_empty());
    if let Some(s) = &r.sensitivity
        && let Some(first) = r.stages.first_mut()
        && first.input_units.is_none()
    {
        first.input_units.clone_from(&s.input_units);
    }
    if r.stages.len() >= 2 && r.stages[0].output_units.is_none() {
        r.stages[0].output_units = r.stages[1].input_units.clone();
    }
    let mut previous: Option<String> = None;
    for s in &mut r.stages {
        if matches!(s.filter, Filter::Gain)
            && !truthy(&s.input_units)
            && !truthy(&s.output_units)
            && truthy(&previous)
        {
            s.input_units.clone_from(&previous);
            s.output_units.clone_from(&previous);
        }
        previous.clone_from(&s.output_units);
    }
    let mut previous: Option<String> = None;
    for s in r.stages.iter_mut().rev() {
        if matches!(s.filter, Filter::Gain)
            && !truthy(&s.input_units)
            && !truthy(&s.output_units)
            && truthy(&previous)
        {
            s.input_units.clone_from(&previous);
            s.output_units.clone_from(&previous);
        }
        previous.clone_from(&s.input_units);
    }
}

fn response(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<Response> {
    let mut out = Response::default();
    let mut first = First::new();
    x.children(e, |x, c| {
        if first.take(&c, "InstrumentSensitivity") {
            let mut f = First::new();
            let mut s = Sensitivity {
                value: None,
                frequency: None,
                input_units: None,
                output_units: None,
            };
            x.children(&c, |x, g| {
                if f.take(&g, "Value") {
                    s.value = tag_float(x, &g)?;
                } else if f.take(&g, "Frequency") {
                    s.frequency = tag_float(x, &g)?;
                } else if f.take(&g, "InputUnits") {
                    s.input_units = units(x, &g)?;
                } else if f.take(&g, "OutputUnits") {
                    s.output_units = units(x, &g)?;
                } else {
                    x.skip(&g)?;
                }
                Ok(())
            })?;
            out.sensitivity = Some(s);
        } else if first.take(&c, "InstrumentPolynomial") {
            let mut f = First::new();
            let mut coefficients = Vec::new();
            x.children(&c, |x, g| {
                if f.take(&g, "InputUnits") {
                    out.polynomial_units[0] = units(x, &g)?;
                } else if f.take(&g, "OutputUnits") {
                    out.polynomial_units[1] = units(x, &g)?;
                } else if !polynomial_child(x, &g, &mut f, &mut coefficients)? {
                    x.skip(&g)?;
                }
                Ok(())
            })?;
            out.polynomial = coefficients;
        } else if c.is("Stage") {
            if let Some(s) = stage(x, &c)? {
                out.stages.push(s);
            }
        } else {
            x.skip(&c)?;
        }
        Ok(())
    })?;
    fix_units(&mut out);
    Ok(out)
}

// --------------------------------------------------------------------------
// channels, stations, networks
// --------------------------------------------------------------------------

/// A station with its channels and their responses.
#[derive(Debug, Default)]
struct StationOut {
    station: Option<Station>,
    channels: Vec<Channel>,
    responses: Vec<Response>,
    dropped: Vec<Dropped>,
    noted: Vec<(String, String, String)>,
}

/// The ``startDate`` and ``endDate`` of `e`, whose code is `of`. A text that is
/// no time of the format is none, and noted.
fn epoch(
    e: &Elem<'_>,
    of: impl Fn() -> String,
    noted: &mut Vec<(String, String, String)>,
) -> Result<[Option<i128>; 2]> {
    let mut out = [None; 2];
    for (time, name) in out.iter_mut().zip(["startDate", "endDate"]) {
        if let Some(text) = e.attr(name)? {
            *time = parse_utc(&text);
            if time.is_none() {
                noted.push((name.to_owned(), text, of()));
            }
        }
    }
    Ok(out)
}

/// The coordinates of a station (the first three) and a channel: element,
/// unit and bound (``Latitude``, ``Longitude``, ``Distance``).
pub const COORDINATES: [(&str, &str, f64); 4] = [
    ("Latitude", "DEGREES", 90.0),
    ("Longitude", "DEGREES", 180.0),
    ("Elevation", "METERS", f64::INFINITY),
    ("Depth", "METERS", f64::INFINITY),
];

/// The orientation and sampling rate of a channel: element, unit and bounds.
pub const CHANNEL_VALUES: [(&str, &str, f64, f64); 3] = [
    ("Azimuth", "DEGREES", 0.0, 360.0),
    ("Dip", "DEGREES", -90.0, 90.0),
    ("SampleRate", "SAMPLES/S", f64::NEG_INFINITY, f64::INFINITY),
];

fn channel(
    x: &mut Xml<'_>,
    e: &Elem<'_>,
    out: &mut StationOut,
    station: usize,
    station_code: Option<&str>,
) -> Result<Option<usize>> {
    if e.attr_count()? == 0 {
        // ObsPy skips channels without attributes.
        x.skip(e)?;
        return Ok(None);
    }
    let location_raw = e.attr("locationCode")?;
    let code_raw = e.attr("code")?;
    let id = || {
        [station_code, location_raw.as_deref(), code_raw.as_deref()]
            .map(Option::unwrap_or_default)
            .join(".")
    };
    let [start, end] = epoch(e, id, &mut out.noted)?;
    let mut first = First::new();
    let mut coords = [None; 4];
    let mut values = [f64::NAN; 3];
    let mut resp = None;
    x.children(e, |x, c| {
        for (k, (name, _, bound)) in COORDINATES.into_iter().enumerate() {
            if first.take(&c, name) {
                coords[k] = Some(floattype_in(x, &c, -bound, bound)?);
                return Ok(());
            }
        }
        for (value, (name, _, low, high)) in values.iter_mut().zip(CHANNEL_VALUES) {
            if first.take(&c, name) {
                *value = floattype_in(x, &c, low, high)?;
                return Ok(());
            }
        }
        if first.take(&c, "Response") {
            resp = Some(response(x, &c)?);
            Ok(())
        } else {
            x.skip(&c)
        }
    })?;
    let [
        Some(latitude),
        Some(longitude),
        Some(elevation),
        Some(depth),
    ] = coords
    else {
        out.dropped.push(Dropped {
            location: location_raw,
            code: code_raw,
            station_code: station_code.map(str::to_owned),
        });
        return Ok(None);
    };
    let strip = |v: Option<String>, name: &str| -> Result<String> {
        let v = v.ok_or_else(|| invalid(e.start, format!("Channel without {name}")))?;
        Ok(py_strip(&v).to_owned())
    };
    let code = strip(code_raw, "code")?;
    let location = strip(location_raw, "locationCode")?;
    let response = resp.map(|r| {
        out.responses.push(r);
        out.responses.len() - 1
    });
    out.channels.push(Channel {
        code,
        location,
        start,
        end,
        latitude,
        longitude,
        elevation,
        depth,
        azimuth: values[0],
        dip: values[1],
        sample_rate: values[2],
        station,
        response,
    });
    Ok(Some(out.channels.len() - 1))
}

/// A station element (`e` just read by `x`); `network` is its network's
/// index. Channel and response indices are local to the station.
fn station(x: &mut Xml<'_>, e: &Elem<'_>, network: usize) -> Result<StationOut> {
    let mut out = StationOut::default();
    let code_raw = e.attr("code")?;
    let code = code(e, "code")?;
    let [start, end_time] = epoch(e, || code.clone(), &mut out.noted)?;
    let mut first = First::new();
    let mut coords = [None; 3];
    let mut site = None;
    let mut children = Vec::new();
    let mut child_channels = Vec::new();
    let (end, _) = x.children(e, |x, c| {
        for (k, (name, _, bound)) in COORDINATES[..3].iter().copied().enumerate() {
            if first.take(&c, name) {
                coords[k] = Some(floattype_in(x, &c, -bound, bound)?);
                return Ok(());
            }
        }
        if c.is("Channel") {
            let k = channel(x, &c, &mut out, 0, code_raw.as_deref())?;
            children.push(c.start..x.position());
            child_channels.push(k);
        } else if first.take(&c, "Site") {
            site = Some(child_str(x, &c, "Name")?);
        } else {
            x.skip(&c)?;
        }
        Ok(())
    })?;
    let [Some(latitude), Some(longitude), Some(elevation)] = coords else {
        return Err(invalid(
            e.start,
            "Station without Latitude, Longitude or Elevation",
        ));
    };
    let Some(site_name) = site else {
        return Err(invalid(e.start, "Station without Site"));
    };
    out.station = Some(Station {
        code,
        start,
        end: end_time,
        latitude,
        longitude,
        elevation,
        site_name,
        element: e.start..end,
        network,
        channels: 0..out.channels.len(),
        children,
        child_channels,
    });
    Ok(out)
}

/// A station read now, or one to read later (in parallel).
enum Slot {
    Done(Box<StationOut>),
    Later {
        span: Range<usize>,
        /// The bindings around the station (shared by the stations of a
        /// network; its own are read again with it).
        bindings: Arc<[Binding]>,
    },
}

fn network(
    x: &mut Xml<'_>,
    e: &Elem<'_>,
    index: usize,
    later: bool,
    slots: &mut Vec<Slot>,
    noted: &mut Vec<(String, String, String)>,
) -> Result<Network> {
    let code = code(e, "code")?;
    let [start, end_time] = epoch(e, || code.clone(), noted)?;
    let first_slot = slots.len();
    let mut outer: Option<Arc<[Binding]>> = None;
    let (end, _) = x.children(e, |x, c| {
        if c.is("Station") {
            if later {
                let bindings = outer
                    .get_or_insert_with(|| x.outer_bindings().into())
                    .clone();
                x.skip_raw(&c)?;
                slots.push(Slot::Later {
                    span: c.start..x.position(),
                    bindings,
                });
            } else {
                slots.push(Slot::Done(Box::new(station(x, &c, index)?)));
            }
        } else {
            x.skip(&c)?;
        }
        Ok(())
    })?;
    Ok(Network {
        code,
        start,
        end: end_time,
        element: e.start..end,
        stations: first_slot..slots.len(),
    })
}

/// Whether `uri` matches ObsPy's ``{http://www.fdsn.org/xml/station/[0-9]+}``
/// (``.`` matching any character).
fn stationxml_namespace(uri: &str) -> bool {
    let pattern = "http://www.fdsn.org/xml/station/".as_bytes();
    let b = uri.as_bytes();
    b.len() > pattern.len()
        && pattern.iter().zip(b).all(|(p, c)| *p == b'.' || p == c)
        && b[pattern.len()..].iter().all(u8::is_ascii_digit)
}

/// Read `text` (see [`seis_xml::decode`]); stations are read in parallel when
/// `parallel` is set (on the current rayon pool), with the same result.
pub fn parse(text: &str, parallel: bool) -> Result<Document> {
    check_document::<ErrorKind>(text)?;
    match parse_with(text, parallel) {
        // (The first error in document order, whatever the thread count.)
        Err(_) if parallel => parse_with(text, false),
        other => other,
    }
}

fn parse_with(text: &str, parallel: bool) -> Result<Document> {
    let mut x = Xml::new(text);
    // Raw white space between `at` and the reader's position.
    let blank = |x: &Xml<'_>, at: usize| {
        text.as_bytes()[at..x.position()]
            .iter()
            .all(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
    };
    let root = loop {
        let at = x.position();
        match x.token()? {
            Tok::Decl(_, version) if at == 0 => {
                if version.as_deref() != Some("1.0") {
                    return Err(unsupported(0, "XML version other than 1.0"));
                }
            }
            Tok::DocType => return Err(unsupported(at, "DTDs are not supported")),
            Tok::Node => {}
            Tok::Text(_) if blank(&x, at) => {}
            Tok::Start(e) => break e,
            _ => return Err(Error::new(ErrorKind::Malformed, at, "no root element")),
        }
    };
    let uri = x.namespace(&root)?;
    if !(root.local.starts_with("FDSNStationXML") && stationxml_namespace(&uri)) {
        return Err(Error::new(
            ErrorKind::NotStationXml,
            root.start,
            "the root is not an FDSNStationXML element of FDSN's namespace",
        ));
    }
    if !root.own {
        return Err(unsupported(root.start, format!("namespace {uri:?}")));
    }
    let mut doc = Document::default();
    let mut slots = Vec::new();
    let mut networks = Vec::new();
    x.children(&root, |x, c| {
        if c.is("Network") {
            let index = networks.len();
            let read = network(x, &c, index, parallel, &mut slots, &mut doc.noted)?;
            networks.push(read);
            Ok(())
        } else {
            x.skip(&c)
        }
    })?;
    loop {
        let at = x.position();
        match x.token()? {
            Tok::Eof => break,
            Tok::Node => {}
            Tok::Text(_) if blank(&x, at) => {}
            _ => {
                return Err(Error::new(
                    ErrorKind::Malformed,
                    at,
                    "content after the root element",
                ));
            }
        }
    }
    // Stations not read yet, in parallel (each from its own byte range).
    let network_of: Vec<usize> = networks
        .iter()
        .enumerate()
        .flat_map(|(i, n)| std::iter::repeat_n(i, n.stations.len()))
        .collect();
    let read = |(k, slot): (usize, Slot)| -> Result<StationOut> {
        match slot {
            Slot::Done(s) => Ok(*s),
            Slot::Later { span, bindings } => {
                let mut y = Xml::part(&text[span.clone()], span.start, bindings.to_vec(), 2);
                let Tok::Start(e) = y.token()? else {
                    unreachable!("a station starts its range");
                };
                station(&mut y, &e, network_of[k])
            }
        }
    };
    let outs: Vec<StationOut> = if parallel {
        slots
            .into_par_iter()
            .enumerate()
            .map(read)
            .collect::<Result<_>>()?
    } else {
        slots
            .into_iter()
            .enumerate()
            .map(read)
            .collect::<Result<_>>()?
    };
    // Assemble with global indices.
    for out in outs {
        let mut s = out.station.expect("a station");
        let station_index = doc.stations.len();
        let (c0, r0) = (doc.channels.len(), doc.responses.len());
        s.channels = c0..c0 + out.channels.len();
        for k in s.child_channels.iter_mut().flatten() {
            *k += c0;
        }
        doc.channels.extend(out.channels.into_iter().map(|mut c| {
            c.station = station_index;
            c.response = c.response.map(|r| r + r0);
            c
        }));
        doc.responses.extend(out.responses);
        doc.dropped.extend(out.dropped);
        doc.noted.extend(out.noted);
        doc.stations.push(s);
    }
    doc.networks = networks;
    Ok(doc)
}
