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

use aseis_response::model::C;
use rayon::prelude::*;

use crate::error::{Error, ErrorKind, Result};
use crate::model::{
    Channel, Decimation, Document, Dropped, Filter, Network, Place, Response, Sensitivity, Stage,
    Station,
};
use crate::text::{Num, py_email, py_float, py_int, py_phone, py_strip};
use crate::time::Time;
use crate::xml::{Binding, Elem, Tok, Xml};

fn invalid(at: usize, msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::Invalid, at, msg)
}

fn unsupported(at: usize, msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, at, msg)
}

// --------------------------------------------------------------------------
// decoding
// --------------------------------------------------------------------------

/// The declared encoding of `bytes` (from an XML declaration at the start).
fn declared_encoding(bytes: &[u8]) -> Option<String> {
    if !bytes.starts_with(b"<?xml") {
        return None;
    }
    let end = bytes.windows(2).position(|w| w == b"?>")?;
    let decl = std::str::from_utf8(&bytes[..end]).ok()?;
    let i = decl.find("encoding")?;
    let rest = decl[i + "encoding".len()..]
        .trim_start()
        .strip_prefix('=')?
        .trim_start();
    let quote = rest.chars().next().filter(|c| *c == '"' || *c == '\'')?;
    let value = &rest[1..];
    Some(value[..value.find(quote)?].to_ascii_lowercase())
}

/// `bytes` as text, decoded as lxml would decode it: UTF-8 (the default),
/// ISO-8859-1 (which IRIS's web services declare) or ASCII. A UTF-8 byte
/// order mark is skipped.
pub fn decode(bytes: &[u8]) -> Result<Cow<'_, str>> {
    if bytes.starts_with(&[0xfe, 0xff]) || bytes.starts_with(&[0xff, 0xfe]) {
        return Err(unsupported(0, "UTF-16 documents are not supported"));
    }
    let bytes = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    if bytes.starts_with(&[0xef, 0xbb, 0xbf]) {
        // (Character data before the root, which quick-xml would skip.)
        return Err(Error::new(
            ErrorKind::Malformed,
            0,
            "a second byte order mark",
        ));
    }
    let utf8 = || {
        std::str::from_utf8(bytes)
            .map(Cow::Borrowed)
            .map_err(|e| Error::new(ErrorKind::Malformed, e.valid_up_to(), "invalid UTF-8"))
    };
    match declared_encoding(bytes).as_deref() {
        None | Some("utf-8" | "utf8") => utf8(),
        Some("iso-8859-1" | "iso8859-1" | "iso_8859-1" | "latin-1" | "latin1" | "l1") => {
            Ok(if bytes.is_ascii() {
                // (ASCII is valid UTF-8.)
                utf8()?
            } else {
                Cow::Owned(bytes.iter().map(|&b| char::from(b)).collect())
            })
        }
        Some("us-ascii" | "ascii") if bytes.is_ascii() => utf8(),
        Some(other) => Err(unsupported(
            0,
            format!("encoding {other:?} is not supported"),
        )),
    }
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

// --------------------------------------------------------------------------
// elements aseis does not keep, checked where ObsPy's reader raises
// --------------------------------------------------------------------------

/// ``Identifier``: ObsPy concatenates ``type`` and the text (raising
/// without text) and warns on what is not a URI.
fn check_identifier(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<()> {
    let scheme = e.attr("type")?;
    let text = x.text(e)?;
    let uri = match (scheme, text) {
        (Some(_), None) => return Err(invalid(e.start, "Identifier without text")),
        (Some(s), Some(t)) => format!("{s}:{t}"),
        (None, t) => t.map(Cow::into_owned).unwrap_or_default(),
    };
    if is_uri(&uri) {
        Ok(())
    } else {
        Err(unsupported(
            e.start,
            "Identifier is not a URI (ObsPy warns)",
        ))
    }
}

/// ``_is_valid_uri``: a scheme and a path, neither blank.
fn is_uri(uri: &str) -> bool {
    let blank = |s: &str| py_strip(s).is_none_or(str::is_empty);
    matches!(uri.split_once(':'), Some((s, p)) if !blank(s) && !blank(p))
}

/// The ``sourceID`` attribute of a network, station or channel: ObsPy
/// warns when it is not a URI.
fn check_source_id(e: &Elem<'_>) -> Result<()> {
    match e.attr_ref("sourceID")? {
        Some(v) if !v.is_empty() && !is_uri(&v) => {
            Err(unsupported(e.start, "sourceID is not a URI (ObsPy warns)"))
        }
        _ => Ok(()),
    }
}

/// ``Person`` (``Contact``, ``Author``): e-mails and phone numbers must
/// match ObsPy's patterns.
fn check_person(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<()> {
    x.children(e, |x, c| {
        if c.is("Email") {
            let t = tag_str(x, &c)?;
            match py_email(&t) {
                Some(true) => Ok(()),
                Some(false) => Err(invalid(c.start, "Email does not match ObsPy's pattern")),
                None => Err(unsupported(c.start, "non-ASCII Email")),
            }
        } else if c.is("Phone") {
            let number = child_str(x, &c, "PhoneNumber")?;
            if number.as_deref().is_some_and(py_phone) {
                Ok(())
            } else {
                Err(invalid(
                    c.start,
                    "PhoneNumber does not match ObsPy's pattern",
                ))
            }
        } else {
            x.skip(&c)
        }
    })
    .map(|_| ())
}

/// ``Operator``: ``Agency`` is required.
fn check_operator(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<()> {
    let mut agency = None;
    x.children(e, |x, c| {
        if c.is("Agency") && agency.is_none() {
            agency = Some(x.text(&c)?.is_some());
            Ok(())
        } else if c.is("Contact") {
            check_person(x, &c)
        } else {
            x.skip(&c)
        }
    })?;
    if agency == Some(true) {
        Ok(())
    } else {
        Err(invalid(e.start, "Operator without an Agency"))
    }
}

/// ``Comment``: a negative ``id`` is refused; authors are persons.
fn check_comment(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<()> {
    if let Some(id) = e.attr("id")? {
        match py_int(&id) {
            Num::Ok(v) if v < 0 => return Err(invalid(e.start, "negative Comment id")),
            Num::Unsure => return Err(unsupported(e.start, "Comment id: an unusual integer")),
            _ => {}
        }
    }
    x.children(e, |x, c| {
        if c.is("Author") {
            check_person(x, &c)
        } else {
            x.skip(&c)
        }
    })
    .map(|_| ())
}

/// Equipment: ObsPy converts every ``CalibrationDate`` (checked by the
/// caller with ``UTCDateTime``).
fn check_equipment(x: &mut Xml<'_>, e: &Elem<'_>, times: &mut Vec<String>) -> Result<()> {
    x.children(e, |x, c| {
        if c.is("CalibrationDate") {
            match x.text(&c)? {
                Some(t) => times.push(t.into_owned()),
                None => return Err(invalid(c.start, "CalibrationDate without a date")),
            }
            Ok(())
        } else {
            x.skip(&c)
        }
    })
    .map(|_| ())
}

/// ``DataAvailability``: spans need ``start``, ``end`` and
/// ``numberSegments``, and an ``Extent`` if there are spans.
fn check_availability(x: &mut Xml<'_>, e: &Elem<'_>, times: &mut Vec<String>) -> Result<()> {
    let mut extent = false;
    let mut spans = false;
    let mut first = First::new();
    let mut pending = Vec::new();
    x.children(e, |x, c| {
        if first.take(&c, "Extent") {
            extent = true;
            for name in ["start", "end"] {
                if let Some(t) = c.attr(name)? {
                    pending.push(t);
                }
            }
        } else if c.is("Span") {
            spans = true;
            for name in ["start", "end"] {
                match c.attr(name)? {
                    Some(t) => pending.push(t),
                    None => return Err(invalid(c.start, format!("Span without {name}"))),
                }
            }
            match c.attr("numberSegments")?.as_deref().map(py_int) {
                Some(Num::Ok(_)) => {}
                Some(Num::Unsure) => return Err(unsupported(c.start, "unusual numberSegments")),
                _ => return Err(invalid(c.start, "Span without an integer numberSegments")),
            }
            if let Some(t) = c.attr("maximumTimeTear")? {
                match py_float(&t) {
                    Num::Ok(_) => {}
                    Num::Invalid => {
                        return Err(invalid(c.start, "maximumTimeTear is not a number"));
                    }
                    Num::Unsure => return Err(unsupported(c.start, "non-ASCII maximumTimeTear")),
                }
            }
        }
        x.skip(&c)
    })?;
    if spans && !extent {
        return Err(invalid(
            e.start,
            "DataAvailability with spans but no Extent",
        ));
    }
    times.extend(pending);
    Ok(())
}

/// A count ObsPy refuses when negative (``TotalNumberStations``, ...).
fn check_count(x: &mut Xml<'_>, e: &Elem<'_>) -> Result<()> {
    match tag_int(x, e)? {
        Some(v) if v < 0 => Err(invalid(e.start, format!("negative {}", e.local))),
        _ => Ok(()),
    }
}

/// The checks of ``_read_base_node`` (identifiers, comments,
/// availability) for a child `c`; `Ok(false)` if `c` is not one of them.
fn base_child(
    x: &mut Xml<'_>,
    c: &Elem<'_>,
    times: &mut Vec<String>,
    avail: &mut bool,
) -> Result<bool> {
    if c.is("Identifier") {
        check_identifier(x, c)?;
    } else if c.is("Comment") {
        check_comment(x, c)?;
    } else if c.is("DataAvailability") && !*avail {
        *avail = true;
        check_availability(x, c, times)?;
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// A code attribute (required, stripped as ObsPy does).
fn code(e: &Elem<'_>, name: &str) -> Result<String> {
    match e.attr(name)? {
        None => Err(invalid(e.start, format!("<{}> without {name}", e.local))),
        Some(v) => match py_strip(&v) {
            Some(s) => Ok(s.to_owned()),
            None => Err(unsupported(e.start, format!("non-ASCII {name}"))),
        },
    }
}

fn place(e: &Elem<'_>, end: usize) -> Place {
    Place {
        element: e.start..end,
        tag: e.start..e.tag_end,
        qname: e.qname.to_owned(),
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
        Some(Num::Ok(v)) => v,
        Some(Num::Unsure) => return Err(unsupported(e.start, "unusual stage number")),
        _ => return Err(invalid(e.start, "Stage without an integer number")),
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
        // ``if not len(stage): continue``
        return Ok(None);
    }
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
            };
            x.children(&c, |x, g| {
                if f.take(&g, "Value") {
                    s.value = tag_float(x, &g)?;
                } else if f.take(&g, "Frequency") {
                    s.frequency = tag_float(x, &g)?;
                } else if f.take(&g, "InputUnits") {
                    s.input_units = units(x, &g)?;
                } else {
                    x.skip(&g)?;
                }
                Ok(())
            })?;
            out.sensitivity = Some(s);
        } else if first.take(&c, "InstrumentPolynomial") {
            out.polynomial = true;
            let mut f = First::new();
            let mut coefficients = Vec::new();
            x.children(&c, |x, g| {
                if !polynomial_child(x, &g, &mut f, &mut coefficients)? {
                    x.skip(&g)?;
                }
                Ok(())
            })?;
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
    times: Vec<String>,
}

/// Coordinates and their bounds (``Latitude``, ``Longitude``, ``Distance``).
const COORDINATES: [(&str, f64); 4] = [
    ("Latitude", 90.0),
    ("Longitude", 180.0),
    ("Elevation", f64::INFINITY),
    ("Depth", f64::INFINITY),
];

/// The equipment elements ObsPy reads with ``find`` (first only) and
/// ``findall`` (``Equipment``).
const EQUIPMENT_ONCE: [&str; 3] = ["Sensor", "PreAmplifier", "DataLogger"];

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
    check_source_id(e)?;
    let start = Time::of(e.attr("startDate")?.as_deref());
    let end_time = Time::of(e.attr("endDate")?.as_deref());
    let mut first = First::new();
    let mut coords = [None; 4];
    let (mut azimuth, mut dip, mut rate) = (f64::NAN, f64::NAN, f64::NAN);
    let mut resp = None;
    let mut avail = false;
    let mut times = Vec::new();
    let (end, _) = x.children(e, |x, c| {
        for (k, (name, bound)) in COORDINATES.into_iter().enumerate() {
            if first.take(&c, name) {
                coords[k] = Some(floattype_in(x, &c, -bound, bound)?);
                return Ok(());
            }
        }
        if first.take(&c, "Azimuth") {
            azimuth = floattype_in(x, &c, 0.0, 360.0)?;
        } else if first.take(&c, "Dip") {
            dip = floattype_in(x, &c, -90.0, 90.0)?;
        } else if first.take(&c, "SampleRate") {
            rate = floattype(x, &c)?;
        } else if first.take(&c, "WaterLevel") {
            floattype(x, &c)?;
        } else if first.take(&c, "ClockDrift") {
            floattype_in(x, &c, 0.0, f64::INFINITY)?;
        } else if first.take(&c, "Response") {
            resp = Some(response(x, &c)?);
        } else if c.is("Equipment") || EQUIPMENT_ONCE.into_iter().any(|n| first.take(&c, n)) {
            check_equipment(x, &c, &mut times)?;
        } else if !base_child(x, &c, &mut times, &mut avail)? {
            x.skip(&c)?;
        }
        Ok(())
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
        match v {
            None => Err(invalid(e.start, format!("Channel without {name}"))),
            Some(v) => py_strip(&v)
                .map(str::to_owned)
                .ok_or_else(|| unsupported(e.start, format!("non-ASCII {name}"))),
        }
    };
    let code = strip(code_raw, "code")?;
    let location = strip(location_raw, "locationCode")?;
    out.times.extend(times);
    let response = resp.map(|r| {
        out.responses.push(r);
        out.responses.len() - 1
    });
    out.channels.push(Channel {
        code,
        location,
        start,
        end: end_time,
        latitude,
        longitude,
        elevation,
        depth,
        azimuth,
        dip,
        sample_rate: rate,
        place: place(e, end),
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
    check_source_id(e)?;
    let start = Time::of(e.attr("startDate")?.as_deref());
    let end_time = Time::of(e.attr("endDate")?.as_deref());
    let mut first = First::new();
    let mut coords = [None; 3];
    let mut site = None;
    let mut children = Vec::new();
    let mut child_channels = Vec::new();
    let mut avail = false;
    let mut times = Vec::new();
    let (end, _) = x.children(e, |x, c| {
        for (k, (name, bound)) in COORDINATES[..3].iter().copied().enumerate() {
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
        } else if first.take(&c, "WaterLevel") {
            floattype(x, &c)?;
        } else if c.is("Operator") {
            check_operator(x, &c)?;
        } else if c.is("Equipment") {
            check_equipment(x, &c, &mut times)?;
        } else if first.take(&c, "TotalNumberChannels") || first.take(&c, "SelectedNumberChannels")
        {
            check_count(x, &c)?;
        } else if !base_child(x, &c, &mut times, &mut avail)? {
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
    out.times.extend(times);
    out.station = Some(Station {
        code,
        start,
        end: end_time,
        latitude,
        longitude,
        elevation,
        site_name,
        place: place(e, end),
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
    times: &mut Vec<String>,
) -> Result<Network> {
    let code = code(e, "code")?;
    check_source_id(e)?;
    let start = Time::of(e.attr("startDate")?.as_deref());
    let end_time = Time::of(e.attr("endDate")?.as_deref());
    let mut first = First::new();
    let mut children = Vec::new();
    let mut avail = false;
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
            children.push(c.start..x.position());
        } else if c.is("Operator") {
            check_operator(x, &c)?;
        } else if first.take(&c, "TotalNumberStations") || first.take(&c, "SelectedNumberStations")
        {
            check_count(x, &c)?;
        } else if !base_child(x, &c, times, &mut avail)? {
            x.skip(&c)?;
        }
        Ok(())
    })?;
    Ok(Network {
        code,
        start,
        end: end_time,
        place: place(e, end),
        stations: first_slot..slots.len(),
        children,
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

/// Read `text` (see [`decode`]); stations are read in parallel when
/// `parallel` is set (on the current rayon pool), with the same result.
pub fn parse(text: &str, parallel: bool) -> Result<Document> {
    crate::xml::check_document(text)?;
    match parse_with(text, parallel) {
        // (The first error in document order, whatever the thread count.)
        Err(_) if parallel => parse_with(text, false),
        other => other,
    }
}

fn parse_with(text: &str, parallel: bool) -> Result<Document> {
    let mut x = Xml::new(text, 0, Vec::new());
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
            "the root is not FDSNStationXML",
        ));
    }
    if !root.fdsn {
        return Err(unsupported(root.start, format!("namespace {uri:?}")));
    }
    let mut doc = Document {
        version: root.attr("schemaVersion")?,
        ..Document::default()
    };
    let mut slots = Vec::new();
    let mut networks = Vec::new();
    let mut times = Vec::new();
    let (end, _) = x.children(&root, |x, c| {
        if c.is("Network") {
            let n = network(x, &c, networks.len(), parallel, &mut slots, &mut times)?;
            doc.root_children.push(n.place.element.clone());
            networks.push(n);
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
    doc.root = place(&root, end);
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
                let mut y = Xml::new(&text[span.clone()], span.start, bindings.to_vec());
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
        times.extend(out.times);
        doc.stations.push(s);
    }
    doc.networks = networks;
    doc.checked_times = times;
    Ok(doc)
}
