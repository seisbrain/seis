//! The writer: a document that was read, or parts of it ([`write`]), and a
//! new document of networks, stations and channels with coordinates
//! ([`write_new`]).
//!
//! The reader keeps the document's text and where each network, station
//! and channel is in it, so [`write`] gives back everything the file says
//! about them, as the file says it: descriptions, comments, equipment,
//! elements of other namespaces, the digits of every number. It only puts
//! elements that are out of the order of the FDSN schema into that order.

use std::ops::Range;

use seis_xml::pyfmt::{repr_f64, utc_str};
use seis_xml::{escape_attribute, escape_text};

use crate::ErrorKind;
use crate::model::Document;

type Elem<'a> = seis_xml::Elem<'a, ErrorKind>;
type Tok<'a> = seis_xml::Tok<'a, ErrorKind>;
type Xml<'a> = seis_xml::Xml<'a, ErrorKind>;

const DECLARATION: &str = "<?xml version='1.0' encoding='UTF-8'?>\n";

/// The parts of a document to write: indices of its networks, stations and
/// channels, each ascending. A station or channel whose network or station
/// is not kept is not written.
#[derive(Debug, Clone, Copy)]
pub struct Kept<'a> {
    /// Networks.
    pub networks: &'a [usize],
    /// Stations.
    pub stations: &'a [usize],
    /// Channels.
    pub channels: &'a [usize],
}

/// The StationXML file of `doc`, read from `text` (the text
/// [`read`](crate::read) returned), with the networks, stations and channels
/// `kept` (`None`: all that were read). The rest, and everything the
/// networks, stations and channels hold, is the document's own text; the
/// version stays the document's.
#[must_use]
pub fn write(text: &str, doc: &Document, kept: Option<Kept<'_>>) -> String {
    const SPACE: [char; 4] = [' ', '\t', '\r', '\n'];
    let mut out = String::with_capacity(DECLARATION.len() + text.len());
    out.push_str(DECLARATION);
    let body = without_declaration(text).trim_start_matches(SPACE);
    let mut at = text.len() - body.len();
    for hole in holes(doc, kept) {
        // (With the white space before it: no blank lines are left.)
        out.push_str(text[at..hole.start].trim_end_matches(SPACE));
        if out.ends_with(']') {
            // (Two texts are joined here, and XML does not allow "]]>".)
            out.push('\n');
        }
        at = hole.end;
    }
    out.push_str(text[at..].trim_end_matches(SPACE));
    out.push('\n');
    let mut x = Xml::new(&out, 0, Vec::new());
    let e = root_of(&mut x);
    if in_order(&mut x, &e) {
        return out;
    }
    let mut sorted = String::with_capacity(out.len());
    let mut x = Xml::new(&out, 0, Vec::new());
    let e = root_of(&mut x);
    sorted.push_str(&out[..e.start]);
    sort(&mut x, &e, &out, &mut sorted);
    sorted.push_str(&out[x.position()..]);
    sorted
}

/// A document's text after its XML declaration.
fn without_declaration(text: &str) -> &str {
    match text.strip_prefix("<?xml") {
        // (Not an instruction such as <?xml-stylesheet ...?>.)
        Some(rest) if rest.starts_with(char::is_whitespace) => {
            rest.split_once("?>").map_or(rest, |(_, body)| body)
        }
        _ => text,
    }
}

/// The byte ranges of the networks, stations and channels that are not
/// written, in document order.
fn holes(doc: &Document, kept: Option<Kept<'_>>) -> Vec<Range<usize>> {
    let has = |part: fn(Kept<'_>) -> &[usize], i: usize| {
        kept.is_none_or(|k| part(k).binary_search(&i).is_ok())
    };
    let mut out = Vec::new();
    for (n, net) in doc.networks.iter().enumerate() {
        if !has(|k| k.networks, n) {
            out.push(net.place.element.clone());
            continue;
        }
        for s in net.stations.clone() {
            let sta = &doc.stations[s];
            if !has(|k| k.stations, s) {
                out.push(sta.place.element.clone());
                continue;
            }
            for (range, channel) in sta.children.iter().zip(&sta.child_channels) {
                // (A channel that was not read is not in the inventory.)
                if !channel.is_some_and(|c| has(|k| k.channels, c)) {
                    out.push(range.clone());
                }
            }
        }
    }
    out
}

// --------------------------------------------------------------------------
// the schema's order of elements
// --------------------------------------------------------------------------

/// Where a type of the schema takes elements of other namespaces.
const OTHER: &str = "";

/// The child elements of the element `name` in the order of the FDSN
/// StationXML schema (1.2; those of 1.0 and 1.1 are in the same order),
/// [`OTHER`] for those of other namespaces. Empty for an element without
/// child elements.
fn children_of(name: &str) -> &'static [&'static str] {
    match name {
        "FDSNStationXML" => &[
            "Source",
            "Sender",
            "Module",
            "ModuleURI",
            "Created",
            "Network",
            OTHER,
        ],
        "Network" => &[
            "Description",
            "Identifier",
            "Comment",
            "DataAvailability",
            OTHER,
            "Operator",
            "TotalNumberStations",
            "SelectedNumberStations",
            "Station",
        ],
        "Station" => &[
            "Description",
            "Identifier",
            "Comment",
            "DataAvailability",
            OTHER,
            "Latitude",
            "Longitude",
            "Elevation",
            "Site",
            "WaterLevel",
            "Vault",
            "Geology",
            "Equipment",
            "Operator",
            "CreationDate",
            "TerminationDate",
            "TotalNumberChannels",
            "SelectedNumberChannels",
            "ExternalReference",
            "Channel",
        ],
        "Channel" => &[
            "Description",
            "Identifier",
            "Comment",
            "DataAvailability",
            OTHER,
            "ExternalReference",
            "Latitude",
            "Longitude",
            "Elevation",
            "Depth",
            "Azimuth",
            "Dip",
            "WaterLevel",
            "Type",
            "SampleRate",
            "SampleRateRatio",
            "StorageFormat",
            "ClockDrift",
            "CalibrationUnits",
            "Sensor",
            "PreAmplifier",
            "DataLogger",
            "Equipment",
            "Response",
        ],
        "Comment" => &["Value", "BeginEffectiveTime", "EndEffectiveTime", "Author"],
        "Author" | "Contact" => &["Name", "Agency", "Email", "Phone"],
        "Phone" => &["CountryCode", "AreaCode", "PhoneNumber"],
        "DataAvailability" => &["Extent", "Span", OTHER],
        "Operator" => &["Agency", "Contact", "WebSite"],
        "Site" => &[
            "Name",
            "Description",
            "Town",
            "County",
            "Region",
            "Country",
            OTHER,
        ],
        "Equipment" | "Sensor" | "PreAmplifier" | "DataLogger" => &[
            "Type",
            "Description",
            "Manufacturer",
            "Vendor",
            "Model",
            "SerialNumber",
            "InstallationDate",
            "RemovalDate",
            "CalibrationDate",
            OTHER,
        ],
        "ExternalReference" => &["URI", "Description"],
        "SampleRateRatio" => &["NumberSamples", "NumberSeconds"],
        "CalibrationUnits" | "InputUnits" | "OutputUnits" => &["Name", "Description"],
        "Response" => &[
            "InstrumentSensitivity",
            "InstrumentPolynomial",
            "Stage",
            OTHER,
        ],
        "InstrumentSensitivity" => &[
            "Value",
            "Frequency",
            "InputUnits",
            "OutputUnits",
            "FrequencyStart",
            "FrequencyEnd",
            "FrequencyDBVariation",
        ],
        "InstrumentPolynomial" | "Polynomial" => &[
            "Description",
            "InputUnits",
            "OutputUnits",
            OTHER,
            "ApproximationType",
            "FrequencyLowerBound",
            "FrequencyUpperBound",
            "ApproximationLowerBound",
            "ApproximationUpperBound",
            "MaximumError",
            "Coefficient",
        ],
        "Stage" => &[
            "PolesZeros",
            "Coefficients",
            "ResponseList",
            "FIR",
            "Polynomial",
            "Decimation",
            "StageGain",
            OTHER,
        ],
        "PolesZeros" => &[
            "Description",
            "InputUnits",
            "OutputUnits",
            OTHER,
            "PzTransferFunctionType",
            "NormalizationFactor",
            "NormalizationFrequency",
            "Zero",
            "Pole",
        ],
        "Zero" | "Pole" => &["Real", "Imaginary"],
        "Coefficients" => &[
            "Description",
            "InputUnits",
            "OutputUnits",
            OTHER,
            "CfTransferFunctionType",
            "Numerator",
            "Denominator",
        ],
        "ResponseList" => &[
            "Description",
            "InputUnits",
            "OutputUnits",
            OTHER,
            "ResponseListElement",
        ],
        "ResponseListElement" => &["Frequency", "Amplitude", "Phase"],
        "FIR" => &[
            "Description",
            "InputUnits",
            "OutputUnits",
            OTHER,
            "Symmetry",
            "NumeratorCoefficient",
        ],
        "Decimation" => &["InputSampleRate", "Factor", "Offset", "Delay", "Correction"],
        "StageGain" => &["Value", "Frequency"],
        _ => &[],
    }
}

/// Why reading a document again cannot fail.
const READ: &str = "a document that was read";

fn root_of<'a>(x: &mut Xml<'a>) -> Elem<'a> {
    loop {
        if let Tok::Start(e) = x.token().expect(READ) {
            return e;
        }
    }
}

/// The place of the child `c` in `order`; after `last`, its sibling
/// before it, if the schema does not have it there.
fn rank(order: &[&str], c: &Elem<'_>, last: usize) -> usize {
    let name = if c.own { c.local } else { OTHER };
    order.iter().position(|o| *o == name).unwrap_or(last)
}

/// Whether the elements inside `e` (which this consumes) are in the
/// schema's order.
fn in_order(x: &mut Xml<'_>, e: &Elem<'_>) -> bool {
    let order = if e.own { children_of(e.local) } else { &[] };
    if order.is_empty() {
        x.skip_raw(e).expect(READ);
        return true;
    }
    let (mut last, mut ok) = (0, true);
    x.children(e, |x, c| {
        let r = rank(order, &c, last);
        ok &= r >= last;
        last = r;
        ok &= in_order(x, &c);
        Ok(())
    })
    .expect(READ);
    ok
}

/// Write the element `e` (which this consumes) of `text` with the elements
/// inside it in the schema's order, those of one name in the order they
/// have. What stands before an element moves with it.
fn sort(x: &mut Xml<'_>, e: &Elem<'_>, text: &str, out: &mut String) {
    let order = if e.own { children_of(e.local) } else { &[] };
    if order.is_empty() {
        x.skip_raw(e).expect(READ);
        out.push_str(&text[e.start..x.position()]);
        return;
    }
    let mut parts: Vec<(usize, String)> = Vec::new();
    let (mut at, mut last) = (e.tag_end, 0);
    let (end, _) = x
        .children(e, |x, c| {
            let mut part = text[at..c.start].to_owned();
            last = rank(order, &c, last);
            sort(x, &c, text, &mut part);
            at = x.position();
            parts.push((last, part));
            Ok(())
        })
        .expect(READ);
    parts.sort_by_key(|p| p.0);
    out.push_str(&text[e.start..e.tag_end]);
    for (_, part) in &parts {
        out.push_str(part);
    }
    out.push_str(&text[at..end]);
}

// --------------------------------------------------------------------------
// new documents
// --------------------------------------------------------------------------

/// The header of a new document.
#[derive(Debug, Clone, Copy)]
pub struct Header<'a> {
    /// ``Source``.
    pub source: &'a str,
    /// ``Module``.
    pub module: &'a str,
    /// ``ModuleURI``.
    pub module_uri: &'a str,
    /// ``Created`` (nanoseconds since 1970).
    pub created: i64,
}

/// A start and an end date (nanoseconds since 1970; `None`: open).
pub type Epoch = (Option<i64>, Option<i64>);

/// A network of a new document.
#[derive(Debug, Clone, PartialEq)]
pub struct NewNetwork {
    /// The code.
    pub code: String,
    /// The stations.
    pub stations: Vec<NewStation>,
}

/// A station of a new document.
#[derive(Debug, Clone, PartialEq)]
pub struct NewStation {
    /// The code.
    pub code: String,
    /// Latitude, longitude (degrees) and elevation (m).
    pub position: [f64; 3],
    /// The epoch.
    pub epoch: Epoch,
    /// The channels.
    pub channels: Vec<NewChannel>,
}

/// A channel of a new document.
#[derive(Debug, Clone, PartialEq)]
pub struct NewChannel {
    /// The channel code.
    pub code: String,
    /// The location code.
    pub location: String,
    /// Latitude, longitude (degrees), elevation and depth (m).
    pub position: [f64; 4],
    /// The epoch.
    pub epoch: Epoch,
}

/// The StationXML 1.2 file of `networks`, as ObsPy 1.5.2's writer writes
/// the same networks; an error names a text with a character XML does not
/// allow.
pub fn write_new(networks: &[NewNetwork], header: Header<'_>) -> Result<String, String> {
    let mut w = Writer(String::from(DECLARATION));
    w.0.push_str(
        "<FDSNStationXML xmlns=\"http://www.fdsn.org/xml/station/1\" schemaVersion=\"1.2\">\n",
    );
    w.text(1, "Source", header.source)?;
    w.text(1, "Module", header.module)?;
    w.text(1, "ModuleURI", header.module_uri)?;
    w.text(1, "Created", &date(header.created))?;
    for net in networks {
        w.open(1, "Network", &[("code", &net.code)], (None, None))?;
        for sta in &net.stations {
            w.open(2, "Station", &[("code", &sta.code)], sta.epoch)?;
            w.position(3, &sta.position);
            w.0.push_str("      <Site>\n        <Name></Name>\n      </Site>\n");
            for cha in &sta.channels {
                let codes = [("code", &*cha.code), ("locationCode", &*cha.location)];
                w.open(3, "Channel", &codes, cha.epoch)?;
                w.position(4, &cha.position);
                w.close(3, "Channel");
            }
            w.close(2, "Station");
        }
        w.close(1, "Network");
    }
    w.close(0, "FDSNStationXML");
    Ok(w.0)
}

/// A date as ``str(UTCDateTime)``, to the microsecond.
fn date(ns: i64) -> String {
    utc_str(i128::from(ns), 6).expect("64-bit nanoseconds are in the years 1677 to 2262")
}

/// The text written so far; each element on a line, indented by its depth.
struct Writer(String);

impl Writer {
    fn indent(&mut self, depth: usize) {
        self.0.extend(std::iter::repeat_n("  ", depth));
    }

    fn open(
        &mut self,
        depth: usize,
        name: &str,
        attributes: &[(&str, &str)],
        epoch: Epoch,
    ) -> Result<(), String> {
        self.indent(depth);
        self.0.push('<');
        self.0.push_str(name);
        let dates = [("startDate", epoch.0), ("endDate", epoch.1)];
        let dates = dates.map(|(n, t)| (n, t.map(date)));
        let given = dates.iter().filter_map(|(n, t)| Some((*n, t.as_deref()?)));
        // (ObsPy's order: the code, the epoch, the location code.)
        let (code, rest) = attributes.split_first().expect("an element has a code");
        for (n, value) in std::iter::once(*code)
            .chain(given)
            .chain(rest.iter().copied())
        {
            self.0.push(' ');
            self.0.push_str(n);
            self.0.push_str("=\"");
            escape_attribute(&mut self.0, value)
                .map_err(|c| format!("{n}: character {c:?} cannot be written in XML"))?;
            self.0.push('"');
        }
        self.0.push_str(">\n");
        Ok(())
    }

    fn close(&mut self, depth: usize, name: &str) {
        self.indent(depth);
        self.0.push_str(&format!("</{name}>\n"));
    }

    fn text(&mut self, depth: usize, name: &str, text: &str) -> Result<(), String> {
        self.indent(depth);
        self.0.push_str(&format!("<{name}>"));
        escape_text(&mut self.0, text)
            .map_err(|c| format!("{name}: character {c:?} cannot be written in XML"))?;
        self.0.push_str(&format!("</{name}>\n"));
        Ok(())
    }

    /// The coordinates of a station (three) or a channel (four).
    fn position(&mut self, depth: usize, values: &[f64]) {
        const NAMES: [(&str, &str); 4] = [
            ("Latitude", "DEGREES"),
            ("Longitude", "DEGREES"),
            ("Elevation", "METERS"),
            ("Depth", "METERS"),
        ];
        for ((name, unit), v) in NAMES.iter().zip(values) {
            self.indent(depth);
            let v = repr_f64(*v);
            self.0
                .push_str(&format!("<{name} unit=\"{unit}\">{v}</{name}>\n"));
        }
    }
}
