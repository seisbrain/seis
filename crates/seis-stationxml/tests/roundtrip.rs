//! Properties: generated StationXML documents read back exactly (codes,
//! dates, coordinates, responses), the same with and without parallel
//! reading; written, whole or in part, they read as before, whatever the
//! order of their elements; broken documents are refused without panicking.

use proptest::prelude::*;
use seis_core::time::civil_from_days;
use seis_stationxml::model::Filter;
use seis_stationxml::model::{Document, Place};
use seis_stationxml::time::Time;
use seis_stationxml::write::{Header, Kept, NewChannel, NewNetwork, NewStation};
use seis_stationxml::{ErrorKind, Part, fragment, read, write, write_new};
use seis_xml::{Elem, Tok, Xml};

#[derive(Debug, Clone)]
enum GenFilter {
    Gain,
    Pz(Vec<(f64, f64)>, Vec<(f64, f64)>),
    Fir(Vec<f64>),
    Cf(Vec<f64>, Vec<f64>),
    List(Vec<(f64, f64, f64)>),
}

#[derive(Debug, Clone)]
struct GenChannel {
    code: String,
    location: String,
    start: Option<i64>,
    coords: [f64; 4],
    azimuth: Option<f64>,
    rate: Option<f64>,
    stages: Option<Vec<(f64, GenFilter)>>,
}

#[derive(Debug, Clone)]
struct GenStation {
    code: String,
    lat: f64,
    channels: Vec<GenChannel>,
}

#[derive(Debug, Clone)]
struct GenDoc {
    prefix: bool,
    networks: Vec<(String, Vec<GenStation>)>,
}

fn code() -> impl Strategy<Value = String> {
    "[A-Z0-9]{0,4}"
}

fn finite() -> impl Strategy<Value = f64> + Clone {
    prop_oneof![
        -1e6..1e6f64,
        any::<f64>().prop_filter("finite", |v| v.is_finite())
    ]
}

fn filter() -> impl Strategy<Value = GenFilter> {
    let pair = (finite(), finite());
    prop_oneof![
        Just(GenFilter::Gain),
        (
            prop::collection::vec(pair.clone(), 0..3),
            prop::collection::vec(pair, 0..3)
        )
            .prop_map(|(z, p)| GenFilter::Pz(z, p)),
        prop::collection::vec(finite(), 0..5).prop_map(GenFilter::Fir),
        (
            prop::collection::vec(finite(), 0..3),
            prop::collection::vec(finite(), 0..3)
        )
            .prop_map(|(n, d)| GenFilter::Cf(n, d)),
        prop::collection::vec((finite(), finite(), -360.0..360.0f64), 0..3)
            .prop_map(GenFilter::List),
    ]
}

fn channel() -> impl Strategy<Value = GenChannel> {
    (
        code(),
        code(),
        prop::option::of(-30_000_000_000i64..30_000_000_000),
        (-90.0..=90.0f64, -180.0..=180.0f64, finite(), finite()),
        prop::option::of(0.0..=360.0f64),
        prop::option::of(finite()),
        prop::option::of(prop::collection::vec((finite(), filter()), 0..4)),
    )
        .prop_map(
            |(code, location, start, c, azimuth, rate, stages)| GenChannel {
                code,
                location,
                start,
                coords: [c.0, c.1, c.2, c.3],
                azimuth,
                rate,
                stages,
            },
        )
}

fn document() -> impl Strategy<Value = GenDoc> {
    let station = (
        code(),
        -90.0..=90.0f64,
        prop::collection::vec(channel(), 0..3),
    )
        .prop_map(|(code, lat, channels)| GenStation {
            code,
            lat,
            channels,
        });
    (
        any::<bool>(),
        prop::collection::vec((code(), prop::collection::vec(station, 0..3)), 0..3),
    )
        .prop_map(|(prefix, networks)| GenDoc { prefix, networks })
}

/// Seconds since 1970 as ``YYYY-MM-DDThh:mm:ss`` (proleptic Gregorian).
fn iso(t: i64) -> String {
    let (y, m, d) = civil_from_days(t.div_euclid(86_400));
    let secs = t.rem_euclid(86_400);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    )
}

fn xml(d: &GenDoc) -> String {
    let p = if d.prefix { "s:" } else { "" };
    let decl = if d.prefix { "xmlns:s" } else { "xmlns" };
    let mut out = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><{p}FDSNStationXML {decl}="http://www.fdsn.org/xml/station/1" schemaVersion="1.1"><{p}Source>t</{p}Source>"#
    );
    let el = |name: &str, v: f64| format!("<{p}{name}>{v:?}</{p}{name}>");
    for (net, stations) in &d.networks {
        out += &format!(r#"<{p}Network code=" {net} ">"#);
        for s in stations {
            out += &format!(r#"<{p}Station code="{}">"#, s.code);
            out += &(el("Latitude", s.lat) + &el("Longitude", 0.0) + &el("Elevation", 0.0));
            out += &format!("<{p}Site><{p}Name>x</{p}Name></{p}Site>");
            for c in &s.channels {
                let start = c
                    .start
                    .map_or(String::new(), |t| format!(r#" startDate="{}""#, iso(t)));
                out += &format!(
                    r#"<{p}Channel code="{}" locationCode="{}"{start}>"#,
                    c.code, c.location
                );
                for (name, v) in ["Latitude", "Longitude", "Elevation", "Depth"]
                    .iter()
                    .zip(c.coords)
                {
                    out += &el(name, v);
                }
                if let Some(a) = c.azimuth {
                    out += &el("Azimuth", a);
                }
                if let Some(r) = c.rate {
                    out += &el("SampleRate", r);
                }
                if let Some(stages) = &c.stages {
                    out += &format!("<{p}Response>");
                    for (k, (gain, f)) in stages.iter().enumerate() {
                        out += &format!(
                            r#"<{p}Stage number="{}"><{p}StageGain>{}{}</{p}StageGain>"#,
                            k + 1,
                            el("Value", *gain),
                            el("Frequency", 1.0)
                        );
                        out += &match f {
                            GenFilter::Gain => String::new(),
                            GenFilter::Pz(z, pl) => {
                                let pairs = |name: &str, v: &[(f64, f64)]| {
                                    v.iter()
                                        .map(|(re, im)| {
                                            format!(
                                                "<{p}{name}>{}{}</{p}{name}>",
                                                el("Real", *re),
                                                el("Imaginary", *im)
                                            )
                                        })
                                        .collect::<String>()
                                };
                                format!(
                                    "<{p}PolesZeros><{p}PzTransferFunctionType>LAPLACE (HERTZ)</{p}PzTransferFunctionType>{}{}{}{}</{p}PolesZeros>",
                                    el("NormalizationFactor", 1.0),
                                    el("NormalizationFrequency", 1.0),
                                    pairs("Zero", z),
                                    pairs("Pole", pl)
                                )
                            }
                            GenFilter::Fir(c) => format!(
                                "<{p}FIR><{p}Symmetry>NONE</{p}Symmetry>{}</{p}FIR>",
                                c.iter()
                                    .map(|v| el("NumeratorCoefficient", *v))
                                    .collect::<String>()
                            ),
                            GenFilter::Cf(n, dd) => format!(
                                "<{p}Coefficients><{p}CfTransferFunctionType>DIGITAL</{p}CfTransferFunctionType>{}{}</{p}Coefficients>",
                                n.iter().map(|v| el("Numerator", *v)).collect::<String>(),
                                dd.iter().map(|v| el("Denominator", *v)).collect::<String>()
                            ),
                            GenFilter::List(l) => format!(
                                "<{p}ResponseList>{}</{p}ResponseList>",
                                l.iter()
                                    .map(|(f, a, ph)| format!(
                                        "<{p}ResponseListElement>{}{}{}</{p}ResponseListElement>",
                                        el("Frequency", *f),
                                        el("Amplitude", *a),
                                        el("Phase", *ph)
                                    ))
                                    .collect::<String>()
                            ),
                        };
                        out += &format!("</{p}Stage>");
                    }
                    out += &format!("</{p}Response>");
                }
                out += &format!("</{p}Channel>");
            }
            out += &format!("</{p}Station>");
        }
        out += &format!("</{p}Network>");
    }
    out + &format!("</{p}FDSNStationXML>")
}

fn check_filter(got: &Filter, want: &GenFilter) {
    let pairs = |v: &[(f64, f64)]| -> Vec<(f64, f64)> {
        // (ObsPy's ``real or 0``: -0.0 is read as +0.)
        v.iter().map(|&(a, b)| (a + 0.0, b + 0.0)).collect()
    };
    match (got, want) {
        (Filter::Gain, GenFilter::Gain) => {}
        (
            Filter::PolesZeros {
                zeros,
                poles,
                transfer,
                ..
            },
            GenFilter::Pz(z, p),
        ) => {
            assert_eq!(transfer, "LAPLACE (HERTZ)");
            let z2: Vec<_> = zeros.iter().map(|c| (c.re, c.im)).collect();
            let p2: Vec<_> = poles.iter().map(|c| (c.re, c.im)).collect();
            assert_eq!((z2, p2), (pairs(z), pairs(p)));
        }
        (
            Filter::Fir {
                coefficients,
                symmetry,
            },
            GenFilter::Fir(c),
        ) => {
            assert_eq!((coefficients, symmetry.as_deref()), (c, Some("NONE")));
        }
        (
            Filter::Coefficients {
                numerator,
                denominator,
                ..
            },
            GenFilter::Cf(n, d),
        ) => {
            assert_eq!((numerator, denominator), (n, d));
        }
        (
            Filter::List {
                frequency,
                amplitude,
                phase,
            },
            GenFilter::List(l),
        ) => {
            let want: Vec<_> = l.iter().map(|x| x.0).collect();
            assert_eq!(frequency, &want);
            assert_eq!(amplitude, &l.iter().map(|x| x.1).collect::<Vec<_>>());
            assert_eq!(phase, &l.iter().map(|x| x.2).collect::<Vec<_>>());
        }
        other => panic!("{other:?}"),
    }
}

/// A document without the places of its parts.
fn bare(mut doc: Document) -> Document {
    doc.root = Place::default();
    doc.root_children.clear();
    for n in &mut doc.networks {
        (n.place, n.children) = (Place::default(), Vec::new());
    }
    for s in &mut doc.stations {
        (s.place, s.children) = (Place::default(), Vec::new());
    }
    for c in &mut doc.channels {
        c.place = Place::default();
    }
    doc
}

fn read_bare(text: &str) -> String {
    let (_, doc) = read(text.as_bytes(), false).expect("valid");
    // (As text: NaN equals NaN.)
    format!("{:?}", bare(doc))
}

/// The element `e` of `text` with the elements inside each element grouped
/// by name, the names in an order `seed` sets.
fn regroup<'a>(
    x: &mut Xml<'a, ErrorKind>,
    e: &Elem<'a, ErrorKind>,
    text: &str,
    seed: u64,
) -> String {
    let mut parts = Vec::new();
    let mut first = e.tag_end;
    let (end, _) = x
        .children(e, |x, c| {
            if parts.is_empty() {
                first = c.start;
            }
            let key = c.local.bytes().fold(seed, |h, b| {
                (h ^ u64::from(b))
                    .wrapping_mul(0x0100_0000_01b3)
                    .rotate_left(23)
            });
            parts.push((key, regroup(x, &c, text, seed)));
            Ok(())
        })
        .expect("valid");
    if parts.is_empty() {
        return text[e.start..end].to_owned();
    }
    parts.sort_by_key(|p| p.0);
    let inner: String = parts.into_iter().map(|p| p.1).collect();
    format!("{}{inner}</{}>", &text[e.start..first], e.qname)
}

fn shuffled(text: &str, seed: u64) -> String {
    let mut x = Xml::new(text);
    loop {
        if let Tok::Start(e) = x.token().expect("valid") {
            return regroup(&mut x, &e, text, seed);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn written_documents_read_the_same(d in document(), keep in prop::collection::vec(any::<bool>(), 32)) {
        let text = xml(&d);
        let (decoded, doc) = read(text.as_bytes(), false).expect("valid");
        prop_assert_eq!(read_bare(&write(&decoded, &doc, None)), read_bare(&text));
        // Some of its parts: those of a document that has only them.
        let mut keep = keep.iter().cycle().copied();
        let (mut networks, mut stations, mut channels) = (vec![], vec![], vec![]);
        let mut part = GenDoc { prefix: d.prefix, networks: vec![] };
        let (mut s, mut c) = (0, 0);
        for (n, (code, stas)) in d.networks.iter().enumerate() {
            let net = keep.next().expect("a cycle");
            let mut kept_stations = Vec::new();
            for sta in stas {
                let here = keep.next().expect("a cycle");
                let mut kept = Vec::new();
                for cha in &sta.channels {
                    if keep.next().expect("a cycle") {
                        channels.push(c);
                        kept.push(cha.clone());
                    }
                    c += 1;
                }
                if here {
                    stations.push(s);
                    kept_stations.push(GenStation { channels: kept, ..sta.clone() });
                }
                s += 1;
            }
            if net {
                networks.push(n);
                part.networks.push((code.clone(), kept_stations));
            }
        }
        let kept = Kept { networks: &networks, stations: &stations, channels: &channels };
        prop_assert_eq!(read_bare(&write(&decoded, &doc, Some(kept))), read_bare(&xml(&part)));
    }

    #[test]
    fn elements_are_written_in_one_order(d in document(), seed in any::<u64>()) {
        let text = xml(&d);
        let other = shuffled(&text, seed);
        let written = |t: &str| {
            let (decoded, doc) = read(t.as_bytes(), false).expect("valid");
            write(&decoded, &doc, None)
        };
        prop_assert_eq!(written(&other), written(&text));
        // (Written again, it is the same file.)
        prop_assert_eq!(written(&written(&text)), written(&text));
    }

    #[test]
    fn new_documents_read_back(d in document()) {
        let networks: Vec<NewNetwork> = d.networks.iter().map(|(code, stations)| NewNetwork {
            code: code.clone(),
            stations: stations.iter().map(|s| NewStation {
                code: s.code.clone(),
                site: s.code.clone(),
                position: [s.lat, 0.5, 1e-7],
                epoch: (None, Some(1_234_567_891_000)),
                channels: s.channels.iter().map(|c| NewChannel {
                    code: c.code.clone(),
                    location: c.location.clone(),
                    position: c.coords,
                    values: [Some(s.lat.abs()), None, Some(c.coords[0])],
                    epoch: (c.start.and_then(|t| t.checked_mul(1_000_000_000)), None),
                }).collect(),
            }).collect(),
        }).collect();
        let header = Header { source: "a < b", module: "m", module_uri: "u", created: 0 };
        let text = write_new(&networks, header).expect("XML's characters");
        let (decoded, doc) = read(text.as_bytes(), false).expect("valid");
        prop_assert_eq!(&write(&decoded, &doc, None), &text);
        prop_assert_eq!(doc.networks.len(), networks.len());
        let (mut s, mut c) = (doc.stations.iter(), doc.channels.iter());
        for (n, net) in doc.networks.iter().zip(&networks) {
            prop_assert_eq!(&n.code, &net.code);
            for sta in &net.stations {
                let got = s.next().expect("a station");
                prop_assert_eq!(&got.code, &sta.code);
                prop_assert_eq!([got.latitude, got.longitude, got.elevation], sta.position);
                prop_assert_eq!((got.start.ns(), got.end.ns()), (None, Some(1_234_567_891_000)));
                for cha in &sta.channels {
                    let got = c.next().expect("a channel");
                    prop_assert_eq!((&got.code, &got.location), (&cha.code, &cha.location));
                    prop_assert_eq!([got.latitude, got.longitude, got.elevation, got.depth], cha.position);
                    prop_assert_eq!([Some(got.azimuth), Some(got.sample_rate)], [cha.values[0], cha.values[2]]);
                    prop_assert!(got.dip.is_nan());
                    prop_assert_eq!(got.start.ns(), cha.epoch.0.map(i128::from));
                }
            }
        }
        prop_assert!(s.next().is_none() && c.next().is_none());
    }

    #[test]
    fn generated_documents_read_back(d in document()) {
        let text = xml(&d);
        let (decoded, doc) = read(text.as_bytes(), false).expect("valid");
        let (_, par) = read(text.as_bytes(), true).expect("valid");
        prop_assert_eq!(format!("{doc:?}"), format!("{par:?}"));
        let stations: Vec<_> = d.networks.iter().flat_map(|n| &n.1).collect();
        let channels: Vec<_> = stations.iter().flat_map(|s| &s.channels).collect();
        prop_assert_eq!(doc.networks.len(), d.networks.len());
        prop_assert_eq!(doc.stations.len(), stations.len());
        prop_assert_eq!(doc.channels.len(), channels.len());
        for (n, (code, _)) in doc.networks.iter().zip(&d.networks) {
            prop_assert_eq!(&n.code, code);
        }
        for (s, g) in doc.stations.iter().zip(&stations) {
            prop_assert_eq!((&s.code, s.latitude), (&g.code, g.lat));
        }
        for (k, (c, g)) in doc.channels.iter().zip(&channels).enumerate() {
            prop_assert_eq!((&c.code, &c.location), (&g.code, &g.location));
            prop_assert_eq!([c.latitude, c.longitude, c.elevation, c.depth], g.coords);
            prop_assert_eq!(c.start.clone(), g.start.map_or(Time::None, |t| Time::Ns(i128::from(t) * 1_000_000_000)));
            prop_assert_eq!(c.azimuth.to_bits(), g.azimuth.unwrap_or(f64::NAN).to_bits());
            prop_assert_eq!(c.sample_rate.to_bits(), g.rate.unwrap_or(f64::NAN).to_bits());
            match (&g.stages, c.response) {
                (None, None) => {}
                (Some(stages), Some(r)) => {
                    let r = &doc.responses[r];
                    prop_assert_eq!(r.stages.len(), stages.len());
                    for (s, (gain, f)) in r.stages.iter().zip(stages) {
                        prop_assert_eq!(s.gain, Some(*gain));
                        check_filter(&s.filter, f);
                    }
                }
                other => prop_assert!(false, "{other:?}"),
            }
            // Each channel's fragment: the channel inside its ancestors.
            let frag = String::from_utf8(fragment(decoded.as_bytes(), &doc, Part::Channel(k))).expect("utf-8");
            let station = &doc.stations[c.station];
            let network = &doc.networks[station.network];
            let want = [&doc.root.tag, &network.place.tag, &station.place.tag, &c.place.element]
                .map(|r| &decoded[r.clone()])
                .concat();
            prop_assert!(frag.starts_with(&want));
            let p = if d.prefix { "s:" } else { "" };
            let end = format!("</{p}Station></{p}Network></{p}FDSNStationXML>");
            prop_assert!(frag.ends_with(&end));
        }
    }

    #[test]
    fn broken_documents_are_refused(d in document(), cut in any::<prop::sample::Index>(), byte in any::<u8>()) {
        let text = xml(&d);
        let n = cut.index(text.len());
        let truncated = &text.as_bytes()[..n];
        let e = read(truncated, false).expect_err("truncated");
        prop_assert_eq!(read(truncated, true).expect_err("truncated"), e);
        let mut changed = text.clone().into_bytes();
        changed[n] = byte;
        // (Either outcome, never a panic; the same with parallel reading.)
        let seq = read(&changed, false).map(|(_, d)| format!("{d:?}"));
        let par = read(&changed, true).map(|(_, d)| format!("{d:?}"));
        prop_assert_eq!(seq, par);
    }

    #[test]
    fn arbitrary_bytes_never_panic(bytes in prop::collection::vec(any::<u8>(), 0..200)) {
        if let Err(e) = read(&bytes, false) {
            prop_assert!(matches!(e.kind, ErrorKind::Malformed | ErrorKind::NotStationXml | ErrorKind::Unsupported | ErrorKind::Invalid));
        }
    }
}
