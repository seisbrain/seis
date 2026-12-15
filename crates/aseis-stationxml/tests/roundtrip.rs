//! Properties: generated StationXML documents read back exactly (codes,
//! dates, coordinates, responses), the same with and without parallel
//! reading; broken documents are refused without panicking.

use aseis_stationxml::model::Filter;
use aseis_stationxml::time::Time;
use aseis_stationxml::{ErrorKind, Part, fragment, read};
use proptest::prelude::*;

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
    let days = t.div_euclid(86_400);
    let secs = t.rem_euclid(86_400);
    // Civil from days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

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
