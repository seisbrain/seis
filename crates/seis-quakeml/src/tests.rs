//! Tests of reading and writing.

use proptest::prelude::*;

use crate::error::ErrorKind;
use crate::schema::Cls;
use crate::store::{Cell, Column, ExtraValue, Store, Time, Warning, columns};
use crate::{read, write};

const HEAD: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<q:quakeml xmlns:q="http://quakeml.org/xmlns/quakeml/1.2" xmlns="http://quakeml.org/xmlns/bed/1.2" xmlns:x="urn:x">
<eventParameters publicID="smi:cat">"#;
const TAIL: &str = "</eventParameters></q:quakeml>";

fn doc(events: &str) -> String {
    format!("{HEAD}{events}{TAIL}")
}

fn col<'a>(s: &'a Store, cls: Cls, name: &str) -> &'a Column {
    let i = columns(cls)
        .iter()
        .position(|c| c.name == name)
        .unwrap_or_else(|| panic!("{name}"));
    &s.table(cls).columns[i]
}

fn texts(s: &Store, cls: Cls, name: &str) -> Vec<Option<String>> {
    match col(s, cls, name) {
        Column::Text(v) => v.clone(),
        c => panic!("{c:?}"),
    }
}

fn floats(s: &Store, cls: Cls, name: &str) -> Vec<Cell<f64>> {
    match col(s, cls, name) {
        Column::Float(v) => v.clone(),
        c => panic!("{c:?}"),
    }
}

fn kind(e: &crate::Error) -> ErrorKind {
    e.kind
}

const EVENT: &str = r#"<event publicID="smi:e1" x:flag="yes">
  <preferredOriginID>smi:o1</preferredOriginID>
  <type>quarry_blast</type>
  <description><text>Near X</text><type>region name</type></description>
  <comment id="smi:c1"><text>hello</text><creationInfo><author>me</author></creationInfo></comment>
  <origin publicID="smi:o1">
    <time><value>2020-01-02T03:04:05.123456Z</value><uncertainty>0.5</uncertainty><x:note a="1" x:b="2">t</x:note></time>
    <latitude><value>10.5</value></latitude>
    <longitude><value>-20.25</value></longitude>
    <depth><value>1e400</value></depth>
    <depthType>From Location</depthType>
    <evaluationMode>bogus</evaluationMode>
    <timeFixed>TRUE</timeFixed>
    <quality><usedPhaseCount>12</usedPhaseCount><standardError>0.1</standardError></quality>
    <originUncertainty><horizontalUncertainty>100</horizontalUncertainty>
      <confidenceEllipsoid><semiMajorAxisLength>5</semiMajorAxisLength></confidenceEllipsoid>
    </originUncertainty>
    <arrival publicID="smi:a1"><pickID>smi:p1</pickID><phase>P</phase><timeResidual>0.1</timeResidual></arrival>
    <arrival><timeWeight>x</timeWeight></arrival>
    <x:nest><x:inner>1</x:inner><x:inner>2</x:inner><x:other/></x:nest>
  </origin>
  <pick publicID="smi:p1">
    <time><value>2020-01-02T03:04:06.5Z</value></time>
    <waveformID networkCode="NC" stationCode="ABC" channelCode="HHZ">smi:wf</waveformID>
    <phaseHint>P</phaseHint><polarity>Positive</polarity>
  </pick>
  <amplitude publicID="smi:amp"><genericAmplitude><value>1e-6</value></genericAmplitude>
    <snr>3.5</snr><timeWindow><begin>0</begin><end>1</end><reference>2020-01-02T03:04:06Z</reference></timeWindow>
  </amplitude>
  <focalMechanism publicID="smi:fm">
    <nodalPlanes preferredPlane="2"><nodalPlane1><strike><value>10</value></strike></nodalPlane1></nodalPlanes>
    <momentTensor publicID="smi:mt"><derivedOriginID>smi:o1</derivedOriginID>
      <dataUsed><waveType>P waves</waveType><stationCount>3</stationCount></dataUsed>
    </momentTensor>
    <waveformID networkCode="NC" stationCode="A"/><waveformID networkCode="NC" stationCode="B"/>
  </focalMechanism>
  <magnitude publicID="smi:m1"><mag><value>2.5</value></mag><type>ML</type>
    <stationMagnitudeContribution><stationMagnitudeID>smi:sm1</stationMagnitudeID><weight>1</weight></stationMagnitudeContribution>
  </magnitude>
  <stationMagnitude publicID="smi:sm1"><originID>smi:o1</originID><mag><value>2.4</value></mag></stationMagnitude>
</event>"#;

#[test]
fn reads_every_kind_of_field() {
    let s = read(doc(EVENT).as_bytes(), false).unwrap();
    assert!(s.check().is_ok());
    assert_eq!(s.table(Cls::Event).rows, 1);
    assert_eq!(
        texts(&s, Cls::Event, "event_type"),
        [Some("quarry blast".into())]
    );
    assert_eq!(
        texts(&s, Cls::Catalog, "resource_id"),
        [Some("smi:cat".into())]
    );
    assert_eq!(
        texts(&s, Cls::Origin, "depth_type"),
        [Some("from location".into())]
    );
    assert_eq!(texts(&s, Cls::Origin, "evaluation_mode"), [None]);
    assert!(s.warnings.contains(&Warning::Enum {
        attr: "evaluation_mode",
        value: "bogus".into(),
        enumeration: "EvaluationMode",
    }));
    assert_eq!(floats(&s, Cls::Origin, "latitude"), [Cell::Val(10.5)]);
    // Not finite: left to Python (whose setter raises).
    assert_eq!(
        floats(&s, Cls::Origin, "depth"),
        [Cell::Text("1e400".into())]
    );
    let Column::Time(t) = col(&s, Cls::Origin, "time") else {
        panic!()
    };
    assert_eq!(
        t[0],
        Cell::Val(Time {
            ns: 1_577_934_245_123_456_000,
            precision: 6
        })
    );
    let Column::Bool(b) = col(&s, Cls::Origin, "time_fixed") else {
        panic!()
    };
    assert_eq!(b, &[Some(true)]);
    // Two arrivals; one with a value Python must convert.
    assert_eq!(s.table(Cls::Arrival).rows, 2);
    assert_eq!(
        texts(&s, Cls::Arrival, "pick_id"),
        [Some("smi:p1".into()), Some(String::new())]
    );
    assert_eq!(
        texts(&s, Cls::Arrival, "phase"),
        [Some("P".into()), Some(String::new())]
    );
    assert_eq!(
        floats(&s, Cls::Arrival, "time_weight")[1],
        Cell::Text("x".into())
    );
    // Errors, with extra.
    let err = floats(&s, Cls::Error, "uncertainty");
    assert!(err.contains(&Cell::Val(0.5)));
    // Extras: the event's attribute, the time's element, the origin's
    // nested element (later items of one name replace earlier ones).
    let names: Vec<&str> = s.extras.iter().map(|i| i.name.as_str()).collect();
    assert!(names.contains(&"flag") && names.contains(&"note") && names.contains(&"nest"));
    let nest = s.extras.iter().find(|i| i.name == "nest").unwrap();
    let ExtraValue::Nested(start, n) = nest.value else {
        panic!()
    };
    assert_eq!(n, 2);
    let inner = &s.extras[start as usize];
    assert_eq!(inner.value, ExtraValue::Text(Some("2".into())));
    let note = s.extras.iter().find(|i| i.name == "note").unwrap();
    assert_eq!(
        note.attrib.as_deref().unwrap(),
        [
            ("a".to_string(), "1".to_string()),
            ("{urn:x}b".into(), "2".into())
        ]
    );
    let flag = s.extras.iter().find(|i| i.name == "flag").unwrap();
    assert!(flag.attribute);
    // Waveform ids: codes, "" for a missing network or station code.
    assert_eq!(s.table(Cls::WaveformStreamId).rows, 3);
    assert_eq!(
        texts(&s, Cls::WaveformStreamId, "location_code"),
        [None, None, None]
    );
    assert_eq!(
        texts(&s, Cls::WaveformStreamId, "resource_uri"),
        [Some("smi:wf".into()), None, None]
    );
    let Column::Int(p) = col(&s, Cls::NodalPlanes, "preferred_plane") else {
        panic!()
    };
    assert_eq!(p, &[Cell::Val(2)]);
    assert_eq!(floats(&s, Cls::Amplitude, "snr"), [Cell::Val(3.5)]);
}

#[test]
fn drops_events_of_bad_types() {
    let two = "<event publicID=\"a\"><type>quarry</type></event>\
               <event publicID=\"b\"><type>null</type></event>\
               <event publicID=\"c\"><type>other</type></event>";
    let s = read(doc(two).as_bytes(), false).unwrap();
    assert_eq!(s.table(Cls::Event).rows, 2);
    assert_eq!(
        texts(&s, Cls::Event, "event_type"),
        [Some("not reported".into()), Some("other event".into())]
    );
    assert_eq!(
        s.warnings,
        [Warning::EventType {
            value: "quarry".into()
        }]
    );
    let Column::List(v) = col(&s, Cls::Catalog, "events") else {
        panic!()
    };
    assert_eq!(v, &[(0, 2)]);
}

#[test]
fn reads_in_parallel_as_serially() {
    let events: String = (0..3000)
        .map(|i| EVENT.replace("smi:e1", &format!("smi:e{i}")))
        .collect();
    let text = doc(&events);
    let a = read(text.as_bytes(), false).unwrap();
    let b = read(text.as_bytes(), true).unwrap();
    assert_eq!(a.table(Cls::Event).rows, 3000);
    assert_eq!(a.tables, b.tables);
    assert_eq!(a.extras, b.extras);
    assert_eq!(a.warnings, b.warnings);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let c = pool.install(|| read(text.as_bytes(), true)).unwrap();
    assert_eq!(a.tables, c.tables);
}

#[test]
fn refuses_what_obspy_refuses() {
    let cases: &[(&str, ErrorKind)] = &[
        ("<a/>", ErrorKind::NotQuakeMl),
        (
            "<q:quakeml xmlns:q=\"http://quakeml.org/xmlns/quakeml/1.2\"/>",
            ErrorKind::NotQuakeMl,
        ),
        ("", ErrorKind::NotQuakeMl),
        ("<q:quakeml", ErrorKind::Malformed),
        (
            "<!DOCTYPE x><q:quakeml xmlns:q=\"http://quakeml.org/xmlns/quakeml/1.2\"/>",
            ErrorKind::Unsupported,
        ),
    ];
    for (text, want) in cases {
        let e = read(text.as_bytes(), false).unwrap_err();
        assert_eq!(kind(&e), *want, "{text}: {e}");
    }
    let two = doc("<event><creationInfo/><creationInfo/></event>");
    let e = read(two.as_bytes(), false).unwrap_err();
    assert_eq!(kind(&e), ErrorKind::Invalid);
    assert!(
        e.to_string().contains("Only one CreationInfo allowed."),
        "{e}"
    );
    let after = format!("{}<x/>", doc(""));
    assert_eq!(
        kind(&read(after.as_bytes(), false).unwrap_err()),
        ErrorKind::Malformed
    );
    // (lxml's limit: 256 elements, quakeml, eventParameters and event among
    // them.)
    let deep = |n| {
        doc(&format!(
            "<event>{}{}</event>",
            "<a>".repeat(n),
            "</a>".repeat(n)
        ))
    };
    assert!(read(deep(253).as_bytes(), false).is_ok());
    assert_eq!(
        kind(&read(deep(254).as_bytes(), false).unwrap_err()),
        ErrorKind::Malformed
    );
    let unclosed = format!("{HEAD}<event><a>");
    assert_eq!(
        kind(&read(unclosed.as_bytes(), false).unwrap_err()),
        ErrorKind::Malformed
    );
}

#[test]
fn finds_event_parameters_as_obspy_does() {
    // Elements before eventParameters (skipped), comments, an empty root.
    let text = "<?xml version=\"1.0\"?><!-- c --><q:quakeml \
        xmlns:q=\"http://quakeml.org/xmlns/quakeml/1.2\" xmlns=\"http://quakeml.org/xmlns/bed/1.2\">\
        <eventParameters><event publicID=\"a\"><!-- c --><type>earthquake</type></event>\
        <description>d</description></eventParameters><other/></q:quakeml>\n<!-- end -->";
    let s = read(text.as_bytes(), false).unwrap();
    assert_eq!(s.table(Cls::Event).rows, 1);
    assert_eq!(texts(&s, Cls::Catalog, "resource_id"), [None]);
    assert_eq!(texts(&s, Cls::Catalog, "description"), [Some("d".into())]);
    assert_eq!(
        s.nsmap,
        [
            (
                "q".to_string(),
                "http://quakeml.org/xmlns/quakeml/1.2".to_string()
            ),
            (String::new(), "http://quakeml.org/xmlns/bed/1.2".into())
        ]
    );
    // An empty root has no eventParameters.
    let empty = "<q:quakeml xmlns:q=\"http://quakeml.org/xmlns/quakeml/1.2\"></q:quakeml>";
    assert_eq!(
        kind(&read(empty.as_bytes(), false).unwrap_err()),
        ErrorKind::NotQuakeMl
    );
    // Children of another default namespace are not QuakeML's.
    // Its events are read, and also kept as the catalog's extra, in their
    // place among its other children.
    let other = "<q:quakeml xmlns:q=\"http://quakeml.org/xmlns/quakeml/1.2\" \
        xmlns=\"urn:other\"><eventParameters><a/><event><b>1</b></event><c/><event/>\
        </eventParameters></q:quakeml>";
    let s = read(other.as_bytes(), false).unwrap();
    assert_eq!(s.table(Cls::Event).rows, 2);
    let (start, n) = s.table(Cls::Catalog).extra[0].unwrap();
    let names: Vec<&str> = s.extras[start as usize..(start + n) as usize]
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    assert_eq!(names, ["a", "event", "c"]); // (one key per name)
    // Text, ISO-8859-1.
    let latin = b"<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?>\
        <q:quakeml xmlns:q=\"http://quakeml.org/xmlns/quakeml/1.2\" xmlns=\"http://quakeml.org/xmlns/bed/1.2\">\
        <eventParameters><description>caf\xe9</description></eventParameters></q:quakeml>";
    let s = read(latin, false).unwrap();
    assert_eq!(
        texts(&s, Cls::Catalog, "description"),
        [Some("café".into())]
    );
}

#[test]
fn round_trips_through_the_writer() {
    let s = read(doc(EVENT).as_bytes(), false).unwrap();
    let text = write(&s).unwrap();
    let again = read(text.as_bytes(), false).unwrap();
    assert_eq!(write(&again).unwrap(), text);
    assert!(text.starts_with("<?xml version='1.0' encoding='utf-8'?>\n<q:quakeml xmlns:q=\"http://quakeml.org/xmlns/quakeml/1.2\" xmlns=\"http://quakeml.org/xmlns/bed/1.2\" xmlns:x=\"urn:x\">\n  <eventParameters publicID=\"smi:cat\">\n"), "{text}");
    assert!(
        text.contains("<event publicID=\"smi:e1\" x:flag=\"yes\">"),
        "{text}"
    );
    assert!(
        text.contains("<x:note a=\"1\" x:b=\"2\">t</x:note>"),
        "{text}"
    );
    assert!(text.contains("<waveformID networkCode=\"NC\" stationCode=\"A\"></waveformID>"));
    assert!(text.contains("<nodalPlanes preferredPlane=\"2\">"));
    assert!(text.contains("<value>1e-06</value>"));
    assert!(
        text.contains("<depth>\n          <value>1e400</value>"),
        "{text}"
    );
    assert!(text.ends_with("  </eventParameters>\n</q:quakeml>\n"));
}

fn one_catalog() -> Store {
    let mut s = Store::new();
    s.push(Cls::Catalog);
    s
}

fn set_text(s: &mut Store, cls: Cls, name: &str, row: usize, value: &str) {
    let i = columns(cls).iter().position(|c| c.name == name).unwrap();
    let Column::Text(v) = &mut s.table_mut(cls).columns[i] else {
        panic!()
    };
    v[row] = Some(value.into());
}

#[test]
fn writes_an_empty_catalog() {
    let s = one_catalog();
    assert_eq!(
        write(&s).unwrap(),
        "<?xml version='1.0' encoding='utf-8'?>\n<q:quakeml xmlns=\"http://quakeml.org/xmlns/bed/1.2\" xmlns:q=\"http://quakeml.org/xmlns/quakeml/1.2\">\n  <eventParameters/>\n</q:quakeml>\n"
    );
}

#[test]
fn refuses_to_write_what_xml_cannot_hold() {
    let mut s = one_catalog();
    set_text(&mut s, Cls::Catalog, "description", 0, "a\u{1}b");
    assert_eq!(write(&s).unwrap_err().kind, ErrorKind::Invalid);
    let mut s = one_catalog();
    s.nsmap = vec![("bad prefix".into(), "urn:x".into())];
    assert!(write(&s).is_err());
    let mut s = one_catalog();
    s.nsmap = vec![("p".into(), String::new())];
    assert!(write(&s).is_err());
    let mut s = Store::new();
    assert!(write(&s).is_err()); // no catalog
    s.push(Cls::Catalog);
    s.table_mut(Cls::Catalog).extra[0] = Some((0, 1));
    assert!(write(&s).is_err()); // extra out of range
    for (name, ns, attribute, value) in [
        ("bad name", "urn:x", false, ExtraValue::Text(None)),
        ("n", "", false, ExtraValue::Text(None)),
        ("n", "urn:x", true, ExtraValue::Nested(0, 0)),
    ] {
        let mut s = one_catalog();
        s.table_mut(Cls::Catalog).extra[0] = Some((0, 1));
        s.extras.push(crate::store::ExtraItem {
            name: name.into(),
            namespace: ns.into(),
            attribute,
            value,
            attrib: None,
        });
        assert!(write(&s).is_err(), "{name}");
    }
}

#[test]
fn writes_extra_as_obspy_does() {
    let mut s = one_catalog();
    s.nsmap = vec![("q".into(), "ignored".into()), ("a".into(), "urn:a".into())];
    s.table_mut(Cls::Catalog).extra[0] = Some((0, 4));
    let item = |name: &str, ns: &str, attribute, value, attrib| crate::store::ExtraItem {
        name: name.into(),
        namespace: ns.into(),
        attribute,
        value,
        attrib,
    };
    s.extras = vec![
        item(
            "one",
            "urn:a",
            false,
            ExtraValue::Text(Some("<&>".into())),
            None,
        ),
        item(
            "two",
            "urn:b",
            false,
            ExtraValue::Nested(4, 1),
            Some(vec![("{urn:c}k".into(), "\"v\"\n".into())]),
        ),
        item(
            "three",
            "urn:b",
            true,
            ExtraValue::Text(Some("3".into())),
            None,
        ),
        item("four", "urn:b", false, ExtraValue::Text(None), None),
        item(
            "five",
            "http://quakeml.org/xmlns/bed/1.2",
            false,
            ExtraValue::Text(Some("5".into())),
            None,
        ),
    ];
    let text = write(&s).unwrap();
    assert!(text.contains("xmlns:q=\"http://quakeml.org/xmlns/quakeml/1.2\" xmlns:a=\"urn:a\" xmlns=\"http://quakeml.org/xmlns/bed/1.2\" xmlns:ns0=\"urn:b\" xmlns:ns1=\"urn:c\""), "{text}");
    assert!(text.contains("<eventParameters ns0:three=\"3\">"), "{text}");
    assert!(text.contains("<a:one>&lt;&amp;&gt;</a:one>"), "{text}");
    assert!(
        text.contains(
            "<ns0:two ns1:k=\"&quot;v&quot;&#10;\">\n      <five>5</five>\n    </ns0:two>"
        ),
        "{text}"
    );
    assert!(text.contains("<ns0:four/>"), "{text}");
}

#[test]
fn leaves_out_empty_objects_as_obspy_does() {
    let mut s = one_catalog();
    let ci = s.push(Cls::CreationInfo);
    let i = columns(Cls::Catalog)
        .iter()
        .position(|c| c.name == "creation_info")
        .unwrap();
    let Column::Child(v) = &mut s.table_mut(Cls::Catalog).columns[i] else {
        panic!()
    };
    v[0] = Some(ci);
    let text = write(&s).unwrap();
    assert!(!text.contains("creationInfo"), "{text}");
    set_text(&mut s, Cls::CreationInfo, "author", 0, "me");
    assert!(
        write(&s)
            .unwrap()
            .contains("<creationInfo>\n      <author>me</author>")
    );
}

#[test]
fn errors_name_their_kind_and_place() {
    let e = read(b"<q:quakeml", false).unwrap_err();
    assert!(e.to_string().starts_with("malformed XML: "), "{e}");
    let e = read(b"<a/>", false).unwrap_err();
    assert!(e.to_string().starts_with("not QuakeML: "), "{e}");
}

const ODD: &str = r#"<event publicID="smi:odd">
  <origin publicID="smi:o">
    <compositeTime><year><value>2020</value><uncertainty>1</uncertainty></year><month><value>1.0</value></month></compositeTime>
    <time><value>2020-01-02T03:04:05.123456789Z</value></time>
    <epicenterFixed>0</epicenterFixed><timeFixed>maybe</timeFixed>
    <originUncertainty><preferredDescription>horizontal uncertainty</preferredDescription></originUncertainty>
  </origin>
  <stationMagnitude publicID="smi:sm"><mag><value>1</value></mag><waveformID/></stationMagnitude>
  <focalMechanism publicID="smi:fm1"><nodalPlanes preferredPlane="x"/><principalAxes/></focalMechanism>
  <focalMechanism publicID="smi:fm2"><nodalPlanes preferredPlane=" 2 "/></focalMechanism>
  <comment><text>a&#13;b</text></comment>
</event>"#;

#[test]
fn reads_and_writes_unusual_values() {
    let s = read(doc(ODD).as_bytes(), false).unwrap();
    let Column::Int(year) = col(&s, Cls::CompositeTime, "year") else {
        panic!()
    };
    assert_eq!(year, &[Cell::Val(2020)]);
    let Column::Int(month) = col(&s, Cls::CompositeTime, "month") else {
        panic!()
    };
    assert_eq!(month, &[Cell::Text("1.0".into())]); // (int("1.0") fails in Python)
    let Column::Int(unc) = col(&s, Cls::IntError, "uncertainty") else {
        panic!()
    };
    assert!(unc.contains(&Cell::Val(1)));
    let Column::Time(t) = col(&s, Cls::Origin, "time") else {
        panic!()
    };
    assert_eq!(t, &[Cell::Text("2020-01-02T03:04:05.123456789Z".into())]);
    let Column::Bool(b) = col(&s, Cls::Origin, "epicenter_fixed") else {
        panic!()
    };
    assert_eq!(b, &[Some(false)]);
    let Column::Bool(b) = col(&s, Cls::Origin, "time_fixed") else {
        panic!()
    };
    assert_eq!(b, &[None]);
    // An uncertainty without an ellipsoid gets an empty one, as in ObsPy.
    assert_eq!(s.table(Cls::ConfidenceEllipsoid).rows, 1);
    let Column::Int(p) = col(&s, Cls::NodalPlanes, "preferred_plane") else {
        panic!()
    };
    assert_eq!(p[0], Cell::None);
    assert!(matches!(p[1], Cell::Val(2) | Cell::Text(_)));
    let out = write(&s).unwrap();
    assert!(
        out.contains("<month>\n            <value>1.0</value>"),
        "{out}"
    );
    assert!(
        out.contains("<value>2020-01-02T03:04:05.123456789Z</value>"),
        "{out}"
    );
    assert!(
        out.contains("<epicenterFixed>false</epicenterFixed>"),
        "{out}"
    );
    assert!(out.contains("<text>a&#13;b</text>"), "{out}");
    // Missing network and station codes are "" (as ObsPy reads them).
    assert!(
        out.contains("<waveformID networkCode=\"\" stationCode=\"\"></waveformID>"),
        "{out}"
    );
    // Nodal planes with only a preferred plane are left out (as ObsPy does).
    assert!(!out.contains("nodalPlanes"), "{out}");
    // Times outside the years 1 to 9999 cannot be written.
    let mut s = s;
    let i = columns(Cls::Origin)
        .iter()
        .position(|c| c.name == "time")
        .unwrap();
    let Column::Time(t) = &mut s.table_mut(Cls::Origin).columns[i] else {
        panic!()
    };
    t[0] = Cell::Val(Time {
        ns: i128::MAX / 4,
        precision: 6,
    });
    assert!(write(&s).is_err());
}

#[test]
fn writes_required_elements_empty() {
    // An origin's time, latitude and longitude, an arrival's pick id and
    // phase are always written.
    let text = doc(r#"<event publicID="e"><origin publicID="o"><arrival/></origin></event>"#);
    let s = read(text.as_bytes(), false).unwrap();
    let out = write(&s).unwrap();
    for tag in [
        "<time/>",
        "<latitude/>",
        "<longitude/>",
        "<pickID></pickID>",
        "<phase></phase>",
    ] {
        assert!(out.contains(tag), "{tag}: {out}");
    }
}

#[test]
fn checks_stores_made_elsewhere() {
    let mut s = one_catalog();
    s.table_mut(Cls::Catalog).columns.pop();
    assert!(s.check().unwrap_err().contains("wrong number of columns"));
    let mut s = one_catalog();
    let i = columns(Cls::Catalog)
        .iter()
        .position(|c| c.name == "description")
        .unwrap();
    s.table_mut(Cls::Catalog).columns[i] = Column::Text(vec![]);
    assert!(s.check().unwrap_err().contains("0 values for 1 objects"));
    let mut s = one_catalog();
    let i = columns(Cls::Catalog)
        .iter()
        .position(|c| c.name == "creation_info")
        .unwrap();
    s.table_mut(Cls::Catalog).columns[i] = Column::Child(vec![Some(3)]);
    assert!(s.check().unwrap_err().contains("out of range"));
    let mut s = one_catalog();
    let i = columns(Cls::Catalog)
        .iter()
        .position(|c| c.name == "events")
        .unwrap();
    s.table_mut(Cls::Catalog).columns[i] = Column::List(vec![(0, 2)]);
    assert!(s.check().unwrap_err().contains("out of range"));
    let mut s = one_catalog();
    s.extras.push(crate::store::ExtraItem {
        name: "n".into(),
        namespace: "urn:x".into(),
        attribute: false,
        value: ExtraValue::Nested(0, 5),
        attrib: None,
    });
    assert!(s.check().unwrap_err().contains("nested"));
    let mut s = one_catalog();
    s.table_mut(Cls::Catalog).extra[0] = Some((0, 0));
    s.extras.push(crate::store::ExtraItem {
        name: "n".into(),
        namespace: "urn:x".into(),
        attribute: false,
        value: ExtraValue::Text(None),
        attrib: Some(vec![("bad key".into(), "v".into())]),
    });
    s.table_mut(Cls::Catalog).extra[0] = Some((0, 1));
    assert!(write(&s).is_err());
    // A store whose links share objects or items (which could write
    // exponentially much) is refused.
    let mut s = one_catalog();
    let item = |value| crate::store::ExtraItem {
        name: "n".into(),
        namespace: "urn:x".into(),
        attribute: false,
        value,
        attrib: None,
    };
    s.extras = vec![
        item(ExtraValue::Nested(1, 1)),
        item(ExtraValue::Nested(2, 1)),
        item(ExtraValue::Text(None)),
        item(ExtraValue::Nested(2, 1)),
    ];
    s.table_mut(Cls::Catalog).extra[0] = Some((0, 1));
    assert!(s.check().unwrap_err().contains("linked twice"));
    s.extras.truncate(3);
    assert!(s.check().is_ok());
    s.table_mut(Cls::Catalog).extra[0] = Some((0, 2));
    assert!(s.check().unwrap_err().contains("linked twice"));
    let mut s = one_catalog();
    let ci = s.push(Cls::CreationInfo);
    let i = columns(Cls::Catalog)
        .iter()
        .position(|c| c.name == "creation_info")
        .unwrap();
    s.table_mut(Cls::Catalog).columns[i] = Column::Child(vec![Some(ci)]);
    assert!(s.check().is_ok());
    let e = s.push(Cls::Event);
    let j = columns(Cls::Event)
        .iter()
        .position(|c| c.name == "creation_info")
        .unwrap();
    s.table_mut(Cls::Event).columns[j] = Column::Child(vec![Some(ci); e as usize + 1]);
    assert!(s.check().unwrap_err().contains("linked twice"));
    assert_eq!(Store::default().tables.len(), Store::new().tables.len());
    assert_eq!(crate::dom::Dom::default().nodes.len(), 0);
}

#[test]
fn refuses_broken_catalog_elements() {
    for broken in [
        format!("{HEAD}<description>"),
        format!("{HEAD}<description><?xml version=\"1.0\"?></description>{TAIL}"),
    ] {
        assert_eq!(
            read(broken.as_bytes(), false).unwrap_err().kind,
            ErrorKind::Malformed,
            "{broken}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn never_panics_on_bytes(data in proptest::collection::vec(any::<u8>(), 0..400)) {
        let _ = read(&data, false);
    }

    #[test]
    fn never_panics_on_mangled_documents(cut in 0usize..2000, junk in "[<>&/a-z\"= ]{0,12}") {
        let text = doc(EVENT);
        let cut = cut.min(text.len());
        let mut mangled = text.as_bytes()[..cut].to_vec();
        mangled.extend_from_slice(junk.as_bytes());
        mangled.extend_from_slice(&text.as_bytes()[cut..]);
        if let Ok(s) = read(&mangled, false) {
            prop_assert!(s.check().is_ok());
            if let Ok(out) = write(&s) {
                let again = read(out.as_bytes(), false).unwrap();
                prop_assert_eq!(write(&again).unwrap(), out);
            }
        }
    }

    #[test]
    fn text_round_trips(text in "\\PC{0,40}") {
        let mut s = one_catalog();
        set_text(&mut s, Cls::Catalog, "description", 0, &text);
        let out = write(&s).unwrap();
        let again = read(out.as_bytes(), false).unwrap();
        let want = if text.is_empty() { None } else { Some(text.clone()) };
        prop_assert_eq!(texts(&again, Cls::Catalog, "description"), vec![want]);
    }

    #[test]
    fn floats_round_trip(x in any::<f64>().prop_filter("finite", |x| x.is_finite())) {
        let r = seis_xml::pyfmt::repr_f64(x);
        prop_assert_eq!(r.parse::<f64>().unwrap().to_bits(), x.to_bits());
    }
}

#[test]
fn leaves_names_lxml_does_not_write_to_obspy() {
    for (attr, extra) in [
        ("", "<x:a\u{feff}b/>"),
        ("", "<x:a x:b\u{feff}c=\"1\"/>"),
        ("", "<x:a b\u{feff}c=\"1\"/>"),
        (" x:b\u{feff}c=\"1\"", ""),
    ] {
        let doc = doc(&format!(
            r#"<event publicID="smi:e" xmlns:x="urn:x"{attr}>{extra}</event>"#
        ));
        let e = crate::read(doc.as_bytes(), false).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Unsupported, "{attr}{extra}");
    }
}
