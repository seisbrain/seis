//! Tests of the reader, the compilation of responses, the index, the
//! fragments and the writer. Expected values are ObsPy 1.5.2's (probed with its reader).

use seis_response::model::codes;

use crate::compile::{compilable, compile};
use crate::index::Index;
use crate::model::{Document, Filter};
use crate::time::Time;
use crate::write::{Header, Kept, NewChannel, NewNetwork, NewStation};
use crate::{ErrorKind, Part, fragment, read, write, write_new};

const HEAD: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.2"><Source>x</Source><Created>2020-01-01T00:00:00</Created>"#;

fn doc(networks: &str) -> String {
    format!("{HEAD}{networks}</FDSNStationXML>")
}

fn net(inner: &str) -> String {
    doc(&format!(r#"<Network code="N">{inner}</Network>"#))
}

const COORDS: &str = "<Latitude>1</Latitude><Longitude>2</Longitude><Elevation>3</Elevation>";

fn sta(inner: &str) -> String {
    net(&format!(
        r#"<Station code="S">{COORDS}<Site><Name>site</Name></Site>{inner}</Station>"#
    ))
}

fn cha(attrs: &str, inner: &str) -> String {
    sta(&format!(
        r#"<Channel {attrs}>{COORDS}<Depth>0</Depth>{inner}</Channel>"#
    ))
}

fn resp(inner: &str) -> String {
    cha(
        r#"code="HHZ" locationCode="00""#,
        &format!("<Response>{inner}</Response>"),
    )
}

const UNITS: &str =
    "<InputUnits><Name>M/S</Name></InputUnits><OutputUnits><Name>V</Name></OutputUnits>";

fn pz(inner: &str) -> String {
    format!(
        r#"<Stage number="1"><PolesZeros>{UNITS}<PzTransferFunctionType>LAPLACE (RADIANS/SECOND)</PzTransferFunctionType>{inner}</PolesZeros></Stage>"#
    )
}

const NORM: &str = "<NormalizationFactor>2</NormalizationFactor><NormalizationFrequency>1</NormalizationFrequency>";

fn ok(xml: &str) -> Document {
    let (_, doc) = read(xml.as_bytes(), false).unwrap_or_else(|e| panic!("{e}: {xml}"));
    let (_, par) = read(xml.as_bytes(), true).expect("parallel");
    assert_eq!(format!("{doc:?}"), format!("{par:?}"));
    doc
}

fn kind(xml: &str) -> ErrorKind {
    let e = read(xml.as_bytes(), false).expect_err(xml);
    assert_eq!(read(xml.as_bytes(), true).expect_err(xml), e);
    e.kind
}

fn stage(xml: &str) -> crate::model::Stage {
    ok(&resp(xml)).responses[0].stages[0].clone()
}

// --------------------------------------------------------------------------
// documents
// --------------------------------------------------------------------------

#[test]
fn reads_codes_dates_coordinates() {
    let d = ok(&doc(
        r#"<Network code=" N1 " startDate="2010-01-01" endDate="garbage"><Station code="S" startDate="2010-01-01T00:00:00.5Z">
        <Latitude>-1.5</Latitude><Longitude>2</Longitude><Elevation>3</Elevation><Site><Name>A &amp; B</Name></Site>
        <Channel code="HHZ" locationCode=" 00 " startDate="2011-02-03T04:05:06.123456"><Latitude>1</Latitude><Longitude>2</Longitude>
        <Elevation>3</Elevation><Depth>4</Depth><Azimuth>90</Azimuth><Dip>-90</Dip><SampleRate>100</SampleRate></Channel>
        <Channel code="BHZ" locationCode=""><Latitude>1</Latitude><Longitude>2</Longitude><Elevation>3</Elevation><Depth>4</Depth></Channel>
        </Station></Network>"#,
    ));
    assert_eq!(d.version.as_deref(), Some("1.2"));
    let n = &d.networks[0];
    assert_eq!(n.code, "N1");
    assert_eq!(n.start, Time::Ns(1_262_304_000_000_000_000));
    assert_eq!(n.end, Time::Text("garbage".into()));
    let s = &d.stations[0];
    assert_eq!((s.latitude, s.site_name.as_deref()), (-1.5, Some("A & B")));
    assert_eq!(s.start, Time::Ns(1_262_304_000_500_000_000));
    assert_eq!(s.channels, 0..2);
    let c = &d.channels[0];
    assert_eq!((c.code.as_str(), c.location.as_str()), ("HHZ", "00"));
    assert_eq!(
        (c.depth, c.azimuth, c.dip, c.sample_rate),
        (4.0, 90.0, -90.0, 100.0)
    );
    assert_eq!(c.start, Time::Ns(1_296_705_906_123_456_000));
    let c = &d.channels[1];
    assert!(c.azimuth.is_nan() && c.sample_rate.is_nan() && c.response.is_none());
    assert_eq!(c.start, Time::None);
}

#[test]
fn resolves_times_in_order() {
    let mut d = ok(&doc(
        &(r#"<Network code="N" startDate="a" endDate="b"><Station code="S" startDate="c">"#
            .to_owned()
            + COORDS
            + "<Site/></Station></Network>"),
    ));
    assert_eq!(d.time_texts(), ["a", "b", "c"]);
    assert_eq!(d.stations[0].site_name, None);
    d.resolve_times(&[Some(1), None, Some(3)]);
    assert_eq!(
        (
            &d.networks[0].start,
            &d.networks[0].end,
            &d.stations[0].start
        ),
        (&Time::Ns(1), &Time::None, &Time::Ns(3))
    );
    assert!(d.time_texts().is_empty());
}

#[test]
fn namespaces_and_foreign_elements() {
    let d = ok(
        r#"<f:FDSNStationXML xmlns:f="http://www.fdsn.org/xml/station/1" xmlns:x="urn:x" schemaVersion="1.1">
        <f:Source>x</f:Source><x:Network code="X"/><f:Network code="N" x:a="1"><x:Station code="Y"/>
        <f:Station code="S"><f:Latitude>1</f:Latitude><f:Longitude>2</f:Longitude><f:Elevation>3</f:Elevation><f:Site/>
        <Channel code="C"/></f:Station></f:Network></f:FDSNStationXML>"#,
    );
    assert_eq!((d.networks.len(), d.stations.len()), (1, 1));
    // (An unprefixed Channel is in no namespace: not a channel.)
    assert!(d.channels.is_empty());
    assert_eq!(d.root.qname, "f:FDSNStationXML");
}

#[test]
fn stations_declare_their_own_namespaces() {
    let sta = |decl: &str, p: &str| {
        format!(
            r#"<Station code="S" {decl}><{p}Latitude>1</{p}Latitude><{p}Longitude>2</{p}Longitude><{p}Elevation>3</{p}Elevation><{p}Site><{p}Name>n</{p}Name></{p}Site></Station>"#
        )
    };
    let g = r#"xmlns:g="http://www.fdsn.org/xml/station/1""#;
    let both = |second: &str| {
        doc(&format!(
            r#"<Network code="N">{}{second}</Network>"#,
            sta(g, "g:")
        ))
    };
    assert_eq!(ok(&both(&sta("", ""))).stations.len(), 2);
    // (The second station does not see the first one's declarations.)
    assert_eq!(kind(&both(&sta("", "g:"))), ErrorKind::Malformed);
    // A station in another default namespace is not a station; the one
    // after it is.
    let other = doc(&format!(
        r#"<Network code="N">{}{}</Network>"#,
        sta(r#"xmlns="urn:x""#, ""),
        sta("", "")
    ));
    assert_eq!(ok(&other).stations.len(), 1);
    // An empty station (skipped whole when read in parallel).
    assert_eq!(kind(&net(r#"<Station code="S"/>"#)), ErrorKind::Invalid);
    // Line ends in character data are normalized.
    let crlf = doc(&format!(r#"<Network code="N">{}</Network>"#, sta("", ""))
        .replace("<Name>n", "<Name>n\r\nm"));
    assert_eq!(ok(&crlf).stations[0].site_name.as_deref(), Some("n\nm"));
}

#[test]
fn every_unknown_child_is_skipped() {
    // An unknown element (and an empty one) wherever the reader looks.
    let x = "<x><y/>t</x><z/>";
    let d = ok(&doc(&format!(
        r#"<Network code="N" xml:lang="en">{x}<Operator><Agency>A</Agency>{x}<Contact>{x}<Phone>{x}<PhoneNumber>1-2</PhoneNumber></Phone></Contact></Operator>
        <Comment>{x}<Author>{x}</Author></Comment><DataAvailability>{x}</DataAvailability>
        <Station code="S">{x}{COORDS}<Site>{x}<Name>n</Name></Site>
        <Channel code="C" locationCode="">{x}{COORDS}<Depth>0</Depth><WaterLevel>1</WaterLevel><Dip minusError="1" plusError="2">0</Dip>
        <Sensor>{x}</Sensor><Equipment><CalibrationDate>2020-01-01</CalibrationDate>{x}</Equipment>
        <Response>{x}<InstrumentSensitivity>{x}<Value>1</Value></InstrumentSensitivity>
        <InstrumentPolynomial>{x}</InstrumentPolynomial>
        <Stage number="1">{x}<StageGain>{x}<Value>1</Value><Frequency>1</Frequency></StageGain><Decimation>{x}<Factor/></Decimation>
        <PolesZeros>{x}<PzTransferFunctionType>DIGITAL</PzTransferFunctionType>{NORM}<Zero>{x}<Real>1</Real><Imaginary>&gt;&apos;&quot;</Imaginary></Zero></PolesZeros></Stage>
        <Stage number="2"><Coefficients>{x}<CfTransferFunctionType>DIGITAL</CfTransferFunctionType></Coefficients></Stage>
        <Stage number="3"><ResponseList>{x}<ResponseListElement>{x}<Frequency>1</Frequency><Amplitude>1</Amplitude><Phase>1</Phase></ResponseListElement></ResponseList></Stage>
        <Stage number="4"><FIR>{x}</FIR></Stage><Stage number="5"><Polynomial>{x}</Polynomial></Stage>
        </Response></Channel></Station></Network><!-- after -->"#
    )));
    let r = &d.responses[0];
    assert_eq!(r.stages.len(), 5);
    assert_eq!(r.stages[0].decimation.factor, None);
    assert!(r.polynomial);
    assert_eq!(d.channels[0].dip, 0.0);
}

#[test]
fn allowed_characters() {
    // U+FFFD (EF BF BD) is allowed, U+FFFE and U+FFFF are not.
    let d = ok(&sta("").replace("<Name>site</Name>", "<Name>\u{fffd}</Name>"));
    assert_eq!(d.stations[0].site_name.as_deref(), Some("\u{fffd}"));
    assert_eq!(
        kind(&sta("").replace("<Name>site</Name>", "<Name>\u{ffff}</Name>")),
        ErrorKind::Malformed
    );
    // What lxml reads: names with ``._-`` and non-ASCII letters, ``>`` and
    // ``]]>`` in attribute values, ``]]`` in text, the ``xml`` prefix,
    // processing instructions with other names.
    for xml in [
        doc(r#"<Network code="N" sourceID="" alternateCode="x"/>"#),
        doc(r#"<Network code="N" sourceID="a:b"/>"#),
        doc("").replace(r#""UTF-8""#, r#"'utf-8'  standalone='yes' "#),
        doc("").replace(r#""1.0" encoding="#, "\"1.0\"\n\tencoding = "),
        doc(r#"<Network code="N"><a.b-c_d/><é/><p:é xmlns:p="u"/></Network>"#),
        doc(r#"<Network code="a>]]>b" xml:lang="en"/>"#),
        doc(r#"<Network code="N" xmlns:xml="http://www.w3.org/XML/1998/namespace"/>"#),
        doc(r#"<Network code="N"><Description>a]]b]</Description><?xmlx y?></Network>"#),
        doc(r#"<Network code="N" xmlns:p="u" xmlns:q="v" p:a="1" q:a="2"/>"#),
    ] {
        ok(&xml);
    }
}

#[test]
fn first_of_duplicate_elements() {
    let d = ok(&sta("").replace(
        "<Latitude>1</Latitude>",
        "<Latitude>1</Latitude><Latitude>91</Latitude>",
    ));
    assert_eq!(d.stations[0].latitude, 1.0);
}

#[test]
fn text_as_lxml_reads_it() {
    // Text before the first child node, CDATA and references included.
    let d = ok(&sta("").replace(
        "<Name>site</Name>",
        "<Name>a<![CDATA[<b>]]>&#x43;&lt;<!-- c -->ignored</Name>",
    ));
    assert_eq!(d.stations[0].site_name.as_deref(), Some("a<b>C<"));
    let d = ok(&sta("").replace("<Name>site</Name>", "<Name><x/>y</Name>"));
    assert_eq!(d.stations[0].site_name.as_deref(), Some(""));
    let d = ok(&sta("").replace("<Name>site</Name>", "<Name><?pi?></Name>"));
    assert_eq!(d.stations[0].site_name.as_deref(), Some(""));
    let d = ok(&sta("").replace("<Name>site</Name>", "<Name/>"));
    assert_eq!(d.stations[0].site_name.as_deref(), Some(""));
}

#[test]
fn channels_obspy_drops_or_skips() {
    let d = ok(&sta(
        r#"<Channel/><Channel xmlns:q="urn:q"/><Channel code="A" locationCode="0"><Latitude>1</Latitude></Channel>
        <Channel locationCode="1"><Latitude>1</Latitude></Channel>"#,
    ));
    assert!(d.channels.is_empty());
    assert_eq!(d.dropped.len(), 2);
    assert_eq!(d.dropped[0].code.as_deref(), Some("A"));
    assert_eq!(d.dropped[1].code, None);
    assert_eq!(d.dropped[0].station_code.as_deref(), Some("S"));
    assert_eq!(d.stations[0].child_channels, [None, None, None, None]);
}

#[test]
fn checked_values() {
    let d = ok(&cha(
        r#"code="C" locationCode="""#,
        r#"<Sensor><CalibrationDate>2020-01-01</CalibrationDate></Sensor><Equipment><CalibrationDate>x</CalibrationDate></Equipment>
        <DataAvailability><Extent start="a" end="b"/><Span start="c" end="d" numberSegments="1" maximumTimeTear="1"/></DataAvailability>
        <DataAvailability><Span/></DataAvailability>"#,
    ));
    assert_eq!(d.checked_times, ["2020-01-01", "x", "a", "b", "c", "d"]);
    ok(&sta(
        r#"<Comment id="1"><Value>x</Value><Author><Email>a@b.c</Email><Phone><PhoneNumber>555-1234</PhoneNumber></Phone></Author></Comment>"#,
    ));
    ok(&sta(
        r#"<Operator><Agency>A</Agency><Contact><Name>x</Name></Contact></Operator><Identifier type="DOI">10.1/x</Identifier><Identifier>a:b</Identifier>"#,
    ));
    ok(&net(
        "<TotalNumberStations>x</TotalNumberStations><SelectedNumberStations>1</SelectedNumberStations><Operator><Agency>A</Agency></Operator>",
    ));
    ok(&sta(
        r#"<TotalNumberChannels>2</TotalNumberChannels><WaterLevel>1</WaterLevel><Equipment/><Comment id="x"/>"#,
    ));
    ok(&sta(r#"<DataAvailability><Extent/></DataAvailability>"#));
}

#[test]
fn invalid_as_obspy_raises() {
    let invalid = [
        doc(r#"<Network/>"#),
        net(r#"<Station code="S"><Site/></Station>"#),
        net(&format!(r#"<Station code="S">{COORDS}</Station>"#)),
        net(&format!(r#"<Station>{COORDS}<Site/></Station>"#)),
        sta(
            r#"<Channel code="C"><Latitude>1</Latitude><Longitude>2</Longitude><Elevation>3</Elevation><Depth>0</Depth></Channel>"#,
        ),
        sta(
            r#"<Channel locationCode=""><Latitude>1</Latitude><Longitude>2</Longitude><Elevation>3</Elevation><Depth>0</Depth></Channel>"#,
        ),
        sta("").replace("<Latitude>1</Latitude>", "<Latitude>91</Latitude>"),
        sta("").replace("<Longitude>2</Longitude>", "<Longitude>-inf</Longitude>"),
        cha(r#"code="C" locationCode="""#, "<Azimuth>360.5</Azimuth>"),
        cha(r#"code="C" locationCode="""#, "<Dip>-91</Dip>"),
        cha(r#"code="C" locationCode="""#, "<ClockDrift>-1</ClockDrift>"),
        cha(
            r#"code="C" locationCode="""#,
            r#"<Dip minusError="x">1</Dip>"#,
        ),
        cha(
            r#"code="C" locationCode="""#,
            "<Sensor><CalibrationDate/></Sensor>",
        ),
        sta(r#"<Operator/>"#),
        sta(r#"<Operator><Agency/></Operator>"#),
        sta(r#"<Operator><Agency>A</Agency><Contact><Email>bad</Email></Contact></Operator>"#),
        sta(r#"<Comment><Author><Phone><PhoneNumber>12</PhoneNumber></Phone></Author></Comment>"#),
        sta(r#"<Comment><Author><Phone/></Author></Comment>"#),
        sta(r#"<Comment id="-1"/>"#),
        sta(r#"<Identifier type="DOI"/>"#),
        sta(r#"<DataAvailability><Span start="a" end="b" numberSegments="1"/></DataAvailability>"#),
        sta(r#"<DataAvailability><Extent/><Span end="b" numberSegments="1"/></DataAvailability>"#),
        sta(
            r#"<DataAvailability><Extent/><Span start="a" numberSegments="1"/></DataAvailability>"#,
        ),
        sta(r#"<DataAvailability><Extent/><Span start="a" end="b"/></DataAvailability>"#),
        sta(
            r#"<DataAvailability><Extent/><Span start="a" end="b" numberSegments="1.0"/></DataAvailability>"#,
        ),
        sta(
            r#"<DataAvailability><Extent/><Span start="a" end="b" numberSegments="1" maximumTimeTear="x"/></DataAvailability>"#,
        ),
        sta("<TotalNumberChannels>-1</TotalNumberChannels>"),
        net("<SelectedNumberStations>-2</SelectedNumberStations>"),
        resp(r#"<Stage><StageGain><Value>1</Value><Frequency>1</Frequency></StageGain></Stage>"#),
        resp(
            r#"<Stage number="1.0"><StageGain><Value>1</Value><Frequency>1</Frequency></StageGain></Stage>"#,
        ),
        resp(r#"<Stage number="1"><StageGain><Value>1</Value></StageGain></Stage>"#),
        // (A comment is a child: the stage is not skipped as empty.)
        resp(r#"<Stage number="1"><!-- c --></Stage>"#),
        resp(r#"<Stage number="1"><Decimation/></Stage>"#),
        resp(&pz(NORM).replace("<NormalizationFrequency>1</NormalizationFrequency>", "")),
        resp(&pz(&format!("{NORM}<Zero><Real>1</Real></Zero>"))),
        resp(&pz(&format!("{NORM}<Pole><Imaginary>1</Imaginary></Pole>"))),
        resp(&pz(&format!(
            "{NORM}<Zero><Real>x</Real><Imaginary/></Zero>"
        ))),
        resp(&pz(NORM).replace("LAPLACE (RADIANS/SECOND)", "FOO")),
        resp(&pz(NORM).replace("LAPLACE (RADIANS/SECOND)", "LAPLACE")),
        resp(&pz(NORM).replace(
            "<PzTransferFunctionType>LAPLACE (RADIANS/SECOND)</PzTransferFunctionType>",
            "",
        )),
        resp(
            r#"<Stage number="1"><Coefficients><CfTransferFunctionType>ANALOG</CfTransferFunctionType></Coefficients></Stage>"#,
        ),
        resp(
            r#"<Stage number="1"><Coefficients><CfTransferFunctionType>DIGITAL</CfTransferFunctionType><Numerator>x</Numerator></Coefficients></Stage>"#,
        ),
        resp(
            r#"<Stage number="1"><Coefficients><CfTransferFunctionType>DIGITAL</CfTransferFunctionType><Denominator number="q">1</Denominator></Coefficients></Stage>"#,
        ),
        resp(
            r#"<Stage number="1"><FIR><NumeratorCoefficient i="1.5">1</NumeratorCoefficient></FIR></Stage>"#,
        ),
        resp(r#"<Stage number="1"><FIR><NumeratorCoefficient/></FIR></Stage>"#),
        resp(
            r#"<Stage number="1"><FIR><NumeratorCoefficient>nan</NumeratorCoefficient></FIR></Stage>"#,
        ),
        resp(
            r#"<Stage number="1"><Coefficients><Numerator> NaN </Numerator></Coefficients></Stage>"#,
        ),
        resp(
            r#"<Stage number="1"><ResponseList><ResponseListElement><Frequency>1</Frequency><Amplitude>1</Amplitude></ResponseListElement></ResponseList></Stage>"#,
        ),
        resp(
            r#"<Stage number="1"><ResponseList><ResponseListElement><Frequency>1</Frequency><Amplitude>1</Amplitude><Phase>400</Phase></ResponseListElement></ResponseList></Stage>"#,
        ),
        resp(r#"<Stage number="1"><Polynomial><Coefficient>x</Coefficient></Polynomial></Stage>"#),
        resp(
            r#"<InstrumentPolynomial><Coefficient number="x">1</Coefficient></InstrumentPolynomial>"#,
        ),
    ];
    for xml in invalid {
        assert_eq!(kind(&xml), ErrorKind::Invalid, "{xml}");
    }
}

#[test]
fn unsupported_left_to_obspy() {
    let unsupported = [
        net(r#"<Comment id="-9223372036854775809"><Value>x</Value></Comment>"#),
        net(r#"<x:a xmlns:x="u"><x:b><!--c--></x:b></x:a>"#),
        net(r#"<x:a xmlns:x="u"><?p?></x:a>"#),
        net(r#"<x:a xmlns:x="u"><b xmlns=""/></x:a>"#),
        net(r#"<a xmlns=""><!--c--></a>"#),
        sta("").replace("<Latitude>1</Latitude>", "<Latitude>x</Latitude>"),
        sta("").replace("<Latitude>1</Latitude>", "<Latitude>nan</Latitude>"),
        sta("").replace("<Latitude>1</Latitude>", "<Latitude/>"),
        sta("").replace("<Latitude>1</Latitude>", "<Latitude>\u{661}</Latitude>"),
        sta("").replace(
            "<Latitude>1</Latitude>",
            "<Latitude plusError=\"\u{661}\">1</Latitude>",
        ),
        sta("<WaterLevel>x</WaterLevel>"),
        sta(
            "<DataAvailability><Extent/><Span start=\"a\" end=\"b\" numberSegments=\"\u{661}\"/></DataAvailability>",
        ),
        sta(
            "<DataAvailability><Extent/><Span start=\"a\" end=\"b\" numberSegments=\"1\" maximumTimeTear=\"\u{661}\"/></DataAvailability>",
        ),
        sta("<TotalNumberChannels>99999999999999999999</TotalNumberChannels>"),
        resp("<Stage number=\"\u{661}\"/>"),
        resp(&pz(NORM).replace("LAPLACE (RADIANS/SECOND)", "LAPLACE (\u{212a})")),
        resp(&pz(NORM).replace(
            "<NormalizationFactor>2</NormalizationFactor>",
            "<NormalizationFactor>\u{661}</NormalizationFactor>",
        )),
        resp(
            "<Stage number=\"1\"><FIR><NumeratorCoefficient i=\"\u{661}\">1</NumeratorCoefficient></FIR></Stage>",
        ),
        resp(
            "<Stage number=\"1\"><FIR><NumeratorCoefficient>\u{661}</NumeratorCoefficient></FIR></Stage>",
        ),
        resp(
            "<Stage number=\"1\"><StageGain><Value>1</Value><Frequency>1</Frequency></StageGain><Decimation><Factor>\u{661}</Factor></Decimation></Stage>",
        ),
        doc("").replace(r#"version="1.0""#, r#"version="1.1""#),
        format!("<!DOCTYPE x>{}", doc("")),
        doc("").replace(
            "http://www.fdsn.org/xml/station/1",
            "http://www.fdsn.org/xml/station/2",
        ),
        doc("").replace("UTF-8", "UTF-16"),
        doc("").replace("UTF-8", "windows-1252"),
        "\u{feff}".to_owned() + &doc("").replace("UTF-8", "UTF-16"),
    ];
    for xml in unsupported {
        assert_eq!(kind(&xml), ErrorKind::Unsupported, "{xml}");
    }
    assert_eq!(
        read(&[0xff, 0xfe, b'<', 0], false).unwrap_err().kind,
        ErrorKind::Unsupported
    );
}

#[test]
fn identifiers_that_are_not_uris_are_read_and_noted() {
    for xml in [
        doc(r#"<Network code="N" sourceID="nocolon"/>"#),
        sta("").replace(r#"code="S""#, r#"code="S" sourceID=" :x""#),
        cha(r#"code="C" locationCode="" sourceID="x: ""#, ""),
        sta("<Identifier>nocolon</Identifier>"),
        sta("<Identifier/>"),
        sta("<Identifier> :x</Identifier>"),
        sta("<Identifier>\u{a0}:x</Identifier>"),
        // (of a channel ObsPy drops, too)
        sta(r#"<Channel code="C" locationCode="" sourceID="x"/>"#),
    ] {
        assert!(ok(&xml).not_uris, "{xml}");
    }
    let good = sta("<Identifier type=\"DOI\">x</Identifier>")
        .replace(r#"code="S""#, r#"code="S" sourceID="FDSN:\u{e9}""#);
    assert!(!ok(&good).not_uris);
}

#[test]
fn codes_and_emails_outside_ascii() {
    let space = "\u{a0}\u{2003}\u{e9}A \u{3000}";
    let d = ok(
        &cha(&format!(r#"code="{space}" locationCode="{space}""#), "")
            .replace(r#"code="S""#, &format!(r#"code="{space}""#)),
    );
    assert_eq!(d.stations[0].code, "\u{e9}A");
    assert_eq!(d.channels[0].code, "\u{e9}A");
    assert_eq!(d.channels[0].location, "\u{e9}A");
    let contact = |email: &str| {
        sta(&format!(
            "<Operator><Agency>A</Agency><Contact><Email>{email}</Email></Contact></Operator>"
        ))
    };
    ok(&contact("\u{e9}@b"));
    assert_eq!(kind(&contact("\u{e9}")), ErrorKind::Invalid);
}

#[test]
fn malformed_and_not_stationxml() {
    let malformed = [
        String::new(),
        "x".to_owned(),
        " <?xml version=\"1.0\"?><a/>".to_owned(),
        doc("<Network code=\"N\">"),
        doc("") + "<a/>",
        doc("") + "x",
        doc("") + "&#32;",
        "&#32;".to_owned() + &doc(""),
        doc("<Network code=\"N\"></Station></Network>"),
        doc("<Network code=\"N\" code=\"M\"/>"),
        doc("<Network code=\"N\">&bogus;</Network>"),
        doc("<Network code=\"N\">&#0;</Network>"),
        doc("<Network code=\"N\">&#xZZ;</Network>"),
        doc("<Network code=\"N\"><!-- a -- b --></Network>"),
        doc("<Network code=\"N\"><p:x/></Network>"),
        sta("").replace("<Name>site</Name>", "<Name>a<b></Name>"),
        sta("").replace("<Name>site</Name>", "<Name><?xml version=\"1.0\"?></Name>"),
        net("<Station code=\"S\"><Site><Name>"),
        net("<Station code=\"S\"><Site><Name>x<!--"),
        net("<Station code=\"S\"><Site><Name><x>"),
        net("<Station code=\"S\"><Site><Name>x<!-- c -->"),
        doc(r#"<Network code="a&b"/>"#),
        doc(r#"<Network code="N"><Station code="&bogus;"/></Network>"#),
        doc(r#"<Network code="N"><Channel/></Network>"#.replace("<Channel/>", "<Channel code='1' code='2'/>").as_str()),
        doc(r#"<Network code="N" xmlns:p="&bogus;"/>"#),
        doc("<Network code=\"N\"><Station code=\"S\"><Site/></Station x>"),
        doc("<Network code=\"N\">&#1;</Network>"),
        doc("<Network code=\"N\">\u{fffe}</Network>"),
        doc("<Network code=\"N\">\u{1}</Network>"),
        doc("<Network code=\"N\" a=\"&#1;\"/>"),
        sta("<Description><?xml version=\"1.0\"?></Description>"),
        sta("").replace("<Site>", "<Site><?xml version=\"1.0\"?>"),
        // Names, namespaces, processing instructions, character data.
        doc(r#"<Network code="<N"/>"#),
        doc(r#"<Network code="N"startDate="2000-01-01"/>"#),
        doc(r#"<Network code="N"><Description>a]]>b</Description></Network>"#),
        doc(r#"<Network code="N"><?XmL x?></Network>"#),
        doc(r#"<Network code="N"><? x?></Network>"#),
        doc(r#"<Network code="N"><a:b:c xmlns:a="u"/></Network>"#),
        doc(r#"<Network code="N"><a: xmlns:a="u"/></Network>"#),
        doc(r#"<Network code="N"><1a/></Network>"#),
        doc(r#"<Network code="N"><a$/></Network>"#),
        doc(r#"<Network code="N" 1a="x"/>"#),
        doc(r#"<Network code="N" xmlns:xml="urn:x"/>"#),
        doc(r#"<Network code="N" xmlns:p="http://www.w3.org/XML/1998/namespace"/>"#),
        doc(r#"<Network code="N" xmlns:xmlns="urn:x"/>"#),
        doc(r#"<Network code="N" xmlns:p="http://www.w3.org/2000/xmlns/"/>"#),
        doc(r#"<Network code="N" xmlns:p=""/>"#),
        doc(r#"<Network code="N" xmlns:p="u" xmlns:q="u" p:a="1" q:a="2"/>"#),
        // XML declarations.
        doc("").replace(r#"" encoding"#, r#""<encoding"#),
        doc("").replace(r#"" encoding"#, r#""encoding"#),
        doc("").replace(r#"version="1.0" encoding="UTF-8""#, r#"encoding="UTF-8" version="1.0""#),
        doc("").replace(r#""UTF-8""#, r#""UTF-8" standalone="maybe""#),
        doc("").replace(r#"encoding="UTF-8""#, r#"standalone="no" encoding="UTF-8""#),
        doc("").replace(r#""UTF-8""#, r#""UTF-8" foo="1""#),
        doc("").replace(r#""1.0""#, r#""1.0'"#),
        doc("").replace(r#""1.0""#, r#""2.0""#),
        doc("").replace(r#""1.0""#, r#""1.x""#),
        doc("").replace(r#"version="1.0" encoding="UTF-8""#, ""),
    ];
    for xml in malformed {
        assert_eq!(kind(&xml), ErrorKind::Malformed, "{xml}");
    }
    assert_eq!(
        kind(&[0xc3, 0x28].map(char::from).iter().collect::<String>()),
        ErrorKind::Malformed
    );
    assert_eq!(
        read(&[b'<', 0xc3, 0x28, b'/', b'>'], false)
            .unwrap_err()
            .kind,
        ErrorKind::Malformed
    );
    for xml in [
        "<FDSNStationXML/>",
        r#"<Other xmlns="http://www.fdsn.org/xml/station/1"/>"#,
        r#"<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/"/>"#,
        r#"<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1x"/>"#,
    ] {
        assert_eq!(kind(xml), ErrorKind::NotStationXml, "{xml}");
    }
    // (``.`` matches any character in ObsPy's pattern.)
    assert_eq!(
        kind(r#"<FDSNStationXML xmlns="http://wwwxfdsn.org/xml/station/1"/>"#),
        ErrorKind::Unsupported
    );
}

#[test]
fn encodings() {
    let latin: Vec<u8> = doc(r#"<Network code="N"><Description>café</Description></Network>"#)
        .replace("UTF-8", "ISO-8859-1")
        .chars()
        .map(|c| u8::try_from(c).expect("latin-1"))
        .collect();
    let (text, d) = read(&latin, false).expect("latin-1");
    assert!(matches!(text, std::borrow::Cow::Owned(_)) && text.contains("café"));
    assert_eq!(d.networks.len(), 1);
    let ascii = doc("").replace("UTF-8", "latin1");
    assert!(matches!(
        read(ascii.as_bytes(), false).unwrap().0,
        std::borrow::Cow::Borrowed(_)
    ));
    ok(&doc("").replace("UTF-8", "us-ascii"));
    ok(&doc("").replace("encoding=\"UTF-8\"", "encoding='utf8'"));
    ok(&doc("").replace(" encoding=\"UTF-8\"", ""));
    ok(&doc("").replace("<?xml version=\"1.0\" encoding=\"UTF-8\"?>", ""));
    assert_eq!(
        kind(&doc("").replace("encoding=\"UTF-8\"", "encoding=\"UTF-8")),
        ErrorKind::Malformed
    );
    assert_eq!(
        kind(
            &doc("")
                .replace("UTF-8", "us-ascii")
                .replace("x</Source>", "\u{e9}</Source>")
        ),
        ErrorKind::Unsupported
    );
    let bom = [&[0xef, 0xbb, 0xbf][..], doc("").as_bytes()].concat();
    let (text, _) = read(&bom, false).expect("bom");
    assert!(text.starts_with("<?xml"));
    // (quick-xml would skip a second one, and lxml refuses it.)
    for rest in [doc(""), "<a/>".to_owned()] {
        let two = [&[0xef, 0xbb, 0xbf, 0xef, 0xbb, 0xbf][..], rest.as_bytes()].concat();
        assert_eq!(
            read(&two, false).expect_err("two").kind,
            ErrorKind::Malformed
        );
    }
}

// --------------------------------------------------------------------------
// responses
// --------------------------------------------------------------------------

#[test]
fn poles_and_zeros() {
    let s = stage(&pz(
        "<NormalizationFactor>nan</NormalizationFactor><NormalizationFrequency>1</NormalizationFrequency><Zero><Real>-0.0</Real><Imaginary>x</Imaginary></Zero><Pole><Real/><Imaginary>2</Imaginary></Pole>",
    ));
    let Filter::PolesZeros {
        transfer,
        normalization_factor,
        zeros,
        poles,
        ..
    } = &s.filter
    else {
        panic!("{s:?}");
    };
    assert_eq!(transfer, "LAPLACE (RADIANS/SECOND)");
    assert!(normalization_factor.is_nan());
    assert!(zeros[0].re.is_sign_positive() && zeros[0].re == 0.0 && zeros[0].im == 0.0);
    assert_eq!((poles[0].re, poles[0].im), (0.0, 2.0));
    assert_eq!(
        (s.input_units.as_deref(), s.output_units.as_deref()),
        (Some("M/S"), Some("V"))
    );
    let types = [
        ("laplace (hz)", "LAPLACE (HERTZ)"),
        ("Laplace hertz", "LAPLACE (HERTZ)"),
        ("radian laplace", "LAPLACE (RADIANS/SECOND)"),
        ("z digital", "DIGITAL (Z-TRANSFORM)"),
    ];
    for (given, want) in types {
        let s = stage(&pz(NORM).replace("LAPLACE (RADIANS/SECOND)", given));
        let Filter::PolesZeros { transfer, .. } = &s.filter else {
            panic!()
        };
        assert_eq!(transfer, want);
    }
    // Without a factor ObsPy 1.5 calculates one, or raises.
    for factor in [
        "<NormalizationFactor>x</NormalizationFactor>",
        "<NormalizationFactor/>",
        "",
    ] {
        let xml = resp(&pz(NORM).replace("<NormalizationFactor>2</NormalizationFactor>", factor));
        assert_eq!(kind(&xml), ErrorKind::Unsupported, "{xml}");
    }
}

#[test]
fn other_stage_types() {
    for (cf, want) in [
        ("analog rad", "ANALOG (RADIANS/SECOND)"),
        ("ANALOG (HZ)", "ANALOG (HERTZ)"),
        ("Digital", "DIGITAL"),
    ] {
        let s = stage(&format!(
            r#"<Stage number="1"><Coefficients>{UNITS}<CfTransferFunctionType>{cf}</CfTransferFunctionType><Numerator number="0">1</Numerator><Denominator>2</Denominator></Coefficients></Stage>"#
        ));
        assert_eq!(
            s.filter,
            Filter::Coefficients {
                transfer: want.into(),
                numerator: vec![1.0],
                denominator: vec![2.0]
            }
        );
    }
    let s = stage(
        r#"<Stage number="2"><FIR><Symmetry>EVEN</Symmetry><NumeratorCoefficient i="1"> 0.5 </NumeratorCoefficient></FIR></Stage>"#,
    );
    assert_eq!(
        s.filter,
        Filter::Fir {
            symmetry: Some("EVEN".into()),
            coefficients: vec![0.5]
        }
    );
    let s = stage(
        r#"<Stage number="1"><ResponseList><ResponseListElement><Frequency>1</Frequency><Amplitude>2</Amplitude><Phase>-3</Phase></ResponseListElement><x/></ResponseList></Stage>"#,
    );
    assert_eq!(
        s.filter,
        Filter::List {
            frequency: vec![1.0],
            amplitude: vec![2.0],
            phase: vec![-3.0]
        }
    );
    let s = stage(
        r#"<Stage number="1"><Polynomial><ApproximationType>FOO</ApproximationType><FrequencyLowerBound>0</FrequencyLowerBound><FrequencyUpperBound>1</FrequencyUpperBound><Coefficient number="0">1</Coefficient><Coefficient>2</Coefficient></Polynomial></Stage>"#,
    );
    assert_eq!(
        s.filter,
        Filter::Polynomial {
            coefficients: vec![1.0, 2.0]
        }
    );
    // ObsPy's order of precedence, whatever the order in the document.
    let s = stage(&format!(
        r#"<Stage number="1"><FIR/><PolesZeros>{UNITS}<PzTransferFunctionType>DIGITAL</PzTransferFunctionType>{NORM}</PolesZeros></Stage>"#
    ));
    assert!(matches!(s.filter, Filter::PolesZeros { .. }));
}

#[test]
fn gains_decimations_and_skipped_stages() {
    let d = ok(&resp(
        r#"<InstrumentSensitivity><Value>x</Value><Frequency>nan</Frequency><InputUnits><Name>M/S</Name></InputUnits></InstrumentSensitivity>
        <InstrumentPolynomial><ApproximationType>MACLAURIN</ApproximationType><Coefficient>1</Coefficient><x/></InstrumentPolynomial>
        <Stage number="1"/><Stage number="3">text</Stage>
        <Stage number=" 4 "><StageGain><Value>2</Value><Frequency>1</Frequency><x/></StageGain>
        <Decimation><InputSampleRate>100</InputSampleRate><Factor>2.0</Factor><Offset>0</Offset><Delay>0</Delay><Correction>0</Correction><x/></Decimation></Stage>
        <Stage number="5"><StageGain><Value>3</Value><Frequency>1</Frequency></StageGain><Decimation><InputSampleRate>50</InputSampleRate><Factor>1</Factor><Offset>0</Offset><Delay>0</Delay><Correction>0</Correction></Decimation></Stage>"#,
    ));
    let r = &d.responses[0];
    let s = r.sensitivity.as_ref().unwrap();
    assert_eq!(s.value, None);
    assert!(s.frequency.unwrap().is_nan());
    assert!(r.polynomial);
    assert_eq!(
        r.stages.iter().map(|s| s.number).collect::<Vec<_>>(),
        [4, 5]
    );
    let s = &r.stages[0];
    assert_eq!((s.gain, s.gain_frequency), (Some(2.0), Some(1.0)));
    assert_eq!(s.decimation.factor, None);
    assert!(!s.decimation.complete() && !s.decimation.absent());
    assert!(r.stages[1].decimation.complete());
    // (The first stage takes the sensitivity's input units.)
    assert_eq!(s.input_units.as_deref(), Some("M/S"));
}

#[test]
fn units_fixed_as_obspy() {
    let gain = |n: u32| {
        format!(
            r#"<Stage number="{n}"><StageGain><Value>2</Value><Frequency>1</Frequency></StageGain></Stage>"#
        )
    };
    let fir = |n: u32, i: &str, o: &str| {
        format!(
            r#"<Stage number="{n}"><FIR><InputUnits><Name>{i}</Name></InputUnits><OutputUnits><Name>{o}</Name></OutputUnits><Symmetry>NONE</Symmetry></FIR></Stage>"#
        )
    };
    let d = ok(&resp(&format!(
        "{}{}{}{}",
        gain(1),
        fir(2, "V", "COUNTS"),
        gain(3),
        fir(4, "COUNTS", "COUNTS")
    )));
    let units: Vec<_> = d.responses[0]
        .stages
        .iter()
        .map(|s| (s.input_units.as_deref(), s.output_units.as_deref()))
        .collect();
    // Stage 1 takes stage 2's input as output (and keeps no input: it has
    // an output); stage 3 the previous output.
    assert_eq!(
        units,
        [
            (None, Some("V")),
            (Some("V"), Some("COUNTS")),
            (Some("COUNTS"), Some("COUNTS")),
            (Some("COUNTS"), Some("COUNTS"))
        ]
    );
    let d = ok(&resp(&format!("{}{}", fir(1, "V", "COUNTS"), gain(2))));
    assert_eq!(
        d.responses[0].stages[1].input_units.as_deref(),
        Some("COUNTS")
    );
    let d = ok(&resp(&format!("{}{}", gain(1), fir(2, "V", "COUNTS"))));
    assert_eq!(d.responses[0].stages[0].input_units, None);
    // The backward pass: a gain-only stage after a stage without units.
    let none = r#"<Stage number="1"><FIR><Symmetry>NONE</Symmetry></FIR></Stage>"#;
    let d = ok(&resp(&format!(
        "{none}{}{}",
        gain(2),
        fir(3, "V", "COUNTS")
    )));
    let s = &d.responses[0].stages[1];
    assert_eq!(
        (s.input_units.as_deref(), s.output_units.as_deref()),
        (Some("V"), Some("V"))
    );
    let d = ok(&resp(&format!(
        "<InstrumentSensitivity><Value>1</Value><InputUnits><Name>M</Name></InputUnits></InstrumentSensitivity>{}",
        gain(1)
    )));
    assert_eq!(d.responses[0].stages[0].input_units.as_deref(), Some("M"));
    assert_eq!(d.responses[0].stages[0].output_units, None);
}

// --------------------------------------------------------------------------
// compilation
// --------------------------------------------------------------------------

fn response(stages: &str) -> crate::model::Response {
    ok(&resp(stages)).responses[0].clone()
}

#[test]
fn compiles_each_kind() {
    let dec = "<Decimation><InputSampleRate>100</InputSampleRate><Factor>1</Factor><Offset>0</Offset><Delay>0</Delay><Correction>0.5</Correction></Decimation>";
    let gain = "<StageGain><Value>4</Value><Frequency>1</Frequency></StageGain>";
    let r = response(&format!(
        r#"<InstrumentSensitivity><Value>8</Value><Frequency>0</Frequency><InputUnits><Name>M/S</Name></InputUnits></InstrumentSensitivity>
        <Stage number="1"><PolesZeros><OutputUnits><Name>V</Name></OutputUnits><PzTransferFunctionType>LAPLACE (HERTZ)</PzTransferFunctionType>{NORM}<Zero><Real>1</Real><Imaginary>2</Imaginary></Zero><Pole><Real>3</Real><Imaginary>4</Imaginary></Pole></PolesZeros>{gain}</Stage>
        <Stage number="2"><Coefficients>{UNITS}<CfTransferFunctionType>ANALOG (RADIANS/SECOND)</CfTransferFunctionType><Numerator>1</Numerator><Denominator>2</Denominator></Coefficients></Stage>
        <Stage number="3"><Coefficients>{UNITS}<CfTransferFunctionType>ANALOG (HERTZ)</CfTransferFunctionType></Coefficients></Stage>
        <Stage number="4"><Coefficients>{UNITS}<CfTransferFunctionType>DIGITAL</CfTransferFunctionType></Coefficients>{dec}</Stage>
        <Stage number="5"><FIR>{UNITS}<Symmetry>NONE</Symmetry><NumeratorCoefficient>1</NumeratorCoefficient></FIR></Stage>
        <Stage number="6"><FIR>{UNITS}<Symmetry>ODD</Symmetry></FIR></Stage>
        <Stage number="7"><FIR>{UNITS}<Symmetry>EVEN</Symmetry></FIR></Stage>
        <Stage number="8"><ResponseList>{UNITS}<ResponseListElement><Frequency>1</Frequency><Amplitude>2</Amplitude><Phase>3</Phase></ResponseListElement></ResponseList></Stage>
        <Stage number="9"><Polynomial>{UNITS}<Coefficient>1</Coefficient></Polynomial></Stage>
        <Stage number="10"><PolesZeros>{UNITS}<PzTransferFunctionType>LAPLACE (RADIANS/SECOND)</PzTransferFunctionType>{NORM}</PolesZeros>{gain}</Stage>
        <Stage number="11">{gain}</Stage>"#
    ));
    assert!(compilable(&r));
    let c = compile(&r, None, None);
    assert_eq!((c.sensitivity, c.sensitivity_frequency), (8.0, 0.0));
    let kinds: Vec<i64> = c.stages.iter().map(|s| s.kind).collect();
    assert_eq!(
        kinds,
        [
            codes::PZ_LAPLACE_HERTZ,
            codes::CF_ANALOG_RADIANS,
            codes::CF_ANALOG_HERTZ,
            codes::CF_DIGITAL,
            codes::FIR_NONE,
            codes::FIR_ODD,
            codes::FIR_EVEN,
            codes::LIST,
            codes::POLYNOMIAL,
            codes::PZ_LAPLACE_RADIANS,
            codes::GAIN
        ]
    );
    let s = &c.stages[0];
    assert_eq!(
        (s.a0, s.normalization_frequency, s.gain, s.gain_frequency),
        (2.0, 1.0, 4.0, 1.0)
    );
    // A poles-and-zeros stage with a gain gets ObsPy's filled decimation.
    assert!(s.input_rate.is_nan() && s.correction == 0.0);
    assert_eq!(s.input_units.as_deref(), Some("M/S"));
    assert_eq!((s.zeros.len(), s.poles.len()), (1, 1));
    assert!(c.stages[1].gain.is_nan() && c.stages[1].correction.is_nan());
    assert_eq!(
        (c.stages[3].input_rate, c.stages[3].correction),
        (100.0, 0.5)
    );
    assert_eq!(c.stages[7].list_phase, [3.0]);
    assert_eq!(c.stages[8].coefficients, [1.0]);
    let c = compile(&r, Some(2), Some(3));
    assert_eq!(
        c.stages.iter().map(|s| s.sequence).collect::<Vec<_>>(),
        [2, 3]
    );
    let c = compile(&r, Some(12), None);
    assert!(c.stages.is_empty());
    let r = response(&format!(
        r#"<Stage number="1"><PolesZeros><PzTransferFunctionType>DIGITAL</PzTransferFunctionType>{NORM}</PolesZeros>{gain}{dec}</Stage>"#
    ));
    assert_eq!(compile(&r, None, None).stages[0].kind, codes::PZ_DIGITAL);
}

#[test]
fn compiles_units_and_sensitivity_rules() {
    let first = |units: &str, sens: &str| {
        let r = response(&format!(
            r#"{sens}<Stage number="1"><FIR>{units}<Symmetry>NONE</Symmetry></FIR></Stage>"#
        ));
        compile(&r, None, None)
    };
    let c = first("", "");
    assert!(c.sensitivity.is_nan() && c.sensitivity_frequency == 0.0);
    assert_eq!(c.stages[0].input_units, None);
    let c = first(
        "<InputUnits><Name/></InputUnits>",
        "<InstrumentSensitivity><Frequency>2</Frequency><InputUnits><Name>PA</Name></InputUnits></InstrumentSensitivity>",
    );
    assert_eq!(c.stages[0].input_units.as_deref(), Some("PA"));
    assert!(c.sensitivity.is_nan() && c.sensitivity_frequency == 2.0);
    let c = first(
        "<InputUnits><Name/></InputUnits>",
        "<InstrumentSensitivity><InputUnits><Name/></InputUnits></InstrumentSensitivity>",
    );
    assert_eq!(c.stages[0].input_units, None);
    // Not stage 1: no overall units.
    let r = response(
        r#"<InstrumentSensitivity><InputUnits><Name>PA</Name></InputUnits></InstrumentSensitivity><Stage number="2"><FIR><InputUnits><Name/></InputUnits><Symmetry>NONE</Symmetry></FIR></Stage>"#,
    );
    assert_eq!(compile(&r, None, None).stages[0].input_units, None);
}

#[test]
fn not_compilable() {
    let dec = |inner: &str| format!("<Decimation>{inner}</Decimation>");
    let gain = "<StageGain><Value>4</Value><Frequency>1</Frequency></StageGain>";
    let cases = [
        String::new(),
        r#"<Stage number="1"><Polynomial/></Stage>"#.to_owned(),
        r#"<Stage number="1"><FIR><Symmetry>BOTH</Symmetry></FIR></Stage>"#.to_owned(),
        r#"<Stage number="1"><FIR/></Stage>"#.to_owned(),
        format!(
            r#"<Stage number="1">{gain}{}</Stage>"#,
            dec("<InputSampleRate>1</InputSampleRate>")
        ),
        format!(
            r#"<Stage number="1"><PolesZeros><PzTransferFunctionType>DIGITAL</PzTransferFunctionType>{NORM}</PolesZeros>{gain}</Stage>"#
        ),
    ];
    for xml in cases {
        let r = response(&xml);
        assert!(!compilable(&r), "{xml}");
        assert!(std::panic::catch_unwind(|| compile(&r, None, None)).is_err());
    }
    // A poles-and-zeros stage with a zero gain is not filled: its partial
    // decimation is ObsPy's error.
    let r = response(&format!(
        r#"<Stage number="1"><PolesZeros><PzTransferFunctionType>LAPLACE (HZ)</PzTransferFunctionType>{NORM}</PolesZeros><StageGain><Value>0</Value><Frequency>1</Frequency></StageGain>{}</Stage>"#,
        dec("<Factor>1</Factor>")
    ));
    assert!(!compilable(&r));
    let r = response(&format!(
        r#"<Stage number="1"><PolesZeros><PzTransferFunctionType>LAPLACE (HZ)</PzTransferFunctionType>{NORM}</PolesZeros>{gain}{}</Stage>"#,
        dec("<Factor>1</Factor>")
    ));
    assert!(compilable(&r));
}

// --------------------------------------------------------------------------
// index and fragments
// --------------------------------------------------------------------------

#[test]
fn index_matches_as_obspy() {
    let ch = |code: &str, start: &str, end: &str, r: bool| {
        format!(
            r#"<Channel code="{code}" locationCode="" startDate="{start}" endDate="{end}">{COORDS}<Depth>0</Depth>{}</Channel>"#,
            if r { "<Response/>" } else { "" }
        )
    };
    let mut d = ok(&sta(&[
        ch("A", "2010-01-01", "2010-12-31T23:59:59.9999995", true),
        ch("A", "2011-01-01", "x", true),
        ch("A", "2009-01-01", "2020-01-01", false),
        ch("B.C", "2010-01-01", "2020-01-01", true),
    ]
    .concat()));
    let n = d.time_texts().len();
    d.resolve_times(
        &vec![Some(1_293_839_999_999_999_500); n][..1]
            .iter()
            .cloned()
            .chain(std::iter::repeat_n(None, n - 1))
            .collect::<Vec<_>>(),
    );
    let index = Index::new(&d);
    let ns = |s: i128| s * 1_000_000_000;
    let at = |t: i128| index.matches(&d, "N.S..A", t).collect::<Vec<_>>();
    assert_eq!(at(ns(1_262_304_000)), [0]);
    // The end rounds to the next microsecond (half to even of .9999995),
    // and so does a time just before it.
    assert_eq!(at(ns(1_293_839_999) + 999_999_400), [0]);
    assert_eq!(at(ns(1_293_839_999) + 999_999_600), [0, 1]);
    assert_eq!(at(ns(1_293_840_000)), [0, 1]);
    assert_eq!(at(ns(1_293_840_000) + 1_000), [1]);
    assert!(at(ns(1_000_000_000)).is_empty());
    assert_eq!(index.channels("N.S..A"), [0, 1, 2]);
    assert!(index.channels("N.S..B.C").is_empty());
    assert!(index.matches(&d, "X.S..A", 0).next().is_none());
}

#[test]
fn fragments_hold_one_part() {
    let xml = r#"<?xml version="1.0"?><f:FDSNStationXML xmlns:f="http://www.fdsn.org/xml/station/1" schemaVersion="1.2"><f:Source>x</f:Source><f:Network code="N"><f:Description>d</f:Description><f:Station code="S"><f:Latitude>1</f:Latitude><f:Longitude>2</f:Longitude><f:Elevation>3</f:Elevation><f:Site/><f:Channel code="C" locationCode=""><f:Latitude>1</f:Latitude><f:Longitude>2</f:Longitude><f:Elevation>3</f:Elevation><f:Depth>0</f:Depth></f:Channel><f:Channel/></f:Station></f:Network></f:FDSNStationXML>"#;
    let (text, d) = read(xml.as_bytes(), false).unwrap();
    let frag = |p| String::from_utf8(fragment(text.as_bytes(), &d, p)).unwrap();
    let root =
        r#"<f:FDSNStationXML xmlns:f="http://www.fdsn.org/xml/station/1" schemaVersion="1.2">"#;
    assert_eq!(
        frag(Part::Root),
        format!("{root}<f:Source>x</f:Source></f:FDSNStationXML>")
    );
    assert_eq!(
        frag(Part::Network(0)),
        format!(
            r#"{root}<f:Network code="N"><f:Description>d</f:Description></f:Network></f:FDSNStationXML>"#
        )
    );
    assert_eq!(
        frag(Part::Station(0)),
        format!(
            r#"{root}<f:Network code="N"><f:Station code="S"><f:Latitude>1</f:Latitude><f:Longitude>2</f:Longitude><f:Elevation>3</f:Elevation><f:Site/></f:Station></f:Network></f:FDSNStationXML>"#
        )
    );
    assert_eq!(
        frag(Part::Channel(0)),
        format!(
            r#"{root}<f:Network code="N"><f:Station code="S"><f:Channel code="C" locationCode=""><f:Latitude>1</f:Latitude><f:Longitude>2</f:Longitude><f:Elevation>3</f:Elevation><f:Depth>0</f:Depth></f:Channel></f:Station></f:Network></f:FDSNStationXML>"#
        )
    );
    assert_eq!(d.stations[0].child_channels, [Some(0), None]);
}

#[test]
fn error_display() {
    let e = read(b"x", false).unwrap_err();
    assert!(e.to_string().starts_with("malformed XML: "));
    for (k, name) in [
        (ErrorKind::NotStationXml, "not StationXML"),
        (ErrorKind::Invalid, "invalid StationXML"),
        (ErrorKind::Unsupported, "unsupported StationXML"),
    ] {
        assert!(crate::Error::new(k, 3, "m").to_string() == format!("{name}: m (at byte 3)"));
    }
}

#[test]
fn parallel_errors_are_the_first_in_order() {
    // Two stations with errors: the first one's, with any thread count.
    let bad = |c: &str| format!(r#"<Station code="{c}"><Site/></Station>"#);
    let xml = net(&(bad("A") + &bad("B")));
    let seq = read(xml.as_bytes(), false).unwrap_err();
    let par = read(xml.as_bytes(), true).unwrap_err();
    assert_eq!(seq, par);
    assert!(seq.position < xml.find("code=\"B\"").unwrap());
}

#[test]
fn writes_parts_as_the_file_has_them() {
    let text = r#"<?xml version="1.0"?>
<!-- before the root -->
<s:FDSNStationXML xmlns:s="http://www.fdsn.org/xml/station/1" xmlns:x="urn:x" schemaVersion="1.1">
  <s:Source>a &amp; b</s:Source>
  <s:Created>2020-01-01T00:00:00</s:Created>
  <s:Network code="N" x:flag="1">
    <s:Description>two   spaces</s:Description>
    <x:note>kept <x:b/></x:note>
    <s:Station code="S">
      <s:Latitude plusError="0.10">1.50</s:Latitude>
      <s:Longitude>2</s:Longitude>
      <s:Elevation>3</s:Elevation>
      <s:Site><s:Name><![CDATA[a < b]]></s:Name></s:Site>
      <!-- of the first channel -->
      <s:Channel code="HHZ" locationCode="00">
        <s:Latitude>1</s:Latitude><s:Longitude>2</s:Longitude><s:Elevation>3</s:Elevation><s:Depth>0</s:Depth>
      </s:Channel>
      <s:Channel code="HHN" locationCode="00">
        <s:Latitude>1</s:Latitude>
      </s:Channel>
      <s:Channel code="HHE" locationCode="00">
        <s:Latitude>1</s:Latitude><s:Longitude>2</s:Longitude><s:Elevation>3</s:Elevation><s:Depth>0</s:Depth>
      </s:Channel>
    </s:Station>
  </s:Network>
  <s:Network code="M"/>
</s:FDSNStationXML>
<?after the root?>
"#;
    let (_, d) = read(text.as_bytes(), false).expect("valid");
    // HHN has no complete coordinates: it is not read, nor written.
    let lines: Vec<&str> = text.lines().collect();
    // (Lines counted from 0, the last one not dropped.)
    let without = |drop: &[(usize, usize)]| {
        let mut out = String::from("<?xml version='1.0' encoding='UTF-8'?>\n");
        for (i, line) in lines.iter().enumerate().skip(1) {
            if !drop.iter().any(|&(a, b)| (a..b).contains(&i)) {
                out += line;
                out += "\n";
            }
        }
        out
    };
    assert_eq!(d.channels.len(), 2);
    assert_eq!(write(text, &d, None), without(&[(17, 20)]));
    let part = |networks: &[usize], stations: &[usize], channels: &[usize]| {
        let kept = Kept {
            networks,
            stations,
            channels,
        };
        write(text, &d, Some(kept))
    };
    assert_eq!(part(&[0], &[0], &[0]), without(&[(17, 23), (25, 26)]));
    assert_eq!(part(&[0], &[], &[0, 1]), without(&[(8, 24), (25, 26)]));
    assert_eq!(part(&[1], &[0], &[0]), without(&[(5, 25)]));
    assert_eq!(part(&[], &[], &[]), without(&[(5, 26)]));
    // Text around an element that is left out is joined.
    let text = text
        .replace("<s:Channel code=\"HHZ\"", "]]<s:Channel code=\"HHZ\"")
        .replacen("</s:Channel>", "</s:Channel>>", 1);
    let (text, d) = read(text.as_bytes(), false).expect("valid");
    let kept = Kept {
        networks: &[0],
        stations: &[0],
        channels: &[1],
    };
    let written = write(&text, &d, Some(kept));
    assert_eq!(
        read(written.as_bytes(), false)
            .expect("valid")
            .1
            .channels
            .len(),
        1
    );
}

#[test]
fn puts_elements_in_the_order_of_the_schema() {
    let text = r#"<?xml-stylesheet href="a.xsl"?>
<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.2">
 <Created>2020-01-01T00:00:00</Created>
 <!-- whose -->
 <Source>s</Source>
 <Network code="N">
  <Station code="S">
   <Longitude>2</Longitude><Latitude>1</Latitude>
   <New>of a later schema</New>
   <Elevation>3</Elevation>
   <Site><Country>c</Country><Name>n</Name></Site>
   <e xmlns="urn:x"><b/><a/></e>
   <Comment><Value>one</Value></Comment>
   <Comment><Author><Email>a@b.c</Email><Name>w</Name></Author><Value>two</Value></Comment>
  </Station>
  <Description/>
 </Network>
</FDSNStationXML>"#;
    let want = r#"<?xml version='1.0' encoding='UTF-8'?>
<?xml-stylesheet href="a.xsl"?>
<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.2">
 <!-- whose -->
 <Source>s</Source>
 <Created>2020-01-01T00:00:00</Created>
 <Network code="N">
  <Description/>
  <Station code="S">
   <Comment><Value>one</Value></Comment>
   <Comment><Value>two</Value><Author><Name>w</Name><Email>a@b.c</Email></Author></Comment>
   <e xmlns="urn:x"><b/><a/></e><Latitude>1</Latitude>
   <New>of a later schema</New>
   <Longitude>2</Longitude>
   <Elevation>3</Elevation>
   <Site><Name>n</Name><Country>c</Country></Site>
  </Station>
 </Network>
</FDSNStationXML>
"#;
    let (text, d) = read(text.as_bytes(), false).expect("valid");
    assert_eq!(write(&text, &d, None), want);
}

#[test]
fn writes_new_documents_as_obspy() {
    let channel = |code: &str, location: &str, depth, start: Option<i64>| NewChannel {
        code: code.into(),
        location: location.into(),
        position: [1.5, 2.0, 10.0, depth],
        values: [start.map(|_| 360.0), None, start.map(|_| 20.0)],
        epoch: (start, None),
    };
    let station = |code: &str, channels| NewStation {
        code: code.into(),
        site: "Here & there".into(),
        position: [-3.0, 170.123_456_789, 1e-7],
        epoch: (
            Some(1_609_462_923_000_004_567),
            Some(1_640_995_200_000_000_000),
        ),
        channels,
    };
    let networks = [
        NewNetwork {
            code: "X\"X".into(),
            stations: vec![station(
                "A",
                vec![
                    channel("HHZ", "00", 0.0, Some(0)),
                    channel("HHN", "", 5.5, None),
                ],
            )],
        },
        NewNetwork {
            code: "Y&".into(),
            stations: vec![],
        },
    ];
    let header = Header {
        source: "seis <1>",
        module: "seis 1",
        module_uri: "https://x",
        created: 1_000,
    };
    let want = r#"<?xml version='1.0' encoding='UTF-8'?>
<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.2">
  <Source>seis &lt;1&gt;</Source>
  <Module>seis 1</Module>
  <ModuleURI>https://x</ModuleURI>
  <Created>1970-01-01T00:00:00.000001Z</Created>
  <Network code="X&quot;X">
    <Station code="A" startDate="2021-01-01T01:02:03.000005Z" endDate="2022-01-01T00:00:00.000000Z">
      <Latitude unit="DEGREES">-3.0</Latitude>
      <Longitude unit="DEGREES">170.123456789</Longitude>
      <Elevation unit="METERS">1e-07</Elevation>
      <Site>
        <Name>Here &amp; there</Name>
      </Site>
      <Channel code="HHZ" startDate="1970-01-01T00:00:00.000000Z" locationCode="00">
        <Latitude unit="DEGREES">1.5</Latitude>
        <Longitude unit="DEGREES">2.0</Longitude>
        <Elevation unit="METERS">10.0</Elevation>
        <Depth unit="METERS">0.0</Depth>
        <Azimuth unit="DEGREES">360.0</Azimuth>
        <SampleRate unit="SAMPLES/S">20.0</SampleRate>
      </Channel>
      <Channel code="HHN" locationCode="">
        <Latitude unit="DEGREES">1.5</Latitude>
        <Longitude unit="DEGREES">2.0</Longitude>
        <Elevation unit="METERS">10.0</Elevation>
        <Depth unit="METERS">5.5</Depth>
      </Channel>
    </Station>
  </Network>
  <Network code="Y&amp;"/>
</FDSNStationXML>
"#;
    assert_eq!(
        write_new(&networks, header).expect("XML's characters"),
        want
    );
    let bad = [NewNetwork {
        code: "A\u{1}".into(),
        stations: vec![],
    }];
    assert_eq!(
        write_new(&bad, header)
            .expect_err("a control character")
            .to_string(),
        "code: character '\\u{1}' cannot be written in XML"
    );
    let header = Header {
        source: "\u{0}",
        ..header
    };
    assert!(
        write_new(&networks, header)
            .expect_err("NUL")
            .to_string()
            .starts_with("Source: ")
    );
}

#[test]
fn coordinates_out_of_range_are_not_written() {
    let header = Header {
        source: "s",
        module: "m",
        module_uri: "u",
        created: 0,
    };
    let message = |position| {
        let station = NewStation {
            code: "B".into(),
            position,
            ..NewStation::default()
        };
        let network = NewNetwork {
            code: "A".into(),
            stations: vec![station],
        };
        write_new(&[network], header).map_err(|e| e.to_string())
    };
    assert!(message([-90.0, 180.0, f64::MAX]).is_ok());
    for (position, want) in [
        (
            [90.5, 0.0, 0.0],
            "the latitude of A.B: must be from -90 to 90, got 90.5",
        ),
        (
            [0.0, -181.0, 0.0],
            "the longitude of A.B: must be from -180 to 180, got -181",
        ),
        (
            [0.0, 0.0, f64::INFINITY],
            "the elevation of A.B: must be finite, got inf",
        ),
        (
            [f64::NAN, 0.0, 0.0],
            "the latitude of A.B: must be finite, got NaN",
        ),
    ] {
        assert_eq!(message(position).expect_err("out of range"), want);
    }
}

#[test]
fn nesting_is_limited_as_lxml_limits_it() {
    // Elements inside each other that the writer follows to put them in
    // order: without a limit, deep ones would use up the stack.
    let doc = |n: usize| {
        let comments = "<Comment>".repeat(n) + &"</Comment>".repeat(n);
        format!(
            "<FDSNStationXML xmlns=\"http://www.fdsn.org/xml/station/1\" schemaVersion=\"1.1\">\
             <Source>s</Source><Created>2020-01-01T00:00:00</Created><Network code=\"A\">\
             <Station code=\"B\">{comments}<Latitude>1</Latitude><Longitude>2</Longitude>\
             <Elevation>3</Elevation><Site><Name>n</Name></Site></Station></Network>\
             </FDSNStationXML>\n"
        )
    };
    // (The root, network and station are the first three of 256.)
    for parallel in [false, true] {
        let text = doc(253);
        let (_, read_back) = read(text.as_bytes(), parallel).expect("not too deep");
        assert!(write(&text, &read_back, None).ends_with(&text[..]));
        for n in [254, 25_000] {
            let e = read(doc(n).as_bytes(), parallel).expect_err("too deep");
            assert_eq!(e.kind, ErrorKind::Malformed);
        }
    }
}
