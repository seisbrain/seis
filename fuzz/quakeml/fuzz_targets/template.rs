//! Fuzz bytes spliced into a complete QuakeML document (every class, extra
//! in other namespaces), so that most inputs reach the deep parts of the
//! reader and the writer.
#![no_main]

use libfuzzer_sys::fuzz_target;

mod common;

const TEMPLATE: &str = concat!(
    r#"<?xml version="1.0" encoding="UTF-8"?>"#,
    r#"<q:quakeml xmlns:q="http://quakeml.org/xmlns/quakeml/1.2" "#,
    r#"xmlns="http://quakeml.org/xmlns/bed/1.2" xmlns:x="urn:x">"#,
    r#"<eventParameters publicID="smi:c" x:a="1"><description>d</description>"#,
    r#"<event publicID="smi:e"><type>earthquake</type><typeCertainty>known</typeCertainty>"#,
    "<description><text>t</text><type>region name</type></description>",
    r#"<comment id="smi:k"><text>c</text><creationInfo><author>a</author></creationInfo></comment>"#,
    r#"<origin publicID="smi:o"><time><value>2020-01-01T00:00:00.5Z</value>"#,
    "<uncertainty>0.1</uncertainty><x:t>1</x:t></time><latitude><value>1</value></latitude>",
    "<longitude><value>2</value></longitude><depth><value>3000</value></depth>",
    "<depthType>from location</depthType><timeFixed>false</timeFixed>",
    "<compositeTime><year><value>2020</value></year></compositeTime>",
    "<quality><usedPhaseCount>4</usedPhaseCount></quality>",
    "<originUncertainty><horizontalUncertainty>1</horizontalUncertainty>",
    "<confidenceEllipsoid><semiMajorAxisLength>2</semiMajorAxisLength></confidenceEllipsoid>",
    "</originUncertainty>",
    r#"<arrival publicID="smi:a"><pickID>smi:p</pickID><phase>P</phase>"#,
    "<takeoffAngle><value>10</value></takeoffAngle></arrival>",
    "<x:n><x:m k=\"v\">1</x:m></x:n></origin>",
    r#"<magnitude publicID="smi:m"><mag><value>2</value></mag><type>ML</type>"#,
    "<stationMagnitudeContribution><stationMagnitudeID>smi:s</stationMagnitudeID>",
    "</stationMagnitudeContribution></magnitude>",
    r#"<stationMagnitude publicID="smi:s"><originID>smi:o</originID><mag><value>2</value>"#,
    r#"</mag><waveformID networkCode="N" stationCode="S"/></stationMagnitude>"#,
    r#"<pick publicID="smi:p"><time><value>2020-01-01T00:00:01Z</value></time>"#,
    r#"<waveformID networkCode="N" stationCode="S" channelCode="HHZ">smi:w</waveformID>"#,
    "<polarity>positive</polarity></pick>",
    r#"<amplitude publicID="smi:am"><genericAmplitude><value>1e-6</value></genericAmplitude>"#,
    "<snr>2</snr><timeWindow><begin>0</begin><end>1</end>",
    "<reference>2020-01-01T00:00:00Z</reference></timeWindow></amplitude>",
    r#"<focalMechanism publicID="smi:f"><nodalPlanes preferredPlane="1">"#,
    "<nodalPlane1><strike><value>1</value></strike><dip><value>2</value></dip>",
    "<rake><value>3</value></rake></nodalPlane1></nodalPlanes>",
    "<principalAxes><tAxis><azimuth><value>1</value></azimuth></tAxis></principalAxes>",
    r#"<momentTensor publicID="smi:mt"><derivedOriginID>smi:o</derivedOriginID>"#,
    "<tensor><Mrr><value>1</value></Mrr></tensor>",
    "<sourceTimeFunction><type>triangle</type><duration>1</duration></sourceTimeFunction>",
    "<dataUsed><waveType>P waves</waveType></dataUsed></momentTensor>",
    r#"<waveformID networkCode="N" stationCode="S"/></focalMechanism>"#,
    "</event></eventParameters></q:quakeml>",
);

fuzz_target!(|data: &[u8]| {
    // The first two bytes choose where the rest goes and how much of the
    // template it replaces.
    let [a, b, rest @ ..] = data else {
        return;
    };
    let t = TEMPLATE.as_bytes();
    let at = usize::from(u16::from_le_bytes([*a, *b])) % t.len();
    let cut = (at + rest.len().min(16)).min(t.len());
    let doc = [&t[..at], rest, &t[cut..]].concat();
    common::exercise(&doc);
});
