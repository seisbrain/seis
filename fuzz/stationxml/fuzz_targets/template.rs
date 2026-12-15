//! Fuzz bytes spliced into a complete StationXML document (every stage
//! type), so that most inputs reach the deep parts of the reader.
#![no_main]

use libfuzzer_sys::fuzz_target;

mod common;

const TEMPLATE: &str = concat!(
    r#"<?xml version="1.0" encoding="UTF-8"?>"#,
    r#"<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.2">"#,
    "<Source>s</Source><Created>2020-01-01T00:00:00</Created>",
    r#"<Network code="XX" startDate="2000-01-01T00:00:00"><Description>d</Description>"#,
    r#"<Station code="S" startDate="2000-01-01"><Latitude>1</Latitude>"#,
    "<Longitude>2</Longitude><Elevation>3</Elevation><Site><Name>n</Name></Site>",
    r#"<Channel code="HHZ" locationCode="00" startDate="2010-01-01T00:00:00.5Z">"#,
    "<Latitude>1</Latitude><Longitude>2</Longitude><Elevation>3</Elevation>",
    "<Depth>0</Depth><Azimuth>0</Azimuth><Dip>-90</Dip><SampleRate>100</SampleRate>",
    "<Response><InstrumentSensitivity><Value>1e4</Value><Frequency>1</Frequency>",
    "<InputUnits><Name>M/S</Name></InputUnits><OutputUnits><Name>COUNTS</Name>",
    "</OutputUnits></InstrumentSensitivity>",
    r#"<Stage number="1"><PolesZeros><InputUnits><Name>M/S</Name></InputUnits>"#,
    "<OutputUnits><Name>V</Name></OutputUnits>",
    "<PzTransferFunctionType>LAPLACE (RADIANS/SECOND)</PzTransferFunctionType>",
    "<NormalizationFactor>1</NormalizationFactor>",
    "<NormalizationFrequency>1</NormalizationFrequency>",
    "<Zero><Real>0</Real><Imaginary>0</Imaginary></Zero>",
    "<Pole><Real>-1</Real><Imaginary>1</Imaginary></Pole></PolesZeros>",
    "<StageGain><Value>1000</Value><Frequency>1</Frequency></StageGain></Stage>",
    r#"<Stage number="2"><Coefficients><InputUnits><Name>V</Name></InputUnits>"#,
    "<OutputUnits><Name>C</Name></OutputUnits>",
    "<CfTransferFunctionType>DIGITAL</CfTransferFunctionType>",
    "<Numerator>1</Numerator><Denominator>1</Denominator></Coefficients>",
    "<Decimation><InputSampleRate>100</InputSampleRate><Factor>1</Factor>",
    "<Offset>0</Offset><Delay>0</Delay><Correction>0</Correction></Decimation>",
    "<StageGain><Value>10</Value><Frequency>1</Frequency></StageGain></Stage>",
    r#"<Stage number="3"><FIR><InputUnits><Name>C</Name></InputUnits>"#,
    "<OutputUnits><Name>C</Name></OutputUnits><Symmetry>EVEN</Symmetry>",
    "<NumeratorCoefficient>0.5</NumeratorCoefficient></FIR>",
    "<StageGain><Value>1</Value><Frequency>1</Frequency></StageGain></Stage>",
    r#"<Stage number="4"><ResponseList><InputUnits><Name>C</Name></InputUnits>"#,
    "<OutputUnits><Name>C</Name></OutputUnits><ResponseListElement>",
    "<Frequency>1</Frequency><Amplitude>1</Amplitude><Phase>0</Phase>",
    "</ResponseListElement></ResponseList></Stage>",
    r#"<Stage number="5"><Polynomial><InputUnits><Name>C</Name></InputUnits>"#,
    "<OutputUnits><Name>C</Name></OutputUnits>",
    "<ApproximationType>MACLAURIN</ApproximationType>",
    "<FrequencyLowerBound>0</FrequencyLowerBound>",
    "<FrequencyUpperBound>1</FrequencyUpperBound>",
    "<ApproximationLowerBound>0</ApproximationLowerBound>",
    "<ApproximationUpperBound>1</ApproximationUpperBound>",
    "<MaximumError>0</MaximumError>",
    r#"<Coefficient number="0">1</Coefficient></Polynomial></Stage>"#,
    "</Response></Channel></Station></Network></FDSNStationXML>",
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
