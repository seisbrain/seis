//! `parse_nll_header` on arbitrary text (and on well-formed Lambert and
//! UTM-style headers with random edits): never panics.

#![no_main]

use aseis_growclust::parse_nll_header;
use libfuzzer_sys::fuzz_target;

const LAMBERT: &str = "49 49 41  -6.0 -6.0 0.0  0.25 0.25 0.5 TIME FLOAT\n\
S00 1.0 2.0 0.0\n\
TRANSFORM  LAMBERT RefEllipsoid WGS-84  LatOrig 36.0  LongOrig -117.0  \
FirstStdParal 35 SecondStdParal 37 RotCW 20.0\n";
const UTM: &str = "49 49 41  -6.0 -6.0 0.0  0.25 0.25 0.5 TIME FLOAT\n\
S00 1.0 2.0 0.0\n\
TRANSFORM  TRANS_MERC RefEllipsoid WGS-84  LatOrig 0.0  LongOrig -117.0  \
RotCW 0.0  UseFalseEasting 1  FalseEasting 500000  ScaleFactor 0.9996\n";

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let _ = parse_nll_header(&text, "fuzz.hdr");
    // Splice the input into a valid header at a position it chooses.
    if let Some((&k, rest)) = data.split_first() {
        let good = if k % 2 == 0 { LAMBERT } else { UTM };
        let at = (k as usize * good.len() / 256).min(good.len());
        let at = (0..=at)
            .rev()
            .find(|&i| good.is_char_boundary(i))
            .unwrap_or(0);
        let edited = format!(
            "{}{}{}",
            &good[..at],
            String::from_utf8_lossy(rest),
            &good[at..]
        );
        let _ = parse_nll_header(&edited, "fuzz.hdr");
    }
    assert!(parse_nll_header(LAMBERT, "good.hdr").is_ok());
    assert!(parse_nll_header(UTM, "good.hdr").is_ok());
});
