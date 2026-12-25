//! The catalog parser behind `seis.locate.growclust.io.read_catalog`: every
//! non-blank line gives exactly one row (or the parse fails), every column
//! has one value per row, and a line that ends before the end of its last
//! field is refused.

#![no_main]

use libfuzzer_sys::fuzz_target;
use seis_growclust::io::parse_catalog;

/// Last column of a catalog line.
const CATALOG_END: usize = 177;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    // (LF, CRLF and a lone CR end a line; blank lines do not count)
    let lines: Vec<&str> = text
        .split(['\n', '\r'])
        .filter(|l| !l.trim().is_empty())
        .collect();
    let end = |l: &str| l.trim_end().chars().count();
    if let Ok(c) = parse_catalog(&text, "fuzz") {
        let n = lines.len();
        assert_eq!(c.id.len(), n);
        for len in [
            c.time.len(),
            c.lat.len(),
            c.lon.len(),
            c.depth.len(),
            c.mag.len(),
            c.qid.len(),
            c.cluster.len(),
            c.cluster_size.len(),
            c.n_pairs.len(),
            c.n_dt_p.len(),
            c.n_dt_s.len(),
            c.rms_p.len(),
            c.rms_s.len(),
            c.mad_h.len(),
            c.mad_z.len(),
            c.mad_t.len(),
            c.lat_cat.len(),
            c.lon_cat.len(),
            c.depth_cat.len(),
        ] {
            assert_eq!(len, n);
        }
        assert!(lines.iter().all(|l| end(l) >= CATALOG_END));
    }
});
