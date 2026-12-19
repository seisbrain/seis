//! The catalog and cluster file parsers behind `seis.locate.growclust.io`'s
//! `read_catalog` and `read_clusters`: every non-blank line gives exactly
//! one row (or the parse fails), every column has one value per row, a
//! line that ends before the end of its last field is refused, and each
//! cluster header is followed by as many event lines of its cluster as
//! its size.

#![no_main]

use seis_growclust::io::{parse_catalog, parse_clusters};
use libfuzzer_sys::fuzz_target;

/// Last column of a catalog line, of a cluster header and of a cluster
/// event line.
const CATALOG_END: usize = 177;
const HEADER_END: usize = 53;
const EVENT_END: usize = 171;

fuzz_target!(|data: &[u8]| {
    let Some((&kind, rest)) = data.split_first() else {
        return;
    };
    let text = String::from_utf8_lossy(rest);
    // (LF, CRLF and a lone CR end a line; blank lines do not count)
    let lines: Vec<&str> = text
        .split(['\n', '\r'])
        .filter(|l| !l.trim().is_empty())
        .collect();
    let end = |l: &str| l.trim_end().chars().count();
    if kind % 2 == 0 {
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
    } else if let Ok(c) = parse_clusters(&text, "fuzz") {
        assert_eq!(c.clusters.len() + c.members.len(), lines.len());
        for l in &lines {
            let len = end(l);
            assert!(len == HEADER_END || len >= EVENT_END);
        }
        let mut members = c.members.iter();
        for h in &c.clusters {
            for _ in 0..h.size {
                assert_eq!(members.next().map(|m| m.cluster), Some(h.cluster));
            }
        }
        assert!(members.next().is_none());
    }
});
