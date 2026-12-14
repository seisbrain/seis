//! Output file parsers: catalog, cluster, bootstrap, travel-time table and
//! interpolated model files. Parsed tables and models are formatted and
//! parsed again.

#![no_main]

use aseis_growclust::io::{
    format_fine_model, format_table, parse_bootstrap, parse_catalog, parse_clusters,
    parse_fine_model, parse_table,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&kind, rest)) = data.split_first() else {
        return;
    };
    let text = String::from_utf8_lossy(rest);
    match kind % 5 {
        0 => {
            let _ = parse_catalog(&text, "fuzz");
        }
        1 => {
            let _ = parse_clusters(&text, "fuzz");
        }
        2 => {
            let _ = parse_bootstrap(&text, "fuzz");
        }
        3 => {
            if let Ok(t) = parse_table(&text, "fuzz") {
                for k in 0..8 {
                    let _ = t.travel_time(k as f64 * 7.3 - 2.0, k as f64 * 3.1 - 1.0);
                }
                let out = format_table(&t, "fuzz");
                let again = parse_table(&out, "fuzz").expect("reparse table");
                assert_eq!(format_table(&again, "fuzz"), out);
            }
        }
        _ => {
            if let Ok(m) = parse_fine_model(&text, "fuzz") {
                let out = format_fine_model(&m);
                let again = parse_fine_model(&out, "fuzz").expect("reparse fine model");
                assert_eq!(format_fine_model(&again), out);
            }
        }
    }
});
