#![no_main]
//! NLLOC_OBS text with arbitrary quality-to-error tables, read and, when
//! it parses, written back and read again (`format_nlloc_obs`).

use aseis_nonlinloc::obs::format_nlloc_obs;
use aseis_nonlinloc::{ObsOptions, parse_nlloc_obs};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let (head, rest) = data.split_at(data.len().min(2));
    let Ok(text) = std::str::from_utf8(rest) else {
        return;
    };
    let mut opts = ObsOptions::default();
    match head.first().copied().unwrap_or(0) % 4 {
        0 => opts.qual2err.clear(),
        1 => opts.qual2err = vec![f64::NAN, -1.0],
        _ => {}
    }
    if let Ok(obs) = parse_nlloc_obs(text, &opts) {
        let n = obs.arrivals.len();
        assert_eq!(*obs.event_offsets.last().unwrap(), n);
        assert!(obs.event_offsets.windows(2).all(|w| w[0] <= w[1]));
        let cols = obs.picks();
        assert_eq!(cols.station.len(), n);
        let _ = obs.num_events();
        // the writer refuses what the format cannot hold (e.g. NaN errors
        // from the tables above); what it writes reads back
        if let Ok(written) = format_nlloc_obs(&obs) {
            let back = parse_nlloc_obs(&written, &ObsOptions::default()).unwrap();
            assert_eq!(back.event_offsets, obs.event_offsets);
            assert_eq!(back.public_ids, obs.public_ids);
            assert_eq!(format_nlloc_obs(&back).unwrap(), written);
        }
    }
});
