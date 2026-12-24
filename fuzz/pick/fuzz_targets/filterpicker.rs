//! FilterPicker: picks ordered, within the data, with positive uncertainty.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_pick::{FilterPickerParams, filterpicker};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let specials = b.bool();
    let x = b.trace(4000, specials);
    let delta = 1.0 / b.rate();
    let p = FilterPickerParams {
        filter_window: b.f64(0.0, 3.0),
        long_window: b.f64(0.0, 5.0),
        up_window: b.f64(0.0, 0.5),
        trigger_threshold: b.f64(0.0, 20.0),
        pick_threshold: b.f64(0.0, 20.0),
        period_ratio: 2 + b.below(6) as u32,
        legacy_filterpicker110: b.bool(),
    };
    let mut cf = vec![0.0; x.len()];
    if let Ok(picks) = filterpicker(&x, delta, &p, Some(&mut cf)) {
        // NaN while the averages warm up, but for 1.1.0's.
        let warm = cf.iter().take_while(|v| v.is_nan()).count();
        assert!(warm == 0 || !p.legacy_filterpicker110);
        assert!(cf[warm..].iter().all(|v| v.is_finite() && *v >= 0.0));
        for (k, pk) in picks.iter().enumerate() {
            assert!(pk.index <= pk.trigger && pk.trigger < x.len());
            assert!(pk.uncertainty > 0.0 && pk.period > 0.0);
            if k > 0 {
                assert!(picks[k - 1].trigger < pk.trigger);
            }
        }
    }
});
