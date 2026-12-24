//! Every characteristic function: errors or output of the data's length,
//! never a panic. The output is NaN while the averages warm up and finite
//! after, except carl's, which is in data units: it is no NaN for data of up
//! to 1e300, whose sums do not overflow.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_pick::{Characteristic, FilterPickerParams};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let specials = b.bool();
    let x = b.trace(3000, specials);
    let rate = b.rate();
    let (sta, lta) = (b.f64(0.0, 5.0), b.f64(0.0, 20.0));
    let m = match b.u8() % 6 {
        0 => Characteristic::Classic { sta, lta },
        1 => Characteristic::Recursive { sta, lta },
        2 => Characteristic::Delayed { sta, lta },
        3 => Characteristic::Carl {
            sta,
            lta,
            ratio: b.f64(-2.0, 2.0),
            quiet: b.f64(-2.0, 2.0),
        },
        4 => Characteristic::Z { sta },
        _ => Characteristic::FilterPicker(FilterPickerParams {
            filter_window: b.f64(0.0, 10.0),
            long_window: lta,
            up_window: sta,
            trigger_threshold: b.f64(0.0, 20.0),
            pick_threshold: b.f64(0.0, 20.0),
            period_ratio: b.below(70) as u32,
            legacy_filterpicker110: b.bool(),
        }),
    };
    if let Ok(cf) = m.of(&x, rate) {
        assert_eq!(cf.len(), x.len());
        let warm = cf.iter().take_while(|v| v.is_nan()).count();
        // (a method without one of the windows takes any value of it)
        let windows = sta.max(0.0) + lta.max(0.0);
        assert!(warm as f64 <= windows * rate + 52.0, "{m:?}");
        let cf = &cf[warm..];
        if matches!(m, Characteristic::Carl { .. }) {
            if x.iter().all(|v| v.abs() <= 1e300) {
                assert!(cf.iter().all(|v| !v.is_nan()), "{m:?}");
            }
        } else {
            assert!(cf.iter().all(|v| v.is_finite()), "{m:?}");
        }
    }
});
