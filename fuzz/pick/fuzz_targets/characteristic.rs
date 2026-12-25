//! Every characteristic function: errors or output of the data's length,
//! never a panic. The output is NaN while the averages warm up, and finite
//! after.
#![no_main]

mod common;

use common::{Bytes, bounded};
use libfuzzer_sys::fuzz_target;
use seis_pick::{Characteristic, FilterPickerParams};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let specials = b.bool();
    let x = bounded(b.trace(3000, specials));
    let rate = b.rate();
    let (sta, lta) = (b.f64(0.0, 5.0), b.f64(0.0, 20.0));
    let m = match b.u8() % 3 {
        0 => Characteristic::Classic { sta, lta },
        1 => Characteristic::Recursive { sta, lta },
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
        assert!(warm as f64 <= lta * rate + 1.0, "{m:?}");
        assert!(cf[warm..].iter().all(|v| v.is_finite()), "{m:?}");
    }
});
