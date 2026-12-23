//! First-motion polarity: never panics; probabilities in [0, 1] adding up
//! to 1 for measured picks; nothing for picks not measured; flipping the
//! trace swaps up and down.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_pick::polarity::{Method, Status};
use seis_pick::{PolarityParams, polarities};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let specials = b.bool();
    let traces: Vec<Vec<f64>> = (0..1 + b.below(3))
        .map(|_| b.trace(3000, specials))
        .collect();
    let rates: Vec<f64> = traces.iter().map(|_| b.rate()).collect();
    let n = b.below(8);
    let trace: Vec<i64> = (0..n)
        .map(|_| b.below(traces.len() + 1) as i64 - 1)
        .collect();
    let index: Vec<f64> = (0..n)
        .map(|_| match b.u8() % 6 {
            0 => f64::NAN,
            1 => b.f64(-1e20, 1e20),
            _ => b.f64(-5.0, 3005.0),
        })
        .collect();
    let uncertainty: Vec<f64> = (0..n)
        .map(|_| match b.u8() % 6 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => -b.f64(0.0, 1.0),
            _ => b.f64(0.0, 0.5),
        })
        .collect();
    let p = PolarityParams {
        method: if b.bool() { Method::Pugh } else { Method::Sign },
        min_probability: b.f64(0.4, 1.1),
        pick_uncertainty: b.f64(-0.1, 0.2),
        pick_offset: b.f64(-3.0, 3.0),
        noise_window: b.f64(-0.5, 5.0),
        window: b.f64(-0.1, 1.0),
    };
    let unc = b.bool().then_some(&uncertainty[..]);
    let Ok(out) = polarities(&traces, &rates, &trace, &index, unc, &p) else {
        return;
    };
    let flipped: Vec<Vec<f64>> = traces
        .iter()
        .map(|x| x.iter().map(|v| -v).collect())
        .collect();
    let back = polarities(&flipped, &rates, &trace, &index, unc, &p).unwrap();
    for (r, f) in out.iter().zip(&back) {
        assert_eq!(r.status, f.status);
        assert_eq!(r.polarity, -f.polarity);
        assert_eq!(r.p_up.to_bits(), f.p_down.to_bits());
        if r.status == Status::Late {
            assert!((r.polarity, r.p_up, r.p_down) == (0, 0.5, 0.5), "{r:?}");
        } else if r.status != Status::Measured {
            assert!(r.polarity == 0 && r.p_up.is_nan());
        } else if p.method == Method::Pugh {
            assert!((0.0..=1.0).contains(&r.p_up), "{r:?}");
            assert!((r.p_up + r.p_down - 1.0).abs() < 1e-9, "{r:?}");
        }
    }
});
