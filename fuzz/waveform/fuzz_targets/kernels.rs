//! The element-wise kernels (detrend, taper, calculus, normalize) over
//! random data and options, several traces at once in parallel.

#![no_main]

mod common;

use aseis_waveform::calculus::{differentiate, integrate};
use aseis_waveform::detrend::{Detrend, detrend};
use aseis_waveform::for_each;
use aseis_waveform::normalize::{normalize, normalize_into, peak, trace_max};
use aseis_waveform::taper::{Side, Taper, taper, taper_into};
use aseis_waveform::window::{Window, WindowParams};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

const WINDOWS: [&str; 16] = [
    "barthann", "bartlett", "blackman", "blackmanharris", "bohman", "boxcar", "cosine",
    "flattop", "gaussian", "general_gaussian", "hamming", "hann", "kaiser", "nuttall",
    "parzen", "triang",
];

/// Equal bit for bit, NaN payloads aside (a product of two NaNs keeps
/// either payload, depending on the operand order the compiler picks).
fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let mut traces: Vec<Vec<f64>> = (0..b.below(4))
        .map(|_| {
            let n = b.below(100);
            b.floats(n, -1e6, 1e6)
        })
        .collect();
    let mask_seed = b.u8();
    let parallel = b.bool();
    match b.below(5) {
        0 => {
            let method = match b.below(4) {
                0 => Detrend::Simple,
                1 => Detrend::Constant,
                2 => Detrend::Linear {
                    breakpoints: (0..b.below(4)).map(|_| b.below(120) as i64 - 10).collect(),
                },
                _ => Detrend::Polynomial { order: b.below(60) as i64 - 2 },
            };
            let legacy = b.bool();
            let _ = for_each(&mut traces, parallel, |_, t| detrend(t, &method, legacy));
        }
        1 => {
            let params = WindowParams {
                std: Some(b.f64(-5.0, 50.0)),
                p: Some(b.f64(-5.0, 5.0)),
                sig: Some(b.f64(-5.0, 50.0)),
                beta: Some(b.f64(-5.0, 20.0)),
                halfcosine: b.bool(),
                sactaper: b.bool(),
            };
            let Ok(window) = Window::from_name(WINDOWS[b.below(16)], &params) else {
                return;
            };
            let spec = Taper {
                max_percentage: b.bool().then(|| b.f64(-1.0, 1.0)),
                max_length: b.bool().then(|| b.f64(-1.0, 100.0)),
                window,
                sym: b.bool(),
                side: [Side::Both, Side::Left, Side::Right][b.below(3)],
            };
            let rate = b.f64(0.0, 200.0);
            let _ = for_each(&mut traces, parallel, |_, t| {
                // The one-pass copy agrees with tapering a copy in place.
                let mut copy = t.clone();
                let mut out = Vec::new();
                let a = taper(&mut copy, None, rate, &spec);
                let b = taper_into(t, rate, &spec, &mut out);
                assert_eq!(a.is_ok(), b.is_ok());
                if a.is_ok() {
                    assert_eq!(a, b);
                    assert!(same(&copy, &out));
                }
                let mask: Vec<bool> = (0..t.len()).map(|i| (i as u8 ^ mask_seed) & 3 == 0).collect();
                taper(t, Some(&mask), rate, &spec)
            });
        }
        2 => {
            let dx = b.f64(-1.0, 1.0);
            let _ = for_each(&mut traces, parallel, |_, t| differentiate(t, dx));
        }
        3 => {
            let dx = b.f64(-1.0, 1.0);
            let _ = for_each(&mut traces, parallel, |_, t| {
                integrate(t, dx);
                Ok(())
            });
        }
        _ => {
            let fixed = b.bool().then(|| b.f64(-10.0, 10.0));
            let _ = for_each(&mut traces, parallel, |_, t| {
                // The lane scan agrees with the sequential one (nothing masked).
                let none = vec![false; t.len()];
                let max = trace_max(t, None);
                let seq = trace_max(t, Some(&none));
                assert_eq!(max.map(|(v, i)| (v.to_bits(), i)), seq.map(|(v, i)| (v.to_bits(), i)));
                assert_eq!(peak(t).map(|v| v.abs().to_bits()), max.map(|(v, _)| v.abs().to_bits()));
                if let Some(norm) = fixed {
                    let mut copy = t.clone();
                    normalize(&mut copy, None, norm);
                    let mut out = Vec::new();
                    normalize_into(t, norm, &mut out);
                    assert!(same(&copy, &out));
                }
                let mask: Vec<bool> = (0..t.len()).map(|i| (i as u8 ^ mask_seed) & 1 == 0).collect();
                if let Some(norm) = fixed.or_else(|| trace_max(t, Some(&mask)).map(|m| m.0)) {
                    normalize(t, Some(&mask), norm);
                }
                Ok(())
            });
        }
    }
});
