//! Properties of the waveform kernels over random inputs.

use aseis_waveform::calculus::{differentiate, integrate};
use aseis_waveform::detrend::{Detrend, detrend};
use aseis_waveform::filter::{Band, Butterworth, filter};
use aseis_waveform::merge::{Fill, MergeSpec, MergeTrace, merge};
use aseis_waveform::normalize::{normalize, trace_max};
use aseis_waveform::taper::{Side, Taper, taper};
use aseis_waveform::trim::{Bound, Segment, TrimSpec, trim_plan};
use aseis_waveform::window::Window;
use proptest::prelude::*;

const S: i64 = 1_000_000_000;

fn signal() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(-1e3..1e3f64, 2..300)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// Linear detrending leaves residuals with no mean and no slope.
    #[test]
    fn linear_detrend_is_orthogonal_to_lines(mut y in signal()) {
        let scale = y.iter().fold(1.0f64, |m, v| m.max(v.abs())) * y.len() as f64;
        detrend(&mut y, &Detrend::Linear { breakpoints: vec![] }, false).unwrap();
        let n = y.len() as f64;
        let sum: f64 = y.iter().sum();
        let tm = (n - 1.0) / 2.0;
        let slope: f64 = y.iter().enumerate().map(|(i, v)| (i as f64 - tm) * v).sum();
        prop_assert!(sum.abs() <= 1e-9 * scale);
        prop_assert!(slope.abs() <= 1e-9 * scale * n);
    }

    /// Detrending a polynomial of the same order leaves (almost) nothing.
    #[test]
    fn polynomial_detrend_removes_polynomials(
        c in prop::collection::vec(-5.0..5.0f64, 1..4), n in 5usize..200
    ) {
        let order = c.len() - 1;
        let mut y: Vec<f64> = (0..n)
            .map(|i| {
                let x = i as f64 / n as f64;
                c.iter().rev().fold(0.0, |acc, k| acc * x + k)
            })
            .collect();
        detrend(&mut y, &Detrend::Polynomial { order: order as i64 }, false).unwrap();
        prop_assert!(y.iter().all(|v| v.abs() < 1e-9));
    }

    /// A taper scales samples by factors in [0, 1] and leaves the middle.
    #[test]
    fn taper_scales_by_at_most_one(y in signal(), pct in 0.0..0.5f64) {
        let mut t = y.clone();
        let spec = Taper {
            max_percentage: Some(pct),
            max_length: None,
            window: Window::Hann,
            sym: true,
            side: Side::Both,
        };
        taper(&mut t, None, 100.0, &spec).unwrap();
        for (a, b) in t.iter().zip(&y) {
            prop_assert!(a.abs() <= b.abs() * (1.0 + 1e-12));
        }
        let mid = y.len() / 2;
        if pct < 0.4 && y.len() > 10 {
            prop_assert_eq!(t[mid], y[mid]);
        }
    }

    /// A zero-phase low-pass passes a constant unchanged (unit DC gain)
    /// once the transients have died out.
    #[test]
    fn lowpass_keeps_constants(c in -100.0..100.0f64, corners in 1usize..6) {
        let mut y = vec![c; 4000];
        let spec = Butterworth { band: Band::Lowpass(10.0), corners, zerophase: false };
        filter(&mut y, 100.0, &spec).unwrap();
        prop_assert!((y[3999] - c).abs() <= 1e-9 * c.abs().max(1.0));
    }

    /// Differentiating a cumulative integral of a smooth signal returns it
    /// (to the trapezoid rule's accuracy) and integrals start at zero.
    #[test]
    fn integrate_then_differentiate(a in -10.0..10.0f64, b in -10.0..10.0f64) {
        let dx = 0.01;
        let f: Vec<f64> = (0..500).map(|i| a + b * (i as f64 * dx)).collect();
        let mut g = f.clone();
        integrate(&mut g, dx);
        prop_assert_eq!(g[0], 0.0);
        differentiate(&mut g, dx).unwrap();
        for (x, y) in g[1..499].iter().zip(&f[1..499]) {
            prop_assert!((x - y).abs() <= 1e-9 * (1.0 + y.abs()));
        }
    }

    /// Normalizing by the largest absolute sample bounds the data by one.
    #[test]
    fn normalize_bounds_by_one(mut y in signal()) {
        let (m, _) = trace_max(&y, None).unwrap();
        prop_assume!(m != 0.0);
        normalize(&mut y, None, m);
        prop_assert!(y.iter().all(|v| v.abs() <= 1.0));
        prop_assert!(y.iter().any(|v| v.abs() == 1.0));
    }

    /// Trimming with padding to whole seconds gives the samples in range.
    #[test]
    fn padded_trim_length(n in 1usize..100, a in -50i64..150, len in 0i64..100) {
        let seg = Segment { start: 0, npts: n, sampling_rate: 1.0 };
        let spec = TrimSpec {
            start: Some(Bound::At(a * S)),
            end: Some(Bound::At((a + len) * S)),
            pad: true,
            nearest_sample: true,
        };
        let plan = trim_plan(&seg, false, &spec).unwrap();
        prop_assert_eq!(plan.start, a * S);
        prop_assert_eq!(plan.len() as i64, len + 1);
    }

    /// Cutting a series into overlapping pieces (equal data where they
    /// overlap) in any order and merging gives the series back.
    #[test]
    fn merge_reassembles_pieces(
        cuts in prop::collection::vec((0usize..200, 1usize..60), 1..8),
        method in 0i64..2,
    ) {
        let x: Vec<f64> = (0..260).map(|i| (i as f64 * 0.37).sin()).collect();
        // Cover [0, 260) and add the random pieces.
        let mut pieces: Vec<(usize, usize)> = vec![(0, 130), (120, 260)];
        pieces.extend(cuts.iter().map(|&(a, l)| (a, (a + l).min(260))));
        let traces: Vec<MergeTrace<'_, f64>> = pieces
            .iter()
            .map(|&(a, b)| MergeTrace {
                data: &x[a..b],
                mask: None,
                masked_container: false,
                start: a as i64 * S,
                sampling_rate: 1.0,
                group: 0,
            })
            .collect();
        let spec = MergeSpec {
            method,
            fill: Fill::Masked,
            interpolation_samples: 0,
            misalignment_threshold: 0.01,
        };
        let m = merge(&traces, &spec).unwrap();
        prop_assert_eq!(m.len(), 1);
        prop_assert_eq!(m[0].start, 0);
        prop_assert_eq!(&m[0].data, &x);
        prop_assert!(m[0].mask.as_ref().is_none_or(|k| k.iter().all(|&v| !v)));
    }
}
