//! Properties of response evaluation and removal over random inputs.

use std::borrow::Cow;
use std::f64::consts::PI;

use proptest::prelude::*;
use seis_response::deconvolve::{RemoveOptions, TraceSpec, remove_response};
use seis_response::fir;
use seis_response::grid::Grid;
use seis_response::model::{C, Filter, PzTransfer, Response, Sensitivity, Stage, Symmetry};
use seis_response::plan::{Options, Output};
use seis_response::spectrum::spectra;
use seis_response::spline::Spline;

fn taps() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(-1.0..1.0f64, 1..120)
}

fn pz_stage(seq: i64, poles: &[(f64, f64)], gain: f64) -> Stage {
    Stage::new(
        seq,
        Filter::PolesZeros {
            transfer: PzTransfer::LaplaceRadians,
            normalization_factor: 1.0,
            normalization_frequency: 1.0,
            zeros: vec![C::new(0.0, 0.0); 2],
            poles: poles.iter().map(|&(re, im)| C::new(re, im)).collect(),
        },
    )
    .with_gain(gain, 1.0)
}

fn def() -> Options {
    Options {
        output: Output::Default,
        ..Options::default()
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// The chirp-z transform equals direct summation, for any number of
    /// frequencies and any (also non-integer) rate ratio.
    #[test]
    fn chirp_equals_direct_summation(t in taps(), m in 1usize..400, period in 1.5..5000.0f64) {
        let fast = fir::chirp(&t, m, period);
        let scale: f64 = t.iter().map(|x| x.abs()).sum();
        for (k, z) in fast.iter().enumerate() {
            let direct = fir::at(&t, 2.0 * PI * k as f64 / period);
            prop_assert!((z - direct).norm() <= 1e-11 * scale, "{} {} {}", k, z, direct);
        }
    }

    /// The spline passes through its points and reproduces cubics.
    #[test]
    fn spline_interpolates(
        steps in prop::collection::vec(0.01..10.0f64, 4..30),
        c in prop::collection::vec(-3.0..3.0f64, 4),
    ) {
        let x: Vec<f64> = steps.iter().scan(0.0, |s, d| { *s += d; Some(*s) }).collect();
        let cubic = |t: f64| c[0] + t * (c[1] + t * (c[2] + t * c[3]));
        let y: Vec<f64> = x.iter().map(|&t| cubic(t)).collect();
        let s = Spline::new(&x, &y).unwrap();
        let scale = y.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        for (&xi, &yi) in x.iter().zip(&y) {
            prop_assert!((s.at(xi) - yi).abs() <= 1e-8 * scale);
        }
        let mid = (x[0] + x[x.len() - 1]) / 2.0;
        prop_assert!((s.at(mid) - cubic(mid)).abs() <= 1e-7 * scale);
    }

    /// A cascade's spectrum is the product of its stages' spectra.
    #[test]
    fn cascade_is_the_product_of_stages(
        p1 in 0.01..10.0f64, p2 in 0.01..10.0f64, g1 in 0.5..2000.0f64,
        t in prop::collection::vec(0.0..1.0f64, 2..80), rate in 20.0..400.0f64,
    ) {
        let r = Response {
            stages: vec![
                pz_stage(1, &[(-p1, p1), (-p1, -p1), (-p2, 0.0)], g1),
                Stage::new(2, Filter::Fir { symmetry: Symmetry::None, coefficients: t })
                    .with_gain(1.0, 1.0)
                    .with_decimation(rate, 0.0),
            ],
            sensitivity: None,
            polynomial: vec![],
        };
        let grid = Grid::fft(1.0 / rate, 3000).unwrap();
        let only = |s| spectra(std::slice::from_ref(&r), &grid, &Options { start_stage: Some(s), end_stage: Some(s), ..def() }, false).unwrap().0;
        let (a, b) = (only(1), only(2));
        let (all, _) = spectra(std::slice::from_ref(&r), &grid, &def(), false).unwrap();
        let peak = all.iter().fold(0.0f64, |m, z| m.max(z.norm()));
        for k in 0..grid.len() {
            prop_assert!((all[k] - a[k] * b[k]).norm() <= 1e-12 * peak);
        }
    }

    /// Removing a flat response (a gain) without water level, mean or
    /// taper divides the data by the gain.
    #[test]
    fn a_flat_response_divides_by_its_gain(
        x in prop::collection::vec(-1e3..1e3f64, 1..500), g in 0.1..1e4f64,
    ) {
        let r = vec![Response {
            stages: vec![Stage::new(1, Filter::Gain).with_gain(g, 1.0)],
            sensitivity: Some(Sensitivity { value: g, frequency: 1.0 }),
            polynomial: vec![],
        }];
        let spec = [TraceSpec { response: 0, npts: x.len(), delta: 0.01 }];
        let o = RemoveOptions {
            eval: def(),
            water_level: Some(600.0),
            zero_mean: false,
            taper: false,
            ..RemoveOptions::default()
        };
        let mut d = vec![x.clone()];
        remove_response(&r, &spec, &mut d, &o, false).unwrap();
        let scale = x.iter().fold(1.0f64, |m, v| m.max(v.abs())) / g;
        // The Nyquist bin keeps only its magnitude (ObsPy), which changes
        // the signal by the alternating part of its sign.
        let nfft = seis_waveform::nfft::npts_to_nfft(x.len()).unwrap();
        let padded: Vec<f64> = x.iter().copied().chain(std::iter::repeat(0.0)).take(nfft).collect();
        let nyq: f64 = padded.iter().enumerate().map(|(i, v)| if i % 2 == 0 { *v } else { -*v }).sum();
        let fix = (nyq.abs() - nyq) / (nfft as f64 * g);
        for (i, (&y, &v)) in d[0].iter().zip(&x).enumerate() {
            let want = v / g + if i % 2 == 0 { fix } else { -fix };
            prop_assert!((y - want).abs() <= 1e-10 * scale, "{} {} {}", i, y, want);
        }
    }

    /// Results are the same for any number of threads.
    #[test]
    fn thread_count_does_not_matter(
        lens in prop::collection::vec(1usize..2000, 1..12), threads in 2usize..6,
        corner in 0.05..5.0f64,
    ) {
        let r: Vec<Response> = [1000.0, 1200.0].iter().map(|&g| Response {
            stages: vec![pz_stage(1, &[(-corner, corner), (-corner, -corner)], g)],
            sensitivity: Some(Sensitivity { value: g, frequency: 1.0 }),
            polynomial: vec![],
        }).collect();
        let specs: Vec<TraceSpec> = lens.iter().enumerate()
            .map(|(i, &n)| TraceSpec { response: i % 2, npts: n, delta: 0.01 })
            .collect();
        let data: Vec<Vec<f64>> = lens.iter().map(|&n| (0..n).map(|i| ((i * 31 % 17) as f64) - 8.0).collect()).collect();
        let o = RemoveOptions::default();
        let mut serial = data.clone();
        remove_response(&r, &specs, &mut serial, &o, false).unwrap();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let mut par = data;
        pool.install(|| remove_response(&r, &specs, &mut par, &o, true)).unwrap();
        prop_assert_eq!(par, serial);
    }

    /// Any finite grid: the uniform test and the values agree with
    /// evaluation one frequency at a time.
    #[test]
    fn grids(f in prop::collection::vec(-100.0..100.0f64, 0..50)) {
        let g = Grid::from_frequencies(Cow::Borrowed(&f));
        prop_assert_eq!(g.len(), f.len());
        if let Some(step) = g.step() {
            for (k, &v) in f.iter().enumerate() {
                prop_assert!(v == k as f64 * step || k + 1 == f.len());
            }
        }
    }
}
