use approx::assert_abs_diff_eq;
use ndarray::{Array2, s};
use proptest::prelude::*;
use seis_testsupport::on_threads;

use super::*;

const PARAMS: Params = Params {
    slope_min: -3e-4,
    slope_max: 3e-4,
    channel_step: 10.0,
    sample_step: 1e-3,
    window_channels: 9,
    window_samples: 21,
};
/// The samples at each end without a slope: 12 that the farthest channel
/// moves by, and half a window.
const MARGIN: usize = 22;

/// A wavelet of 50 Hz every 60 ms, with amplitudes that vary, at time `t`
/// (s).
fn source(t: f64) -> f64 {
    (-40..60)
        .map(|k| {
            let k = f64::from(k);
            let x =
                (std::f64::consts::PI * 50.0 * (t - 0.06 * k - 0.007 * (k * 1.7).sin())).powi(2);
            (1.0 + 0.5 * (k * 2.3).cos()) * (1.0 - 2.0 * x) * (-x).exp()
        })
        .sum()
}

/// Arrivals of one slope (s/m) at `n` channels, 10 m and 1 ms apart.
fn plane(n: usize, samples: usize, slope: f64) -> Array2<f64> {
    Array2::from_shape_fn((n, samples), |(c, t)| {
        source(t as f64 * 1e-3 - slope * c as f64 * 10.0)
    })
}

fn noise(n: usize, samples: usize) -> Array2<f64> {
    let mut state = 7u64;
    Array2::from_shape_fn((n, samples), |_| {
        // (a linear congruential generator is enough here)
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    })
}

/// The scan by its definition: for each slope and sample, sums over the
/// window written out.
fn by_definition(data: &Array2<f64>, p: &Params) -> Slopes {
    let scan = Scan::new(data.dim(), p).unwrap();
    let (nc, nt) = data.dim();
    let (half, wide) = (scan.half_samples as i64, scan.half_channels as i64);
    let at = |c: i64, t: f64| -> Option<f64> {
        let row = usize::try_from(c).ok().filter(|&c| c < nc)?;
        let t = (t * 1e6).round() / 1e6;
        let (i, part) = (t.floor(), t - t.floor());
        let a = *data.get((row, i as usize)).filter(|x| x.is_finite())?;
        if part == 0.0 {
            return Some(a);
        }
        let b = *data.get((row, i as usize + 1)).filter(|x| x.is_finite())?;
        Some(a + part * (b - a))
    };
    let mut out = Slopes {
        slope: Array2::from_elem((nc, nt), f64::NAN),
        semblance: Array2::from_elem((nc, nt), f64::NAN),
    };
    let margin = scan.reach + scan.half_samples;
    for c in 0..nc as i64 {
        for t in margin as i64..(nt - margin) as i64 {
            let mut found = vec![];
            let mut enough = true;
            for slope in &scan.slopes {
                let (mut stacked, mut all, mut rows) = (0.0, 0.0, 0);
                for row in t - half..=t + half {
                    let lined: Vec<f64> = (-wide..=wide)
                        .filter_map(|k| {
                            let shift = slope * scan.scale * k as f64;
                            at(c + k, row as f64 + shift)
                        })
                        .collect();
                    if 2 * lined.len() <= p.window_channels {
                        continue;
                    }
                    stacked += lined.iter().sum::<f64>().powi(2);
                    all += lined.len() as f64 * lined.iter().map(|x| x * x).sum::<f64>();
                    rows += 1;
                }
                enough &= 2 * rows > p.window_samples;
                found.push(stacked / all);
            }
            let best = (0..found.len())
                .filter(|&i| !found[i].is_nan())
                .max_by(|&i, &j| found[i].total_cmp(&found[j]).then(j.cmp(&i)));
            let inner = |best: &usize| *best > 0 && best + 1 < found.len();
            if let Some(best) = best.filter(|best| enough && inner(best)) {
                let get = |i: usize| found.get(i).copied().unwrap_or(f64::NAN);
                let shift = summit(get(best.wrapping_sub(1)), found[best], get(best + 1));
                let place = (c as usize, t as usize);
                out.semblance[place] = found[best];
                out.slope[place] = scan.slopes[best] + shift * scan.step();
            }
        }
    }
    out
}

fn assert_same(a: &Array2<f64>, b: &Array2<f64>, tolerance: f64) {
    for (at, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x.is_nan() && y.is_nan()) || (x - y).abs() <= tolerance,
            "{at}: {x} and {y}"
        );
    }
}

#[test]
fn it_is_the_scan_of_the_definition() {
    let mut data = plane(14, 120, 1.3e-4) + noise(14, 120);
    data.slice_mut(s![5, 60..]).fill(f64::NAN);
    data[(9, 40)] = f64::INFINITY;
    let mut p = PARAMS;
    for (channels, samples, step) in [(9, 21, 10.0), (3, 1, 10.0), (5, 8 * 5 + 1, -10.0)] {
        (p.window_channels, p.window_samples, p.channel_step) = (channels, samples, step);
        let (fast, slow) = (
            local_slopes(data.view(), &p).unwrap(),
            by_definition(&data, &p),
        );
        assert_same(&fast.semblance, &slow.semblance, 1e-6);
        assert_same(&fast.slope, &slow.slope, 1e-9);
        assert!(slow.slope.iter().any(|x| x.is_finite()));
    }
}

#[test]
fn known_slopes_are_found() {
    for slope in [-2.61e-4, -0.33e-4, 0.0, 1.27e-4] {
        let data = plane(30, 400, slope);
        let out = local_slopes(data.view(), &PARAMS).unwrap();
        for c in 0..30 {
            for t in MARGIN..400 - MARGIN {
                // (a fifth of the step of the scan, 2.5e-5)
                assert_abs_diff_eq!(out.slope[(c, t)], slope, epsilon = 5e-6);
                assert!(
                    out.semblance[(c, t)] > 0.9,
                    "{c} {t} {}",
                    out.semblance[(c, t)]
                );
            }
        }
        // channels in falling order of distance
        let back = data.slice(s![..;-1, ..]);
        let p = Params {
            channel_step: -10.0,
            ..PARAMS
        };
        let turned = local_slopes(back, &p).unwrap();
        assert_same(
            &turned.slope.slice(s![..;-1, ..]).to_owned(),
            &out.slope,
            1e-12,
        );
    }
}

#[test]
fn the_ends_of_the_record_have_no_slope_and_the_outer_channels_do() {
    let out = local_slopes(plane(12, 100, 1e-4).view(), &PARAMS).unwrap();
    for ((_, t), slope) in out.slope.indexed_iter() {
        assert_eq!(slope.is_nan(), !(MARGIN..100 - MARGIN).contains(&t), "{t}");
    }
}

#[test]
fn missing_channels_are_left_out() {
    let slope = 1.27e-4;
    let mut data = plane(30, 100, slope);
    data.row_mut(12).fill(f64::NAN);
    let out = local_slopes(data.view(), &PARAMS).unwrap();
    for c in 0..30 {
        // (the outer four windows that hold it have half of their channels)
        let found = out.slope[(c, 50)];
        assert_abs_diff_eq!(found, slope, epsilon = 5e-6);
        assert!(out.semblance[(c, 50)] > 0.9);
    }
    data.slice_mut(s![13..16, ..]).fill(f64::NAN);
    let out = local_slopes(data.view(), &PARAMS).unwrap();
    // 9 channels less 4; with five missing they are not more than half
    assert!(out.slope[(13, 50)].is_finite());
    data.row_mut(16).fill(f64::NAN);
    let out = local_slopes(data.view(), &PARAMS).unwrap();
    assert!(out.slope[(14, 50)].is_nan() && out.semblance[(14, 50)].is_nan());
    assert!(out.slope[(9, 50)].is_finite());
}

#[test]
fn silence_has_no_slope_even_after_a_loud_arrival() {
    let mut data = plane(9, 300, 1e-4) * 1e9;
    data.slice_mut(s![.., 150..]).fill(0.0);
    let out = local_slopes(data.view(), &PARAMS).unwrap();
    assert!(out.slope[(4, 100)].is_finite());
    assert!(
        out.slope
            .slice(s![.., 150 + MARGIN..])
            .iter()
            .all(|x| x.is_nan())
    );
    // and a quiet arrival after a loud one is measured as if it were alone
    let quiet = plane(9, 300, 1e-4);
    let mut both = quiet.clone();
    both.slice_mut(s![.., ..100]).mapv_inplace(|x| x * 1e12);
    let after = s![.., 100 + 2 * MARGIN..300 - MARGIN];
    let (a, b) = (
        local_slopes(quiet.view(), &PARAMS).unwrap(),
        local_slopes(both.view(), &PARAMS).unwrap(),
    );
    assert_same(
        &a.slope.slice(after).to_owned(),
        &b.slope.slice(after).to_owned(),
        1e-9,
    );
}

#[test]
fn channels_that_are_the_same_agree_by_one_and_no_more() {
    let one = noise(1, 300);
    let data = Array2::from_shape_fn((9, 300), |(_, t)| one[(0, t)]);
    let out = local_slopes(data.view(), &PARAMS).unwrap();
    for (slope, semblance) in out.slope.iter().zip(&out.semblance) {
        if slope.is_finite() {
            assert_abs_diff_eq!(*semblance, 1.0, epsilon = 1e-12);
            assert!(*semblance <= 1.0);
        }
    }
}

#[test]
fn the_size_of_the_samples_does_not_matter() {
    let data = plane(9, 100, 1e-4) + noise(9, 100);
    let out = local_slopes(data.view(), &PARAMS).unwrap();
    for factor in [2f64.powi(-1000), 2f64.powi(1000)] {
        assert_same(
            &local_slopes((&data * factor).view(), &PARAMS)
                .unwrap()
                .slope,
            &out.slope,
            0.0,
        );
    }
}

#[test]
fn any_number_of_threads_gives_the_same() {
    let mut data = plane(20, 9000, 1e-4) + noise(20, 9000);
    data.slice_mut(s![3, 4000..5000]).fill(f64::NAN);
    let on = |threads| {
        let out = on_threads(threads, || local_slopes(data.view(), &PARAMS).unwrap());
        (
            out.slope.mapv(f64::to_bits),
            out.semblance.mapv(f64::to_bits),
        )
    };
    assert_eq!(on(1), on(7));
}

#[test]
fn blocks_leave_no_seam() {
    // the same samples again, at other places in their blocks
    let data = plane(5, 2 * BLOCK, 1e-4) + noise(5, 2 * BLOCK);
    let p = Params {
        window_channels: 5,
        ..PARAMS
    };
    let out = local_slopes(data.view(), &p).unwrap();
    let cut = local_slopes(data.slice(s![.., 1000..]), &p).unwrap();
    let inner = s![.., MARGIN..2 * BLOCK - 1000 - MARGIN];
    let whole = out.slope.slice(s![.., 1000..]).slice(inner).to_owned();
    assert_same(&whole, &cut.slope.slice(inner).to_owned(), 1e-9);
}

#[test]
fn a_steeper_arrival_than_the_range_has_no_slope() {
    // (its best slope is the end of the range; that of the other is the last but one)
    for (slope, there) in [(3.3e-4, false), (2.8e-4, true)] {
        for sign in [1.0, -1.0] {
            let out = local_slopes(plane(9, 200, sign * slope).view(), &PARAMS).unwrap();
            assert_eq!(out.slope[(4, 100)].is_finite(), there, "{slope}");
            assert_eq!(out.semblance[(4, 100)].is_finite(), there, "{slope}");
        }
    }
}

#[test]
fn a_narrow_range_has_a_slope_within_it() {
    // the farthest channel moves by a tenth of a sample from end to end
    let p = Params {
        slope_min: 0.99e-4,
        slope_max: 1.015e-4,
        ..PARAMS
    };
    let out = local_slopes(plane(9, 200, 1e-4).view(), &p).unwrap();
    assert_abs_diff_eq!(out.slope[(4, 100)], 1e-4, epsilon = 1e-6);
}

#[test]
fn parameters_are_checked() {
    let data = plane(9, 100, 0.0);
    let message = |p: Params| local_slopes(data.view(), &p).unwrap_err().to_string();
    let too_many = format!(
        "the number of slopes: must be at most 10000, got {}",
        usize::MAX
    );
    for (p, text) in [
        (
            Params {
                slope_min: f64::NAN,
                ..PARAMS
            },
            "slope_min: must be finite, got NaN",
        ),
        (
            Params {
                slope_max: f64::INFINITY,
                ..PARAMS
            },
            "slope_max: must be finite, got inf",
        ),
        (
            Params {
                slope_max: -3e-4,
                ..PARAMS
            },
            "slope_max: must be above slope_min, -0.0003, got -0.0003",
        ),
        (
            Params {
                sample_step: 0.0,
                ..PARAMS
            },
            "sample_step: must be finite and positive, got 0",
        ),
        (
            Params {
                channel_step: 0.0,
                ..PARAMS
            },
            "channel_step: must be finite and positive, got 0",
        ),
        (
            Params {
                window_channels: 1,
                ..PARAMS
            },
            "window_channels: must be an odd number of at least 3, got 1",
        ),
        (
            Params {
                window_channels: 11,
                ..PARAMS
            },
            "window_channels: must be at most the 9 of the record, got 11",
        ),
        (
            Params {
                window_samples: 20,
                ..PARAMS
            },
            "window_samples: must be an odd number of at least 1, got 20",
        ),
        (
            Params {
                window_samples: 81,
                ..PARAMS
            },
            "the record: must have more than 104 samples for these slopes and this window, got 100",
        ),
        (
            Params {
                slope_max: 1e300,
                ..PARAMS
            },
            &too_many,
        ),
    ] {
        assert_eq!(message(p), text);
    }
    let long = ArrayView2::from_shape((9, 1), &[0.0; 9]).unwrap();
    let long = long.broadcast((9, 1)).unwrap();
    assert!(local_slopes(long, &PARAMS).is_err());
}

#[test]
fn a_scan_that_would_not_end_is_refused() {
    // one number, claimed as 1e9 samples
    let one = ndarray::arr0(1.0);
    let huge = one.broadcast((10_000, 100_000)).unwrap();
    let wide = Params {
        window_channels: 99,
        ..PARAMS
    };
    let error = local_slopes(huge, &wide).unwrap_err();
    assert!(error.rule.starts_with("must be at most"), "{error}");
}

#[test]
fn any_order_in_memory_gives_the_same() {
    let data = plane(9, 100, 1e-4) + noise(9, 100);
    let out = local_slopes(data.view(), &PARAMS).unwrap();
    let by_sample = Array2::from_shape_fn((100, 9), |(t, c)| data[(c, t)]);
    assert_same(
        &local_slopes(by_sample.t(), &PARAMS).unwrap().slope,
        &out.slope,
        0.0,
    );
    let back = Array2::from_shape_fn((9, 100), |(c, t)| data[(c, 99 - t)]);
    let back = local_slopes(back.slice(s![.., ..;-1]), &PARAMS).unwrap();
    assert_same(&back.slope, &out.slope, 0.0);
}

#[test]
fn shifts_a_little_over_whole_samples_stay_in_the_record() {
    let ones = Array2::from_elem((7, 13), 1.0);
    for (shape, low, high, sample_step, window_channels) in [
        ((3, 3), -0.13, 1.000001, 1.0, 3),
        ((7, 13), 0.0, 0.002000000333333333, 1e-3, 7),
    ] {
        let p = Params {
            slope_min: low,
            slope_max: high,
            channel_step: 1.0,
            sample_step,
            window_channels,
            window_samples: 1,
        };
        let data = ones.slice(s![..shape.0, ..shape.1]);
        if let Ok(out) = local_slopes(data, &p) {
            assert!(
                out.slope
                    .iter()
                    .all(|x| x.is_nan() || (low..=high).contains(x))
            );
        }
    }
}

#[test]
fn a_gap_of_half_a_window_has_no_slope() {
    // (a slope of a part of a sample misses one row more than the gap has)
    let p = Params {
        slope_min: -1e-6,
        slope_max: 1e-6,
        ..PARAMS
    };
    let one = noise(1, 80);
    for (gap, there) in [(8, true), (12, false)] {
        let mut data = Array2::from_shape_fn((9, 80), |(_, t)| one[(0, t)]);
        let first = 40 - gap / 2;
        data.slice_mut(s![.., first..first + gap]).fill(f64::NAN);
        let out = local_slopes(data.view(), &p).unwrap();
        assert_eq!(out.semblance[(4, 40)].is_finite(), there, "{gap}");
        assert!(out.semblance[(4, 20)].is_finite());
    }
}

#[test]
fn one_channel_alone_does_not_agree_with_itself() {
    // an arrival of slope 1; the channels beside it lack a sample at its middle
    let mut data = Array2::zeros((3, 9));
    for (at, value) in [
        ((0, 3), 1.0),
        ((1, 4), 1.0),
        ((2, 5), 1.0),
        ((0, 4), f64::NAN),
        ((2, 4), f64::NAN),
    ] {
        data[at] = value;
    }
    let p = Params {
        slope_min: -2.0,
        slope_max: 2.0,
        channel_step: 1.0,
        sample_step: 1.0,
        window_channels: 3,
        window_samples: 3,
    };
    // (along the slope of 0, tried before, its row has no other)
    let out = local_slopes(data.view(), &p).unwrap();
    assert_abs_diff_eq!(out.slope[(1, 4)], 1.0, epsilon = 1e-12);
}

proptest! {
    #[test]
    fn any_input_gives_an_error_or_slopes_in_range(
        shape in (1usize..12, 1usize..60),
        low in -5f64..5.0,
        wide in 0f64..5.0,
        channel_step in -3f64..3.0,
        window in (0usize..8, 0usize..20),
        turned in 0..3,
        near in proptest::option::of((-3i32..4, -3i32..4)),
        seed in proptest::collection::vec(prop_oneof![
            8 => -1f64..1.0, 1 => Just(0.0), 1 => Just(f64::NAN), 1 => Just(1e300)
        ], 1..50),
    ) {
        let data = Array2::from_shape_fn(shape, |(c, t)| seed[(c * shape.1 + t) % seed.len()]);
        // (rows from the last sample on, and a sample after the other)
        let data = match turned {
            0 => data,
            1 => data.slice_move(s![.., ..;-1]),
            _ => Array2::from_shape_fn((shape.1, shape.0), |(t, c)| data[(c, t)]).reversed_axes(),
        };
        // (a whole number of samples per channel, but for a little)
        let (low, wide) = match near {
            Some((whole, little)) => (low, f64::from(whole) + 0.4e-6 * f64::from(little) - low),
            None => (low, wide),
        };
        let channel_step = if near.is_some() { 1.0 } else { channel_step };
        let p = Params {
            slope_min: low, slope_max: low + wide, channel_step, sample_step: 1.0,
            window_channels: window.0, window_samples: window.1,
        };
        if let Ok(out) = local_slopes(data.view(), &p) {
            for (slope, semblance) in out.slope.iter().zip(&out.semblance) {
                prop_assert_eq!(slope.is_nan(), semblance.is_nan());
                prop_assert!(!(*slope < low || *slope > low + wide));
                prop_assert!(!(*semblance < 0.0 || *semblance > 1.0));
            }
        }
    }
}
