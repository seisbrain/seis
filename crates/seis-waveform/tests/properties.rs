//! Properties of the waveform kernels over random inputs.

use proptest::prelude::*;
use seis_waveform::filter::{Band, Butterworth, filter};
use seis_waveform::merge::{Fill, MergeSpec, MergeTrace, merge};

const S: i64 = 1_000_000_000;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// A zero-phase low-pass passes a constant unchanged (unit DC gain)
    /// once the transients have died out.
    #[test]
    fn lowpass_keeps_constants(c in -100.0..100.0f64, corners in 1usize..6) {
        let mut y = vec![c; 4000];
        let spec = Butterworth { band: Band::Lowpass(10.0), corners, zerophase: false };
        filter(&mut y, 100.0, &spec).unwrap();
        prop_assert!((y[3999] - c).abs() <= 1e-9 * c.abs().max(1.0));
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
