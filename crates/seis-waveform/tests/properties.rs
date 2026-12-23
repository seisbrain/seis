//! Properties of the waveform kernels over random inputs.

use proptest::prelude::*;
use seis_waveform::butterworth::Filter;
use seis_waveform::trim::{Segment, slice_range};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// A low-pass passes a constant unchanged (unit DC gain)
    /// once the transients have died out.
    #[test]
    fn lowpass_keeps_constants(c in -100.0..100.0f64, corners in 1usize..6) {
        let mut y = vec![c; 4000];
        Filter::new((0.0, 10.0), corners, false, 100.0).unwrap().run(&mut y);
        prop_assert!((y[3999] - c).abs() <= 1e-9 * c.abs().max(1.0));
    }

    /// What a slice keeps is in the data, also at rates above the microsecond
    /// in which times compare.
    #[test]
    fn a_slice_keeps_samples_there_are(
        (npts, start, rate) in (0usize..6, 0i64..3000, 1e5..1e8f64),
        (a, length) in (-3000i64..12_000, 0i64..3000),
    ) {
        let seg = Segment { start, npts, sampling_rate: rate };
        if let Ok((_, kept)) = slice_range(&seg, a, a + length) {
            prop_assert!(kept.start <= kept.end && kept.end <= npts, "{kept:?}");
        }
    }
}
