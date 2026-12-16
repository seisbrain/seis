//! Onsets: trigger on/off times of a characteristic function, AIC onset
//! refinement, and the Baer-Kradolfer and AR-AIC pickers.
//!
//! * [`trigger_onset`]: ObsPy's ``trigger_onset``.
//! * [`aic`]: the AIC function of Maeda (1985), ObsPy's ``aic_simple``.
//! * [`refine`]: the onset at the minimum of [`aic`] within a window.
//! * [`baer::baer`]: Baer & Kradolfer (1987), ObsPy's ``pk_baer``.
//! * [`ar::ar_aic`]: the AR-AIC P and S picker of ObsPy's ``ar_pick``
//!   (Akazawa, 2004; Leonard & Kennett, 1999).

pub mod ar;
pub mod baer;

use std::collections::VecDeque;

use crate::error::{PickError, check_finite, finite};

/// One trigger: the first sample at or above the on threshold and the last
/// sample (inclusive) before the function falls below the off threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trigger {
    pub on: usize,
    pub off: usize,
}

/// Stand-in for ObsPy's ``1e99`` sentinels.
const BIG: i64 = i64::MAX / 4;

/// Trigger on and off samples of the characteristic function `cf`, as
/// ObsPy's ``trigger_onset``: a trigger switches on where `cf >= on` and
/// off at the last sample before `cf` drops below `off`. A trigger longer
/// than `max_len` samples is cut to `max_len` (a new one can start as soon
/// as `cf` is above `on` again), or with `delete_long` dropped. NaN values
/// are below both thresholds. `off` must not exceed `on` (ObsPy fails when
/// no value reaches `off`).
pub fn trigger_onset(
    cf: &[f64],
    on: f64,
    off: f64,
    max_len: Option<usize>,
    delete_long: bool,
) -> Result<Vec<Trigger>, PickError> {
    let on = finite("on", on)?;
    let off = finite("off", off)?;
    if off > on {
        return Err(PickError::param(
            "off",
            format!("must not exceed on ({on}), got {off}"),
        ));
    }
    let ind1: Vec<i64> = (0..cf.len())
        .filter(|&i| cf[i] >= on)
        .map(|i| i as i64)
        .collect();
    let Some(&first) = ind1.first() else {
        return Ok(Vec::new());
    };
    let ind2: Vec<i64> = (0..cf.len())
        .filter(|&i| cf[i] >= off)
        .map(|i| i as i64)
        .collect();
    let mut ons = VecDeque::from([first]);
    let mut offs = VecDeque::from([-1]);
    for (k, &v) in ind2.iter().enumerate() {
        if ind2.get(k + 1).is_none_or(|&next| next - v > 1) {
            offs.push_back(v);
        }
    }
    for w in ind1.windows(2) {
        if w[1] - w[0] > 1 {
            ons.push_back(w[1]);
        }
    }
    if delete_long {
        offs.push_back(BIG);
        ons.push_back(*ons.back().unwrap_or(&first));
    } else {
        // ind2 holds every index of ind1, so it is not empty.
        offs.push_back(*ind2.last().unwrap_or(&first));
    }
    offs.push_back(cf.len() as i64);
    let max_len = max_len.map_or(BIG * 2, |m| (m as i64).min(BIG));
    let mut out = Vec::new();
    while let (Some(&last_on), Some(&first_off)) = (ons.back(), offs.front()) {
        if last_on <= first_off {
            break;
        }
        while ons.front().is_some_and(|&o| o <= offs[0]) {
            ons.pop_front();
        }
        let Some(&o) = ons.front() else { break };
        while offs.front().is_some_and(|&f| f < o) {
            offs.pop_front();
        }
        let Some(&f) = offs.front() else { break };
        if f - o > max_len {
            if delete_long {
                ons.pop_front();
                continue;
            }
            offs.push_front(o + max_len);
        }
        let off = offs[0].min(cf.len() as i64 - 1);
        out.push(Trigger {
            on: o as usize,
            off: off as usize,
        });
    }
    Ok(out)
}

/// Welford's running mean and sum of squared deviations.
struct Running {
    mean: f64,
    varsum: f64,
    count: f64,
}

impl Running {
    fn new(first: f64) -> Self {
        Self {
            mean: first,
            varsum: 0.0,
            count: 1.0,
        }
    }

    fn update(&mut self, v: f64) {
        self.count += 1.0;
        let delta = v - self.mean;
        self.mean += delta / self.count;
        self.varsum += delta * (v - self.mean);
    }

    fn log_var(&self) -> f64 {
        (self.varsum / self.count).ln()
    }
}

/// The AIC function of Maeda (1985), as ObsPy's ``aic_simple``:
/// `out[k] = (k + 1) ln var(x[..=k]) + (n - k - 2) ln var(x[k + 1..])`
/// for `0 < k < n - 2`; `out[0]` has only the second term, `out[n - 2]`
/// only the first, `out[n - 1] = out[n - 2]`, and all are 0 for `n <= 2`.
/// A segment of zero variance gives an infinite or NaN value, as ObsPy.
pub fn aic(x: &[f64], out: &mut [f64]) -> Result<(), PickError> {
    check_finite("data", x)?;
    let n = x.len();
    if out.len() != n {
        return Err(PickError::LengthMismatch {
            name: "out",
            got: out.len(),
            expected: n,
        });
    }
    if n <= 2 {
        out.fill(0.0);
        return Ok(());
    }
    out[0] = 0.0;
    let mut m = Running::new(x[0]);
    for i in 1..n - 1 {
        m.update(x[i]);
        out[i] = m.count * m.log_var();
    }
    let mut m = Running::new(x[n - 1]);
    for i in (1..n - 1).rev() {
        m.update(x[i]);
        out[i - 1] += (m.count - 1.0) * m.log_var();
    }
    out[n - 1] = out[n - 2];
    Ok(())
}

/// The onset within `x[index - before ..= index + after]` (clipped to the
/// data) at the minimum of [`aic`]: the first sample after the split
/// with the smallest finite AIC, among splits that leave at least two
/// samples on each side. None when the window has fewer than four
/// samples, `index` is outside the data, or no AIC value is finite.
pub fn refine(
    x: &[f64],
    index: usize,
    before: usize,
    after: usize,
) -> Result<Option<usize>, PickError> {
    if index >= x.len() {
        return Ok(None);
    }
    let start = index.saturating_sub(before);
    let end = index.saturating_add(after).saturating_add(1).min(x.len());
    let seg = &x[start..end];
    check_finite("data", seg)?;
    if seg.len() < 4 {
        return Ok(None);
    }
    let mut a = vec![0.0; seg.len()];
    aic(seg, &mut a)?;
    let mut best: Option<(usize, f64)> = None;
    for (k, &v) in a.iter().enumerate().take(seg.len() - 2).skip(1) {
        if v.is_finite() && best.is_none_or(|(_, b)| v < b) {
            best = Some((k, v));
        }
    }
    Ok(best.map(|(k, _)| start + k + 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn t(on: usize, off: usize) -> Trigger {
        Trigger { on, off }
    }

    #[test]
    fn trigger_onset_matches_obspy() {
        // Values from ObsPy 1.5.2.
        let cf = [0., 5., 5., 5., 0., 0., 5., 5., 5., 5., 5., 5.];
        assert_eq!(
            trigger_onset(&cf, 4.0, 1.0, None, false).unwrap(),
            [t(1, 3), t(6, 11)]
        );
        assert_eq!(
            trigger_onset(&cf, 4.0, 1.0, Some(2), false).unwrap(),
            [t(1, 3), t(6, 8)]
        );
        assert_eq!(
            trigger_onset(&cf, 4.0, 1.0, Some(2), true).unwrap(),
            [t(1, 3)]
        );
        assert_eq!(
            trigger_onset(&cf, 4.0, 1.0, None, true).unwrap(),
            [t(1, 3), t(6, 11)]
        );
        assert_eq!(
            trigger_onset(&cf, 4.0, 1.0, Some(3), true).unwrap(),
            [t(1, 3)]
        );
        // The off threshold keeps a trigger on.
        let cf = [0., 5., 2., 2., 0.5, 5.0, 0.0];
        assert_eq!(
            trigger_onset(&cf, 4.0, 1.0, None, false).unwrap(),
            [t(1, 3), t(5, 5)]
        );
        assert!(
            trigger_onset(&cf, 9.0, 1.0, None, false)
                .unwrap()
                .is_empty()
        );
        assert!(
            trigger_onset(&[], 1.0, 1.0, None, false)
                .unwrap()
                .is_empty()
        );
        assert!(trigger_onset(&cf, 1.0, 2.0, None, false).is_err());
        assert!(trigger_onset(&cf, f64::NAN, 2.0, None, false).is_err());
        assert!(trigger_onset(&cf, 1.0, f64::INFINITY, None, false).is_err());
        let cf = [f64::NAN, 5.0, f64::NAN];
        assert_eq!(
            trigger_onset(&cf, 4.0, 1.0, None, false).unwrap(),
            [t(1, 1)]
        );
    }

    #[test]
    fn aic_matches_its_definition() {
        let x: Vec<f64> = (0..40)
            .map(|i| ((i * 29) % 13) as f64 * 0.3 - 1.0)
            .collect();
        let mut out = vec![0.0; 40];
        aic(&x, &mut out).unwrap();
        let var = |s: &[f64]| {
            let m = s.iter().sum::<f64>() / s.len() as f64;
            s.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / s.len() as f64
        };
        for k in 1..38 {
            let want =
                (k + 1) as f64 * var(&x[..=k]).ln() + (40 - k - 2) as f64 * var(&x[k + 1..]).ln();
            assert!((out[k] - want).abs() < 1e-9, "{k}");
        }
        assert!((out[0] - 38.0 * var(&x[1..]).ln()).abs() < 1e-9);
        assert_eq!(out[39], out[38]);
        let mut o = [1.0; 2];
        aic(&[1.0, 2.0], &mut o).unwrap();
        assert_eq!(o, [0.0, 0.0]);
        assert!(aic(&[1.0, 2.0], &mut [0.0; 3]).is_err());
        assert!(aic(&[1.0, f64::NAN], &mut [0.0; 2]).is_err());
    }

    #[test]
    fn refine_finds_a_variance_step() {
        let mut x: Vec<f64> = (0..300)
            .map(|i| ((i * 7919) % 101) as f64 / 101.0 - 0.5)
            .collect();
        for v in &mut x[200..] {
            *v *= 30.0;
        }
        // The first sample of the louder part, from a late trigger.
        assert_eq!(refine(&x, 230, 100, 50).unwrap(), Some(200));
        assert_eq!(refine(&x, 230, 1, 1).unwrap(), None);
        assert_eq!(refine(&x, 300, 10, 10).unwrap(), None);
        // A constant window has no finite AIC.
        assert_eq!(refine(&[1.0; 50], 25, 10, 10).unwrap(), None);
        assert!(refine(&[f64::NAN; 50], 25, 10, 10).is_err());
    }

    proptest! {
        #[test]
        fn triggers_are_ordered_and_inside(
            cf in prop::collection::vec(prop_oneof![Just(f64::NAN), -5.0f64..10.0], 0..200),
            on in 0.0f64..6.0,
            gap in 0.0f64..6.0,
            max_len in prop::option::of(0usize..30),
            delete in any::<bool>(),
        ) {
            let trig = trigger_onset(&cf, on, on - gap, max_len, delete).unwrap();
            for w in trig.windows(2) {
                prop_assert!(w[0].off < w[1].on);
            }
            for tr in &trig {
                prop_assert!(tr.on <= tr.off && tr.off < cf.len());
                prop_assert!(cf[tr.on] >= on);
                if let Some(m) = max_len {
                    prop_assert!(tr.off - tr.on <= m);
                }
            }
        }

        #[test]
        fn refine_stays_in_the_window(
            x in prop::collection::vec(-1e3f64..1e3, 0..100),
            index in 0usize..120,
            before in 0usize..60,
            after in 0usize..60,
        ) {
            if let Some(k) = refine(&x, index, before, after).unwrap() {
                prop_assert!(k + before >= index + 2 && k <= index + after);
            }
        }
    }
}
