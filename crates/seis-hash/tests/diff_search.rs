//! Single-trial (deterministic) comparison with the original HASH: the set
//! of acceptable grid mechanisms (FOCALMC, FOCALAMP_MC), the preferred
//! mechanism and its uncertainty (MECH_PROB), the misfit and station
//! distribution ratio (GET_MISF, GET_MISF_AMP), the gaps (GET_GAP), the
//! failure codes and the quality grades.
//!
//! With one trial nothing is random as long as fewer than 500 mechanisms
//! are acceptable (otherwise HASH draws a random subset), so the programs
//! differ only by single versus double precision and the deliberate
//! deviations of PORTING.md. The rewrite run with
//! ``HashParams::legacy_hash_v12`` (HASH's bugs reproduced) is checked
//! tightly against the oracle; the default (fixed) run is checked against
//! the legacy run, so that any difference from the oracle is one of the
//! documented fixes.

mod common;

use common::{Control, Event, quantile, sorted};
use ndarray::Array2;
use seis_hash::misfit::{amplitude_misfit, polarity_misfit};
use seis_hash::prob::mech_prob;
use seis_hash::search::{amplitude_search, polarity_search};
use seis_hash::{EventResult, Failure, FocalMechanisms, RotationGrid, focal_mechanisms};

#[derive(Default, Debug)]
struct Stats {
    events: usize,
    compared: usize,
    /// Events whose quality codes (E and F, or A to D of every solution
    /// where both programs see the same acceptable set) differ between the
    /// oracle and the legacy run.
    codes_differ_legacy: Vec<String>,
    /// Events whose failure codes differ between the oracle and the fixed
    /// run, and whether each is explained by the gap truncation.
    failures_differ_fixed: Vec<(String, bool)>,
    /// Overlap of the acceptable sets: per event, the smaller of the two
    /// matched fractions (or, above 500, the fraction of the oracle's
    /// random subset found in the Rust set).
    overlaps: Vec<f64>,
    /// Events whose acceptable sets are identical (and below 500).
    identical_sets: usize,
    /// For those: rotation between the oracle and the legacy MECH_PROB
    /// solutions, and the largest probability and RMS differences.
    rot_legacy: Vec<f64>,
    prob_diff_legacy: f64,
    var_diff_legacy: f64,
    nmult_differ: usize,
    /// For those: events where the fixed MECH_PROB gives exactly the
    /// legacy solutions, and the rotation of the fixed preferred solution
    /// from the oracle where it does not.
    fixed_equals_legacy: usize,
    rot_fixed_differing: Vec<f64>,
    /// Largest misfit differences of the oracle's printed solution
    /// evaluated with the bug-compatible GET_MISF(_AMP).
    misfit_diff: f64,
    stdr_diff: f64,
    mavg_diff: f64,
    /// Number of values folded into the maxima above, so that an empty
    /// comparison cannot pass.
    n_solution_diffs: usize,
    n_misfit_diffs: usize,
}

/// Folds a difference into a running maximum. ``f64::max`` ignores NaN, so
/// a NaN difference is rejected explicitly.
fn fold(max: &mut f64, count: &mut usize, diffs: &[f64]) {
    for &d in diffs {
        assert!(d.is_finite(), "non-finite difference {d}");
        *max = max.max(d);
        *count += 1;
    }
}

/// Rotation angle between two mechanisms, required finite.
fn rotation(a: [f64; 3], b: [f64; 3]) -> f64 {
    let r = common::rotation(a, b);
    assert!(r.is_finite(), "rotation of {a:?} and {b:?} is {r}");
    r
}

fn run(flat: &common::Flat, control: &Control, legacy: bool) -> FocalMechanisms {
    focal_mechanisms(
        &flat.observations(),
        &flat.events(),
        &flat.given(),
        &control.params(7, legacy),
    )
    .unwrap()
}

fn as_rows(v: &[[f64; 3]]) -> Array2<f64> {
    Array2::from_shape_fn((v.len(), 3), |(i, j)| v[i][j])
}

fn compare(tag: &str, events: &[Event], control: &Control) -> Stats {
    let bin = common::oracle().expect("oracle");
    let out = common::run_oracle(&bin, tag, events, control);
    let flat = common::Flat::new(events);
    let legacy = run(&flat, control, true);
    let fixed = run(&flat, control, false);
    let grid = RotationGrid::new(control.dang).unwrap();
    let mut st = Stats::default();
    for ie in 0..legacy.len() {
        let (r, rf) = (legacy.event(ie), fixed.event(ie));
        st.events += 1;
        // Same observations, same first-trial rays.
        let oobs = out.obs.get(&ie).cloned().unwrap_or_default();
        assert_eq!(oobs.len(), r.used.len(), "event {ie}");
        let start = flat.offsets[ie] as usize;
        let (raz, rth) = common::rays_of(&r);
        for (k, &(i, az, th)) in oobs.iter().enumerate() {
            assert_eq!(start + i, r.used[k]);
            assert!((az - raz[k]).abs() < 6e-4 && (th - rth[k]).abs() < 6e-4);
        }
        assert_eq!(r.used, rf.used);
        let om = &out.mechs[&ie];
        let o = &om[0];
        // Gaps: the oracle reports them once enough observations are
        // present; the legacy run truncates them like HASH.
        if o.qual != 'F' {
            assert_eq!(o.magap as f64, r.azimuthal_gap, "event {ie}");
            assert_eq!(o.mpgap as f64, r.takeoff_gap, "event {ie}");
            assert_eq!(r.azimuthal_gap, rf.azimuthal_gap.trunc());
            assert_eq!(r.takeoff_gap, rf.takeoff_gap.trunc());
        }
        let codes = |x: &EventResult| -> String {
            let mut c: String = x.mechanisms.iter().map(|m| m.quality.code()).collect();
            if c.is_empty() {
                c.push(x.quality_code());
            }
            c
        };
        let ocodes: String = om.iter().map(|m| m.qual).collect();
        let check_codes = |st: &mut Stats| {
            if ocodes != codes(&r) {
                st.codes_differ_legacy
                    .push(format!("event {ie}: oracle {ocodes} legacy {}", codes(&r)));
            }
        };
        if (o.qual == 'E') != (rf.failure == Some(Failure::LargeGap)) {
            // Only the gap truncation may change E: the gap lies between
            // the limit and the next whole degree.
            let within = |g: f64, lim: i64| g > lim as f64 && g < (lim + 1) as f64;
            let explained = rf.failure == Some(Failure::LargeGap)
                && (within(rf.azimuthal_gap, control.max_agap)
                    || within(rf.takeoff_gap, control.max_pgap));
            st.failures_differ_fixed.push((
                format!("event {ie}: oracle {} fixed {}", o.qual, rf.quality_code()),
                explained,
            ));
        }
        if matches!(o.qual, 'E' | 'F') || r.failure.is_some() {
            check_codes(&mut st);
            continue;
        }
        st.compared += 1;
        let all = all_acceptable(&grid, &flat, &r, control);
        assert_eq!(all.len(), r.n_acceptable);
        let all_sdr: Vec<[f64; 3]> = all
            .iter()
            .map(|&i| {
                let (s, d, r) = grid.sdr(i);
                [s, d, r]
            })
            .collect();
        let full = o.nacc < 500;
        let (a, b) = common::overlap(&out.planes[&ie], &all_sdr);
        st.overlaps.push(if full { a.min(b) } else { a });
        if full && a == 1.0 && b == 1.0 && o.nacc == all.len() {
            // Same input to MECH_PROB in the same (grid) order.
            st.identical_sets += 1;
            check_codes(&mut st);
            let normals = as_rows(&all.iter().map(|&i| grid.normal(i)).collect::<Vec<_>>());
            let slips = as_rows(&all.iter().map(|&i| grid.slip(i)).collect::<Vec<_>>());
            let (nv, sv) = (normals.view(), slips.view());
            let lsol = mech_prob(nv, sv, control.cangle, control.prob_max, true).unwrap();
            let fsol = mech_prob(nv, sv, control.cangle, control.prob_max, false).unwrap();
            if lsol.len() != om.len() {
                st.nmult_differ += 1;
            }
            for (l, o) in lsol.iter().zip(om) {
                st.rot_legacy.push(rotation(
                    [o.strike, o.dip, o.rake],
                    [l.strike, l.dip, l.rake],
                ));
                let mut n = 0;
                fold(
                    &mut st.prob_diff_legacy,
                    &mut n,
                    &[(o.prob - l.probability).abs()],
                );
                // The fault/auxiliary labels follow the representative
                // plane, so compare the pair.
                let (v1, v2) = (o.var1.min(o.var2), o.var1.max(o.var2));
                let (w1, w2) = (l.rms_fault.min(l.rms_aux), l.rms_fault.max(l.rms_aux));
                fold(
                    &mut st.var_diff_legacy,
                    &mut n,
                    &[(v1 - w1).abs(), (v2 - w2).abs()],
                );
                assert_eq!(n, 3);
                st.n_solution_diffs += 1;
            }
            // The driver's solutions are these, graded.
            assert_eq!(r.mechanisms.len(), lsol.len());
            assert_eq!(rf.mechanisms.len(), fsol.len());
            assert!(
                r.mechanisms
                    .iter()
                    .zip(&lsol)
                    .all(|(m, s)| m.strike == s.strike)
            );
            assert!(
                rf.mechanisms
                    .iter()
                    .zip(&fsol)
                    .all(|(m, s)| m.strike == s.strike)
            );
            if fsol == lsol {
                st.fixed_equals_legacy += 1;
            } else {
                st.rot_fixed_differing.push(rotation(
                    [o.strike, o.dip, o.rake],
                    [fsol[0].strike, fsol[0].dip, fsol[0].rake],
                ));
            }
        }
        // Misfit of the oracle's own solution with the FPCOOR bug.
        let (pol, imp, sp) = flat.used_obs(&r);
        let (az, to) = common::rays_of(&r);
        let mech = [o.strike, o.dip, o.rake];
        let mut n = 0;
        if control.use_amp {
            let m =
                amplitude_misfit(az.view(), to.view(), pol.view(), sp.view(), mech, true).unwrap();
            fold(&mut st.mavg_diff, &mut n, &[(m.sp_misfit - o.mavg).abs()]);
            fold(
                &mut st.misfit_diff,
                &mut n,
                &[(m.misfit_fraction - o.mfrac).abs()],
            );
            fold(
                &mut st.stdr_diff,
                &mut n,
                &[(m.station_distribution_ratio - o.stdr).abs()],
            );
        } else {
            let m =
                polarity_misfit(az.view(), to.view(), pol.view(), imp.view(), mech, true).unwrap();
            fold(
                &mut st.misfit_diff,
                &mut n,
                &[(m.misfit_fraction - o.mfrac).abs()],
            );
            fold(
                &mut st.stdr_diff,
                &mut n,
                &[(m.station_distribution_ratio - o.stdr).abs()],
            );
        }
        assert_eq!(n, if control.use_amp { 3 } else { 2 });
        st.n_misfit_diffs += 1;
        assert_eq!((r.n_polarities, r.n_sp_ratios), (o.nppl, o.nspr));
    }
    st.overlaps = sorted(st.overlaps);
    st.rot_legacy = sorted(st.rot_legacy);
    st.rot_fixed_differing = sorted(st.rot_fixed_differing);
    st
}

/// The complete Rust acceptable set (grid indices) of a single-trial event,
/// from the search routines with the driver's limits.
fn all_acceptable(
    grid: &RotationGrid,
    flat: &common::Flat,
    r: &EventResult,
    c: &Control,
) -> Vec<usize> {
    let n = r.used.len();
    let (az, to) = common::rays_of(r);
    let az = az.into_shape_with_order((1, n)).unwrap();
    let to = to.into_shape_with_order((1, n)).unwrap();
    let (pol, imp, sp) = flat.used_obs(r);
    let params = c.params(7, true);
    let (pc, ac) = seis_hash::driver::search_criteria(r.n_polarities, r.n_sp_ratios, &params);
    if c.use_amp {
        amplitude_search(grid, az.view(), to.view(), pol.view(), sp.view(), &ac).unwrap()
    } else {
        polarity_search(grid, az.view(), to.view(), pol.view(), imp.view(), &pc).unwrap()
    }
}

/// Checks common to all data sets.
fn check_common(st: &Stats, min_mean_overlap: f64, min_overlap: f64) {
    assert!(st.compared >= 10, "{st:?}");
    // Every compared event contributed its misfits, and every solution of
    // an identical set its probability and RMS angles.
    assert_eq!(st.n_misfit_diffs, st.compared, "{st:?}");
    assert_eq!(st.n_solution_diffs, st.rot_legacy.len(), "{st:?}");
    assert!(st.n_solution_diffs >= st.identical_sets, "{st:?}");
    assert_eq!(st.overlaps.len(), st.compared, "{st:?}");
    assert!(st.overlaps.iter().all(|o| o.is_finite()), "{st:?}");
    let mean = st.overlaps.iter().sum::<f64>() / st.overlaps.len() as f64;
    assert!(mean > min_mean_overlap, "{st:?}");
    assert!(st.overlaps[0] > min_overlap, "{st:?}");
    // Identical input to MECH_PROB: the oracle averages in single precision
    // and prints two decimals, so 90 percent of its solutions must be
    // within 0.05 degrees of the legacy one, probabilities within 1e-3
    // (measured 5e-5, the printed resolution) and RMS angles within 0.05
    // degrees. MECH_AVG adds each mechanism in the form closest to the
    // first one; when two forms of a distant mechanism are equally close
    // within single-precision resolution (about 0.05 degrees) the oracle
    // may add the other form, which moves the average by a fraction of a
    // degree: at most 1 degree.
    assert!(st.identical_sets * 3 >= st.compared, "{st:?}");
    assert_eq!(st.nmult_differ, 0, "{st:?}");
    assert!(quantile(&st.rot_legacy, 0.9) < 0.05, "{st:?}");
    assert!(quantile(&st.rot_legacy, 1.0) < 1.0, "{st:?}");
    assert!(st.prob_diff_legacy < 1e-3, "{st:?}");
    assert!(st.var_diff_legacy < 0.05, "{st:?}");
    // The fixed MECH_PROB differs from the legacy one only in which
    // outlier is removed and when removal stops (HASH removes the last
    // mechanism above the truncated running maximum, and stops below
    // cutoff + 1). On these sets that moves the preferred mechanism by
    // less than 2 degrees (measured at most 1.5); where no removal is
    // affected the two are equal to the last bit.
    assert!(st.fixed_equals_legacy > 0, "{st:?}");
    assert!(st.rot_fixed_differing.iter().all(|&r| r < 2.0), "{st:?}");
    // GET_MISF(_AMP) at the oracle's own (printed) mechanism with its
    // FPCOOR bug reproduced: within 2e-3 (measured at the 4-decimal print
    // resolution).
    assert!(st.misfit_diff < 2e-3, "{st:?}");
    assert!(st.stdr_diff < 2e-3, "{st:?}");
    assert!(st.mavg_diff < 2e-3, "{st:?}");
    // Failure codes of the fixed run differ only by the gap truncation.
    assert!(st.failures_differ_fixed.iter().all(|f| f.1), "{st:?}");
}

fn report(name: &str, st: &Stats) {
    let mean = st.overlaps.iter().sum::<f64>() / st.overlaps.len().max(1) as f64;
    eprintln!(
        "{name}: events {} compared {}; quality codes differing (legacy) {:?}; failure codes differing (fixed) {:?}\n  overlap min {:.4} mean {:.4}; identical sets {}\n  legacy MECH_PROB vs oracle: max rot {:.4} max dprob {:.2e} max dvar {:.3}\n  fixed MECH_PROB equal to legacy on {} of {}; rotation to oracle where not: {:?}\n  misfit {:.1e} stdr {:.1e} mavg {:.1e}",
        st.events,
        st.compared,
        st.codes_differ_legacy,
        st.failures_differ_fixed,
        st.overlaps.first().unwrap_or(&f64::NAN),
        mean,
        st.identical_sets,
        st.rot_legacy.last().unwrap_or(&0.0),
        st.prob_diff_legacy,
        st.var_diff_legacy,
        st.fixed_equals_legacy,
        st.identical_sets,
        st.rot_fixed_differing,
        st.misfit_diff,
        st.stdr_diff,
        st.mavg_diff
    );
}

#[test]
fn polarity_search_single_trial_synthetic() {
    let Some(_bin) = common::oracle() else { return };
    // Default gap limits (90 and 60 degrees): some events fail with E.
    let (events, _) = common::synthetic_given(11, 40, (14, 40), 0.05, 0.3, (0.0, 0.0));
    let control = Control {
        nmc: 1,
        ..Control::default()
    };
    let st = compare("pol1", &events, &control);
    report("polarity synthetic", &st);
    // Quality codes (grades with the bug-compatible misfit, E and F) agree
    // exactly.
    assert!(st.codes_differ_legacy.is_empty(), "{st:?}");
    // A polarity prediction can only differ where a ray lies within
    // single-precision rounding of a nodal plane, flipping one misfit count.
    check_common(&st, 0.995, 0.95);
}

#[test]
fn polarity_search_single_trial_north1() {
    let Some(_bin) = common::oracle() else { return };
    let events = common::north1_events();
    assert_eq!(events.len(), 24);
    let control = Control {
        nmc: 1,
        ..Control::default()
    };
    let st = compare("north1", &events, &control);
    report("north1", &st);
    assert!(st.codes_differ_legacy.is_empty(), "{st:?}");
    check_common(&st, 0.995, 0.95);
}

#[test]
fn amplitude_search_single_trial_synthetic() {
    let Some(_bin) = common::oracle() else { return };
    let (events, _) = common::synthetic_amp(23, 30, 12, 10, 0.05, 0.2);
    let control = Control {
        nmc: 1,
        max_agap: 120,
        use_amp: true,
        ..Control::default()
    };
    let st = compare("amp1", &events, &control);
    report("amplitude synthetic", &st);
    assert!(st.codes_differ_legacy.is_empty(), "{st:?}");
    // FOCALAMP_MC rounds direction cosines with NINT before its 1-degree
    // table lookups; single-precision rounding moves some lookups to the
    // neighbouring entry, and the table holds 4.0 where the oracle's
    // single-precision table has ~7.7 for zero P amplitude on nodal-plane
    // nodes (PORTING.md). Both shift summed ratio misfits across the
    // acceptance limit for a few mechanisms.
    check_common(&st, 0.98, 0.85);
}

/// The oracle's result for an event does not depend on the events run
/// before it: each event alone gives what it gives in the batch, with and
/// without S/P ratios. HASH v1.2's FOCALAMP_MC sets its table step `astep`
/// only on its first call and does not save it; built without static local
/// variables (`vendor/hash/CMakeLists.txt`), an oracle at -O0 ignores the
/// S/P ratios of every event but the first (PORTING.md, deviation 20). With
/// one trial nothing is random but the sample of an event with 500 or more
/// acceptable mechanisms (HASH's `nmax0`), drawn from one `rand` stream for
/// the run; those events are only checked to reach 500 alone too. The
/// polarity-only events have more polarities, so that fewer reach it.
#[test]
fn oracle_events_do_not_depend_on_each_other() {
    let Some(bin) = common::oracle() else { return };
    for (use_amp, n_pol, n_sp) in [(false, 30, 0), (true, 12, 10)] {
        let (events, _) = common::synthetic_amp(23, 30, n_pol, n_sp, 0.05, 0.2);
        let control = Control {
            nmc: 1,
            max_agap: 120,
            use_amp,
            ..Control::default()
        };
        let batch = common::run_oracle(&bin, "batch", &events, &control);
        // The printed values of each solution; the event number differs.
        let printed = |m: &[common::OracleMech]| -> Vec<String> {
            m.iter()
                .map(|m| {
                    let mut m = m.clone();
                    m.event = 0;
                    format!("{m:?}")
                })
                .collect()
        };
        // Events with acceptable mechanisms (and S/P ratios, where used)
        // compared in full.
        let mut compared = 0;
        for (i, event) in events.iter().enumerate() {
            let alone = common::run_oracle(&bin, "alone", std::slice::from_ref(event), &control);
            let (a, b) = (&alone.mechs[&0], &batch.mechs[&i]);
            let what = format!("event {i}, S/P ratios {use_amp}");
            if b[0].nacc >= 500 {
                assert!(a[0].nacc >= 500, "{what}: {} alone", a[0].nacc);
                continue;
            }
            assert_eq!(printed(a), printed(b), "{what}");
            assert_eq!(alone.planes.get(&0), batch.planes.get(&i), "{what}");
            assert_eq!(alone.obs.get(&0), batch.obs.get(&i), "{what}");
            if b[0].nacc > 0 && (!use_amp || b[0].nspr > 0) {
                compared += 1;
            }
        }
        eprintln!(
            "S/P ratios {use_amp}: {compared} of {} events compared",
            events.len()
        );
        assert!(compared >= 20, "{compared}");
    }
}
