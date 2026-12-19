//! Adjacent CRH layers of equal velocity. `LayeredModel::new` (and so
//! `read_crh`) merges them into one layer, in both modes. The original
//! keeps them, and `hytrh.for` (HYTRH) then fails for a source in the upper
//! layer of such a pair: the square root of the velocity difference is 0,
//! the critical distance of the layer below is Inf - Inf (NaN) and the
//! crossover distance `XOVMAX` 0/0, so the direct ray is never tried and a
//! refraction along the top of the lower layer passes the distance check
//! at every distance; unless a deeper refraction is faster, its time is
//! independent of depth, with dT/dz 0, takeoff 90 degrees, and early (see
//! `PORTING.md`, "Adjacent layers of equal velocity are merged").

mod common;

use common::synth::{self, Case, SynthTrial, Tolerance};
use seis_hypoinverse::formats::{ArchiveEvent, TrialSource, read_crh};
use seis_hypoinverse::{Config, CrustModel, VelocityModel};

/// The P model of the synthetic cases, and the same with a layer top at
/// 10 km of the velocity above it.
const MERGED: &str =
    "SYNP SYNTHETIC P\n 4.50 0.00\n 5.50 2.00\n 6.10 6.00\n 6.50 15.00\n 7.90 28.00\n";
const TIED: &str =
    "SYNP SYNTHETIC P\n 4.50 0.00\n 5.50 2.00\n 6.10 6.00\n 6.10 10.00\n 6.50 15.00\n 7.90 28.00\n";

#[test]
fn equal_layers_are_merged() {
    let tied = read_crh(TIED).unwrap().1;
    let merged = read_crh(MERGED).unwrap().1;
    assert_eq!(tied, merged);
    assert_eq!(tied.top(), [0.0, 2.0, 6.0, 15.0, 28.0]);
    // Several equal layers in a row, and at the bottom.
    let many = "X\n 4.50 0.00\n 5.50 2.00\n 5.50 3.00\n 5.50 4.00\n 6.10 6.00\n 6.10 9.00\n";
    let many = read_crh(many).unwrap().1;
    assert_eq!(many.top(), [0.0, 2.0, 6.0]);
    assert_eq!(many.velocity(), [4.5, 5.5, 6.1]);
}

/// A case of events between 7 and 9.8 km, in the upper of the two equal
/// layers of [`TIED`], in a network of 30 km radius, with the hypocenter
/// and origin time fixed at the truth (`O`), read from the CRH file `crh`
/// and located with the default settings.
fn case(name: &str, crh: &str) -> Case {
    let model = CrustModel::with_ratio(VelocityModel::Layered(read_crh(crh).unwrap().1), 1.73);
    let mut sp = synth::spec(21, 12);
    sp.depth = (7.0, 9.8);
    sp.radius = 30.0;
    sp.outliers = 0.0;
    sp.s_fraction = 0.5;
    let mut synth = synth::generate(&sp, &model);
    for ev in &mut synth.events {
        ev.trial = SynthTrial::Full(
            'O',
            (ev.origin_time * 100.0).round() / 100.0,
            synth::quantize(ev.latitude),
            synth::quantize(ev.longitude),
            (ev.depth * 100.0).round() / 100.0,
        );
    }
    Case {
        name: name.into(),
        commands: vec!["CRH 1 'p.crh'".into(), "POS 1.73".into()],
        files: vec![("p.crh".into(), crh.into())],
        trial_source: TrialSource::Terminator,
        config: Config::default(),
        model,
        synth,
        with_delays: false,
    }
}

/// (station, phase) -> (takeoff, residual) of an archive event.
fn readings(arc: &ArchiveEvent) -> Vec<((String, bool), (f64, f64))> {
    let mut out = Vec::new();
    for ph in &arc.phases {
        for (s, r) in [(false, &ph.p), (true, &ph.s)] {
            if let Some(r) = r {
                out.push(((ph.station.clone(), s), (ph.takeoff, r.residual)));
            }
        }
    }
    out
}

/// The port locates identically on both files; the original agrees with it
/// on the merged file, and on the tied file takes the false refraction
/// (takeoff 90 degrees) for every reading, with early times.
#[test]
fn the_original_fails_in_the_upper_equal_layer() {
    let tied = case("equal_velocities_tied", TIED).run();
    let merged = case("equal_velocities_merged", MERGED).run();
    let model = case("equal_velocities_model", MERGED).model;
    for (a, b) in [(&tied.rust, &merged.rust), (&tied.legacy, &merged.legacy)] {
        assert_eq!(a.origin_time, b.origin_time);
        assert_eq!(a.model_depth, b.model_depth);
        assert_eq!(a.pick_residual, b.pick_residual);
        assert_eq!(a.pick_takeoff, b.pick_takeoff);
    }
    // The readings of the nearer stations leave upward (takeoff above 90
    // degrees) in the port.
    let up = tied.rust.pick_takeoff.iter().filter(|a| **a > 90.0).count();
    assert!(up > 50, "{up}");
    let (Some(on_tied), Some(on_merged)) = (&tied.oracle, &merged.oracle) else {
        return;
    };
    // The tolerances of the fixed synthetic cases.
    let fixed = [
        Tolerance {
            rms: 0.012,
            residual: 0.03,
            weight: 0.12,
            ..Tolerance::default()
        },
        Tolerance {
            weight: 0.03,
            ..Tolerance::legacy()
        },
    ];
    let (mut early, mut later, mut merged_up, mut n) = (0, 0, 0, 0);
    for e in 0..on_merged.len() {
        let (t, m) = (on_tied[e].as_ref().unwrap(), on_merged[e].as_ref().unwrap());
        for (legacy, tol) in [false, true].into_iter().zip(&fixed) {
            let d = common::compare(&merged.view(&model, legacy), e, m);
            let v = synth::violations(&d, tol, &m.header);
            assert!(v.is_empty(), "event {} legacy {legacy}: {v:?}", e + 1);
        }
        let m = readings(m);
        let t = readings(t);
        assert_eq!(m.len(), t.len());
        for ((key, (takeoff, residual)), (key2, (merged_takeoff, merged_residual))) in
            t.iter().zip(&m)
        {
            assert_eq!(key, key2);
            assert_eq!(*takeoff, 90.0, "event {} {key:?}", e + 1);
            merged_up += usize::from(*merged_takeoff > 90.0);
            // Residuals are observed minus calculated: a larger one is an
            // earlier time.
            early += usize::from(residual - merged_residual > 0.1);
            later += usize::from(residual - merged_residual < -0.01);
            n += 1;
        }
    }
    // Every reading leaves upward on the merged file.
    assert_eq!(merged_up, n);
    // 91 of 357 measured, up to 1.3 s; none later beyond the archive's
    // 0.01 s.
    assert!(early > 50, "{early} of {n}");
    assert_eq!(later, 0);
}
