//! Two real events whose depths are poorly resolved, so that the
//! convergence test of `hyloc.for` decides where the iterations end, and
//! so the solution: once the depth is free and both weightings have
//! started, the original stops when the RMS changes by less than `DRQT`
//! (0.001 s) or the last step was shorter than `DQUIT` (0.04 km), or after
//! `ITRLIM` (20) iterations. For each event, `tests/data/stop_test` holds
//! the files `hyp2000` read in a seis case study
//! (`seis.test.reference.hypoinverse` wrote them: station file, CRH
//! models, a phase file with the trial in the header) and the archive it
//! wrote. Legacy mode follows the original to the same iteration; the
//! default mode, or a trial that the header's precision did not round,
//! can stop at another (see `PORTING.md`, "Reference inputs and the stop
//! test").

mod common;

use common::synth::{self, Tolerance};
use common::{Diffs, RunView};
use seis_hypoinverse::formats::{
    ArchiveEvent, Dataset, Letters, TrialSource, build_dataset, read_archive, read_crh,
    read_stations,
};
use seis_hypoinverse::{Config, CrustModel, Locations, Remark, Status, VelocityModel};
use std::path::{Path, PathBuf};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/stop_test")
}

/// The files of `name`, read with the crate's readers.
struct Event {
    model: CrustModel,
    data: Dataset,
    input: Vec<ArchiveEvent>,
}

fn event(name: &str) -> Event {
    let read = |suffix: &str| common::read(&data_dir().join(format!("{name}{suffix}")));
    let stations = read_stations(&read(".sta")).unwrap();
    let (_, p) = read_crh(&read("_p.crh")).unwrap();
    let (_, s) = read_crh(&read("_s.crh")).unwrap();
    let input = read_archive(&read(".phs")).unwrap();
    let data = build_dataset(
        &stations,
        &[],
        &input,
        Letters::default(),
        TrialSource::Header,
    )
    .unwrap();
    let model = CrustModel::with_s_model(VelocityModel::Layered(p), VelocityModel::Layered(s));
    Event { model, data, input }
}

/// The event located with the reference wrapper's settings (the
/// defaults).
fn located(ev: &Event, legacy: bool) -> Locations {
    let out = synth::locate_data(&Config::default(), legacy, &ev.model, &ev.data);
    assert_eq!(out.event(0).status, Status::Located);
    out
}

fn diffs(ev: &Event, out: &Locations, legacy: bool, arc: &ArchiveEvent) -> Diffs {
    let view = RunView {
        model: &ev.model,
        legacy,
        data: &ev.data,
        input: &ev.input,
        out,
    };
    common::compare(&view, 0, arc)
}

/// The original's result for `name`: its archive and its iteration count.
/// The stored archive always, with the count of the run that wrote it;
/// with `SEIS_BIN_DIR` also a fresh run on the same files, whose count is
/// read from its print file (`ITR`, columns 27-30 of the summary line,
/// `hylst.for`).
fn originals(name: &str, recorded_iterations: i64) -> Vec<(ArchiveEvent, i64)> {
    let parse = |text: &str| {
        let mut a = read_archive(text).unwrap();
        assert_eq!(a.len(), 1);
        a.remove(0)
    };
    let stored = common::read(&data_dir().join(format!("{name}.arc")));
    let mut runs = vec![(parse(&stored), recorded_iterations)];
    if let Some(bin) = common::oracle_binary() {
        let dir = synth::case_dir(&format!("stop_test_{name}"));
        for suffix in [".sta", "_p.crh", "_s.crh", ".phs"] {
            let file = format!("{name}{suffix}");
            std::fs::copy(data_dir().join(&file), dir.join(&file)).unwrap();
        }
        // The commands of the seis reference wrapper.
        let commands = format!(
            "200 T 1900 0\nLET 5 2 3 2 2\nH71 1 3 3\nSTA '{name}.sta'\n\
             CRH 1 '{name}_p.crh'\nCRH 2 '{name}_s.crh'\nSAL 1 2\nZTR 5.00 F\n\
             MIN 4\nERR 0.100\nERF T\nREP F F\nTOP F\nLST 0 0 0\nKPR 2\nCOP 3\n\
             CAR 1\nPHS '{name}.phs'\nPRT 'out.prt'\nARC 'out.arc'\n"
        );
        std::fs::write(dir.join("run.hyp"), commands).unwrap();
        for out in ["out.arc", "out.prt"] {
            let _ = std::fs::remove_file(dir.join(out));
        }
        synth::run_oracle(&bin, &dir, "run.hyp");
        let prt = common::read(&dir.join("out.prt"));
        let summary = prt
            .lines()
            .skip_while(|l| !l.starts_with(" NSTA NPHS  DMIN MODEL GAP ITR"))
            .nth(1)
            .unwrap();
        let itr = summary[26..30].trim().parse().unwrap();
        runs.push((parse(&common::read(&dir.join("out.arc"))), itr));
    }
    runs
}

/// Case study 10 (Bingham Canyon, 2013-04-04 15:10 UTC), 7 P picks. The
/// trial is at 10.82 km and the steps aim above the model top: three
/// air-quake halvings bring the depth to 1.35 km, just above the 1.4 km
/// layer top, where it is unresolved (a fourth singular value of 4e-7,
/// remark `-`). From the header's trial the RMS falls by 0.0014 s at
/// iteration 5, just more than `DRQT`, after a step of 1.35 km; the
/// original goes on and stops at iteration 7, after a step of 0.02 km
/// (RMS 0.25 s). From the catalog's trial before the header rounded it
/// (by 0.005 s, 0.004 minutes and 2 m) the RMS rises by 0.0007 s at
/// iteration 5 and legacy mode stops there, 0.13 s later and 0.15 km away
/// (RMS 0.29 s).
#[test]
fn bingham_canyon_trial_precision_decides_the_stop() {
    let mut ev = event("bingham_canyon");
    let legacy = located(&ev, true);
    let default = located(&ev, false);
    for (arc, itr) in originals("bingham_canyon", 7) {
        assert_eq!(legacy.event(0).iterations, itr);
        let d = diffs(&ev, &legacy, true, &arc);
        let v = synth::violations(&d, &Tolerance::legacy(), &arc.header);
        assert!(v.is_empty(), "legacy: {v:?}");
        let d = diffs(&ev, &default, false, &arc);
        let v = synth::violations(&d, &Tolerance::default(), &arc.header);
        assert!(v.is_empty(), "default: {v:?}");
    }
    let (rms, time) = (legacy.event(0).rms, legacy.event(0).origin_time);
    let d = &mut ev.data;
    // The header's trial: 57.69 s, 40 32.85N, 112 7.09W, 10.82 km.
    assert!((d.trial_origin_time[0] - 1365088257.69).abs() < 1e-6);
    assert!((d.trial_latitude[0] - (40.0 + 32.85 / 60.0)).abs() < 1e-9);
    assert!((d.trial_longitude[0] + 112.0 + 7.09 / 60.0).abs() < 1e-9);
    assert!((d.trial_depth[0] - 10.82).abs() < 1e-9);
    d.trial_origin_time[0] = 1365088257.694695;
    d.trial_latitude[0] = 40.54743787602333;
    d.trial_longitude[0] = -112.11824217870358;
    d.trial_depth[0] = 10.82215;
    let moved = located(&ev, true).event(0);
    assert_eq!(moved.iterations, 5);
    assert!(moved.rms > rms + 0.03, "{} {rms}", moved.rms);
    assert!(
        moved.origin_time - time > 0.1,
        "{}",
        moved.origin_time - time
    );
}

/// Case study 08 (Delta, 2023-10-18 16:29 UTC, M4.2), the originals' 11 P
/// picks, the closest station 53 km away and ERZ 3.2 km. Once the damping
/// is halved (iteration 13) the depth steps shrink, to 0.1 km at
/// iteration 19, where the original's RMS falls by 0.0005 s and it stops;
/// so does legacy mode. The default mode, with exact calculated times and
/// azimuths, falls by 0.002 s there, goes on and stops at the iteration
/// limit (iteration 21, remark `#`), 0.16 km deeper than the original on
/// the same files. From the catalog's trial before the header rounded it,
/// legacy mode stops at iteration 20, 0.12 km deeper.
#[test]
fn delta_stops_where_the_rms_settles() {
    let mut ev = event("delta");
    let legacy = located(&ev, true);
    let default = located(&ev, false);
    assert_eq!(default.event(0).iterations, 21);
    assert_eq!(default.event(0).remark, Remark::Convergence);
    for (arc, itr) in originals("delta", 19) {
        assert_eq!(legacy.event(0).iterations, itr);
        let d = diffs(&ev, &legacy, true, &arc);
        let v = synth::violations(&d, &Tolerance::legacy(), &arc.header);
        assert!(v.is_empty(), "legacy: {v:?}");
        // Default: deeper and later, the iteration limit's remark, and
        // everything else within the default tolerances.
        let d = diffs(&ev, &default, false, &arc);
        assert!(d.depth > 0.12 && d.depth < 0.2, "{}", d.depth);
        assert!(d.origin_time > 0.015 && d.origin_time < 0.03, "{d:?}");
        let tol = Tolerance {
            depth: 0.2,
            origin_time: 0.03,
            ..Tolerance::default()
        };
        let v = synth::violations(&d, &tol, &arc.header);
        assert_eq!(v, ["remark differs"], "default: {d:?}");
    }
    let d = &mut ev.data;
    d.trial_origin_time[0] = 1697646552.659315;
    d.trial_latitude[0] = 38.18295599754952;
    d.trial_longitude[0] = -121.64282368200867;
    d.trial_depth[0] = 3.67711;
    let moved = located(&ev, true);
    assert_eq!(moved.event(0).iterations, 20);
    let deeper = moved.model_depth[0] - legacy.model_depth[0];
    assert!(deeper > 0.08 && deeper < 0.2, "{deeper}");
}
