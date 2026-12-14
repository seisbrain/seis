//! The test event shipped with Hypoinverse (`vendor/hypoinverse/testone`),
//! read with the crate's file readers and located with the settings of
//! `testone.hyp`, compared with the stored reference archive
//! `testone.arc2` and, with `ASEIS_BIN_DIR`, a fresh run of `hyp2000`.

mod common;

use aseis_hypoinverse::formats::read_archive;
use aseis_hypoinverse::{Config, Remark, Status, locate};
use common::RunView;
use common::synth::{self, Tolerance};

fn check_against(arc_text: &str) {
    let t = common::testone();
    let reference = read_archive(arc_text).unwrap();
    assert_eq!(reference.len(), 1);
    let h = &reference[0].header;
    for (legacy_hypoinverse141, tol) in [(true, Tolerance::legacy()), (false, Tolerance::default())]
    {
        let config = Config {
            legacy_hypoinverse141,
            ..t.config.clone()
        };
        let out = locate(
            &config,
            &t.model,
            &t.data.stations(),
            &t.data.picks(),
            Some(&t.data.trials()),
        )
        .unwrap();
        let loc = out.event(0);
        assert_eq!(loc.status, Status::Located);
        assert_eq!(loc.remark, Remark::None);
        assert_eq!(loc.quality, b'A');
        assert_eq!(loc.n_valid, h.n_valid);
        assert_eq!(loc.datum_stations, 5);
        let view = RunView {
            model: &t.model,
            legacy: legacy_hypoinverse141,
            data: &t.data,
            input: &t.input,
            out: &out,
        };
        let d = common::compare(&view, 0, &reference[0]);
        eprintln!("testone differences (legacy {legacy_hypoinverse141}): {d:#?}");
        let v = synth::violations(&d, &tol, h);
        assert!(v.is_empty(), "legacy {legacy_hypoinverse141}: {v:?}");
        // The default mode also weights one S pick that the original's
        // truncated times put just below 0.1.
        assert_eq!(d.n_picks, if legacy_hypoinverse141 { 78 } else { 79 });
        assert_eq!(d.branch_flips, 0);
        // All three axes of this event are resolved.
        assert!(d.axis_direction > 0.0);
    }
}

#[test]
fn testone_matches_reference_archive() {
    check_against(&common::read(&common::testone_dir().join("testone.arc2")));
}

#[test]
fn testone_matches_fresh_oracle_run() {
    let Some(bin) = common::oracle_binary() else {
        return;
    };
    let dir = synth::case_dir("testone");
    let src = common::testone_dir();
    for f in [
        "testone.hyp",
        "testone.phs",
        "allseed.sta",
        "gey.crh",
        "gey4.del",
        "all2000seed.fmc",
        "all2000seed.cal",
    ] {
        std::fs::copy(src.join(f), dir.join(f)).unwrap();
    }
    let _ = std::fs::remove_file(dir.join("testone.arc"));
    synth::run_oracle(&bin, &dir, "testone.hyp");
    check_against(&common::read(&dir.join("testone.arc")));
}

#[test]
fn require_reference_rule() {
    // The same rule as tests/conftest.py::require_reference.
    for (value, required) in [
        (None, false),
        (Some(""), false),
        (Some("0"), false),
        (Some("1"), true),
        (Some("true"), true),
        (Some("yes"), true),
    ] {
        assert_eq!(common::required(value), required, "{value:?}");
    }
}
