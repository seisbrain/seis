#![no_main]
//! The locator and `trial_datums` on arbitrary stations, picks, trials,
//! models and settings: an error for bad parameters, otherwise one result
//! per event and pick.

#[path = "common.rs"]
mod common;

use std::sync::Arc;

use aseis_hypoinverse::{
    Config, CrustModel, Picks, SModel, Stations, Trials, locate, trial_datums,
};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let Some(p) = common::model(&mut b) else {
        return;
    };
    let s = if b.u8() < 200 {
        SModel::Ratio {
            vp_vs: b.f64(1.5, 2.0),
            offset: b.f64(-0.5, 0.5),
        }
    } else {
        match common::model(&mut b) {
            Some(m) => SModel::Model(Arc::new(m)),
            None => return,
        }
    };
    let model = CrustModel { p: Arc::new(p), s };
    let n_sta = 1 + b.below(10);
    let lat = b.floats(n_sta, 38.0, 39.0);
    let lon = b.floats(n_sta, -123.0, -122.0);
    let elev = b.floats(n_sta, -200.0, 2500.0);
    let delay = b.floats(n_sta, -0.5, 0.5);
    let site = b.ints(n_sta, -1, 3);
    let n_ev = b.below(4);
    let mut offsets = vec![0i64];
    for _ in 0..n_ev {
        let k = b.below(16) as i64;
        offsets.push(offsets.last().unwrap() + k);
    }
    if b.u8() > 250 {
        let i = b.below(offsets.len());
        offsets[i] = b.ints(1, -3, 40)[0];
    }
    let offsets = ndarray::Array1::from(offsets);
    let n = (*offsets.last().unwrap()).max(0) as usize;
    let station = b.ints(n, -1, n_sta as i64);
    let phase = b.ints(n, -1, 2);
    // Usually within a minute; sometimes beyond the 6-minute window.
    let span = if b.u8() < 220 { 60.0 } else { 3000.0 };
    let time = b.floats(n, 1.6e9, 1.6e9 + span);
    let code = b.ints(n, -1, 10);
    let mut stations = Stations::new(lat.view(), lon.view(), elev.view());
    if b.bool() {
        stations.p_delay = Some(delay.view());
    }
    if b.bool() {
        stations.site = Some(site.view());
    }
    let picks = Picks {
        event_offsets: offsets.view(),
        station: station.view(),
        phase: phase.view(),
        time: time.view(),
        weight_code: code.view(),
    };
    let tl = b.floats(n_ev, 38.0, 39.0);
    let tn = b.floats(n_ev, -123.0, -122.0);
    let tz = b.floats(n_ev, -1.0, 40.0);
    let tt = b.floats(n_ev, 1.6e9 - 10.0, 1.6e9 + 10.0);
    let tf = b.ints(n_ev, -1, 4);
    let trials = Trials {
        latitude: tl.view(),
        longitude: tn.view(),
        depth: tz.view(),
        origin_time: tt.view(),
        fix: tf.view(),
    };
    let n_depths = 1 + b.below(3);
    let config = Config {
        trial_depths: b.floats(n_depths, 0.0, 30.0).to_vec(),
        fix_depth: b.u8() > 230,
        max_iterations: b.below(30) as i64,
        keep_weak_events: b.bool(),
        legacy_hypoinverse141: b.bool(),
        ..Config::default()
    };
    if let Ok(datum) = trial_datums(&config, &model, &stations, &picks, &trials) {
        assert_eq!(datum.len(), offsets.len() - 1);
        assert!(datum.iter().all(|d| d.is_nan() || d.is_finite()));
    }
    let Ok(out) = locate(
        &config,
        &model,
        &stations,
        &picks,
        b.bool().then_some(&trials),
    ) else {
        return;
    };
    assert_eq!(out.len(), offsets.len() - 1);
    assert_eq!(out.pick_residual.len(), n);
    assert_eq!(out.pick_skipped.len(), n);
    for e in 0..out.len() {
        if out.status[e] == 0 {
            let loc = out.event(e);
            let loc =
                format!("{loc:?}\n{model:?}\n{stations:?}\n{picks:?}\n{trials:?}\n{config:?}");
            let l = out.event(e);
            assert!(l.latitude.is_finite() && l.longitude.is_finite(), "{loc}");
            assert!(l.depth.is_finite() && l.origin_time.is_finite(), "{loc}");
            assert!(l.rms.is_finite(), "{loc}");
        }
    }
});
