#![no_main]
//! Station, delay and archive texts assembled into arrays and located.

#[path = "common.rs"]
mod common;

use aseis_hypoinverse::formats::{
    Letters, TrialSource, build_dataset, read_archive, read_delays, read_stations,
};
use aseis_hypoinverse::{Config, CrustModel, LayeredModel, VelocityModel, locate};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let letters = Letters {
        station: b.below(7) as i64 - 1,
        network: b.below(4) as i64,
        channel: b.below(4) as i64,
        location: b.below(4) as i64,
    };
    let trials = [
        TrialSource::None,
        TrialSource::Terminator,
        TrialSource::Header,
    ][b.below(3)];
    let text = b.text();
    // Three files in one input, separated by NUL characters.
    let mut parts = text.splitn(3, '\0');
    let (sta, arc, del) = (
        parts.next().unwrap_or(""),
        parts.next().unwrap_or(""),
        parts.next().unwrap_or(""),
    );
    let (Ok(st), Ok(ev), Ok(de)) = (read_stations(sta), read_archive(arc), read_delays(del)) else {
        return;
    };
    let Ok(d) = build_dataset(&st, &de, &ev, letters, trials) else {
        return;
    };
    let layers = LayeredModel::new(
        ndarray::aview1(&[5.0, 6.0, 7.0]),
        ndarray::aview1(&[0.0, 4.0, 20.0]),
    )
    .unwrap();
    let model = CrustModel::with_ratio(VelocityModel::Layered(layers), 1.73);
    let out = locate(
        &Config::default(),
        &model,
        &d.stations(),
        &d.picks(),
        Some(&d.trials()),
    )
    .expect("assembled arrays are valid");
    assert_eq!(out.len(), d.event_offsets.len() - 1);
});
