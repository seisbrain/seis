//! `aseis_hash::files::parse_fpfit_phase` on any text: an error or columns of one
//! length, never a panic.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let Ok(p) = aseis_hash::files::parse_fpfit_phase(&text) else {
        return;
    };
    let e = &p.events;
    let n = e.event_id.len();
    for len in [
        e.time.len(),
        e.latitude.len(),
        e.longitude.len(),
        e.depth.len(),
        e.magnitude.len(),
        e.horizontal_uncertainty.len(),
        e.vertical_uncertainty.len(),
    ] {
        assert_eq!(len, n);
    }
    let c = &p.cards;
    let m = c.event.len();
    for len in [
        c.station.len(),
        c.network.len(),
        c.channel.len(),
        c.onset.len(),
        c.polarity.len(),
        c.weight.len(),
        c.distance.len(),
        c.takeoff.len(),
        c.azimuth.len(),
        c.takeoff_uncertainty.len(),
        c.azimuth_uncertainty.len(),
    ] {
        assert_eq!(len, m);
    }
    assert!(c.event.windows(2).all(|w| w[0] <= w[1]));
    assert!(c.event.iter().all(|&i| i >= 0 && (i as usize) < n));
    assert!(e.time.iter().all(|&t| t != i64::MIN));
    assert!(c.station.iter().all(|s| !s.is_empty()));
    for v in [
        &e.latitude,
        &e.longitude,
        &e.depth,
        &e.magnitude,
        &c.distance,
        &c.takeoff,
    ] {
        assert!(v.iter().all(|x| !x.is_infinite()));
    }
});
