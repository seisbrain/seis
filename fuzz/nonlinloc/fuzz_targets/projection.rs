#![no_main]
//! Map projections from arbitrary TRANS / TRANSFORM text and points.

#[path = "common.rs"]
mod common;

use aseis_nonlinloc::MapProjection;
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let split = data.iter().position(|&b| b == b'\n').unwrap_or(data.len());
    let (head, rest) = data.split_at(split);
    let Ok(text) = std::str::from_utf8(head) else {
        return;
    };
    let p = if text.starts_with("TRANSFORM") {
        MapProjection::from_transform(text)
    } else {
        MapProjection::parse(text)
    };
    let Ok(p) = p else {
        return;
    };
    let again = MapProjection::parse(&p.trans_args()).expect("TRANS arguments parse back");
    assert_eq!(again.trans_args(), p.trans_args());
    let _ = MapProjection::from_transform(&p.transform_string());
    let mut b = Bytes(rest);
    for _ in 0..4 {
        let (x, y) = p.to_xy(b.f64(-90.0, 90.0), b.f64(-180.0, 180.0));
        let _ = p.to_latlon(x, y);
        let _ = p.rect_to_geog_angle(b.f64(-720.0, 720.0));
    }
});
