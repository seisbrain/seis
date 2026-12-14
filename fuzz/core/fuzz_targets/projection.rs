#![no_main]
//! Map projections from arbitrary text (NonLinLoc TRANS arguments and
//! TRANSFORM lines, the lossless text form, PROJ names) and points: every
//! text form a projection writes reads back to an equal projection.

#[path = "common.rs"]
mod common;

use aseis_core::proj::Projection;
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let split = data.iter().position(|&b| b == b'\n').unwrap_or(data.len());
    let (head, rest) = data.split_at(split);
    let Ok(text) = std::str::from_utf8(head) else {
        return;
    };
    let mut b = Bytes(rest);
    let p = match b.below(4) {
        0 => Projection::from_nll_trans(text),
        1 => Projection::from_nll_transform(text).map(|p| p.unwrap_or_else(Projection::identity)),
        2 => Projection::from_string(text),
        _ => {
            let mut words = text.split_whitespace();
            let (kind, ell) = (words.next().unwrap_or(""), words.next().unwrap_or(""));
            let parallels = b.bool().then(|| (b.f64(-90.0, 90.0), b.f64(-90.0, 90.0)));
            Projection::from_proj_names(
                kind,
                ell,
                b.f64(-90.0, 90.0),
                b.f64(-360.0, 360.0),
                b.f64(-360.0, 360.0),
                parallels,
            )
        }
    };
    let Ok(p) = p else {
        return;
    };
    let again = Projection::from_string(&p.to_string()).expect("the text form parses back");
    assert!(again == p, "{p} read back as {again}");
    if let Some(args) = p.nll_trans_args() {
        let q = Projection::from_nll_trans(&args).expect("TRANS arguments parse back");
        assert_eq!(q.nll_trans_args(), Some(args));
    }
    if let Some(line) = p.nll_transform_line() {
        let _ = Projection::from_nll_transform(&line).expect("TRANSFORM line parses back");
    }
    let _ = p.growclust3d();
    for _ in 0..4 {
        let (x, y) = p.to_xy(b.f64(-90.0, 90.0), b.f64(-180.0, 180.0));
        let _ = p.to_latlon(x, y);
        let _ = p.to_latlon(b.f64(-2e4, 2e4), b.f64(-2e4, 2e4));
        let _ = p.rect_to_geog_azimuth(b.f64(-720.0, 720.0));
    }
});
