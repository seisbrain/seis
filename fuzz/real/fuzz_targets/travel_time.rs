//! Tables of fuzzed rows (`Table::new`) and travel times read from them
//! (`Model::time`): an error or a table, and finite or NaN times, never a
//! panic.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_real::{Model, Phase, Row, Table};
use std::sync::Arc;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let nx = 1 + b.below(12);
    let nz = 1 + b.below(8);
    let (x0, dx, dz) = (b.f64(0.0, 0.1), b.f64(0.0, 0.1), b.f64(0.0, 3.0));
    let jitter = b.bool();
    let mut rows = Vec::new();
    for iz in 0..nz {
        for ix in 0..nx {
            let mut v = || {
                if jitter {
                    b.f64(-1.0, 50.0)
                } else {
                    1.0 + ix as f64
                }
            };
            rows.push(Row {
                distance: x0 + dx * ix as f64,
                depth: dz * iz as f64,
                p_time: v(),
                s_time: v(),
                p_ray_parameter: v(),
                s_ray_parameter: v(),
                p_vertical_slowness: v(),
                s_vertical_slowness: v(),
            });
        }
    }
    if b.bool() && rows.len() > 1 {
        rows.swap(0, 1);
    }
    let g = if b.bool() {
        Some([
            b.f64(0.0, 2.0),
            b.f64(0.0, 30.0),
            b.f64(0.0, 0.1),
            b.f64(0.0, 3.0),
        ])
    } else {
        None
    };
    let Ok(t) = Table::new(rows, g, b.bool()) else {
        return;
    };
    let m = Model::Table(Arc::new(t));
    for _ in 0..8 {
        let phase = if b.bool() { Phase::P } else { Phase::S };
        let (d, z) = (b.f64(-1.0, 3.0), b.f64(-5.0, 40.0));
        let _ = m.time(phase, d, z, b.bool(), b.bool());
    }
});
