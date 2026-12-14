#![no_main]
//! Takeoff table construction from arbitrary models and grids, and lookups.

#[path = "common.rs"]
mod common;

use aseis_hash::{TableGrid, TakeoffTable};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(8);
    let mut depth = b.floats(n, 0.0, 60.0);
    if b.u8() < 200 {
        depth.as_slice_mut().unwrap().sort_by(f64::total_cmp);
        // Any surface depth (above or below sea level).
        let top = b.f64(-5.0, 5.0);
        if let Some(d) = depth.first_mut() {
            *d = top.min(*d);
        }
    }
    let m = if b.u8() < 240 { n } else { b.below(8) };
    let velocity = b.floats(m, 0.5, 9.0);
    // Small grids (at most about 40 x 40 nodes and 300 rays) keep each run
    // fast; the size limits themselves are unit-tested.
    let grid = TableGrid {
        // Mostly from the model's surface down, sometimes above it.
        depth_min: match depth.first() {
            Some(&top) if b.u8() < 230 => top + b.f64(0.0, 10.0),
            _ => b.f64(-5.0, 10.0),
        },
        depth_max: b.f64(0.0, 60.0),
        depth_step: b.f64(1.5, 20.0),
        distance_min: b.f64(-5.0, 10.0),
        distance_max: b.f64(0.0, 120.0),
        distance_step: b.f64(3.0, 30.0),
        n_rays: b.below(300),
    };
    let tiny = |min: f64, max: f64, step: f64| (max - min) / step < 60.0;
    if !(tiny(grid.depth_min, grid.depth_max, grid.depth_step)
        && tiny(grid.distance_min, grid.distance_max, grid.distance_step))
    {
        return;
    }
    let Ok(table) = TakeoffTable::new(depth.view(), velocity.view(), &grid) else {
        return;
    };
    assert_eq!(
        table.angles().dim(),
        (table.distances().len(), table.depths().len())
    );
    for _ in 0..8 {
        let (x, z) = (b.f64(-10.0, 2000.0), b.f64(-10.0, 70.0));
        if let Some((a, _)) = table.takeoff(x, z) {
            assert!(a.is_finite() && a < 999.0);
        }
    }
});
