//! Building tables (`from_velocities` with both solvers, `homogeneous`)
//! and the table models' travel times and windows from fuzzed numbers.
#![no_main]

mod common;

use std::sync::Arc;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_octo::{Phase, Solver, Station, TableModel, TravelTimeTable, VelocityModel, Volume};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let nx = 1 + b.below(24);
    let nz = 1 + b.below(16);
    let delta = b.f64(0.01, 5.0);
    let n_cells = nz.saturating_sub(1) + b.below(2);
    let vp: Vec<f64> = (0..n_cells).map(|_| b.f64(0.5, 9.0)).collect();
    let vs: Vec<f64> = (0..n_cells).map(|_| b.f64(0.3, 5.0)).collect();
    let solver = if b.bool() {
        Solver::PodvinLecomte
    } else {
        Solver::FastMarching
    };
    let source = b.below(nz + 1);
    let table = if b.bool() {
        TravelTimeTable::from_velocities(&vp, &vs, delta, (nx, nz), source, solver)
    } else {
        TravelTimeTable::homogeneous(b.f64(0.5, 9.0), b.f64(0.3, 5.0), delta, nx, nz)
    };
    let Ok(table) = table else { return };
    assert!(table.p_times().iter().all(|t| t.is_finite() && *t >= 0.0));
    let mut model = TableModel::new(Arc::new(table), b.f64(0.0, 3.0));
    model.surface_p_velocity = b.f64(0.5, 9.0);
    model.datum = b.f64(-5.0, 5.0);
    let Ok(model) = VelocityModel::Table(model).checked(1) else {
        return;
    };
    let st = [Station {
        x: b.f64(-50.0, 50.0),
        y: b.f64(-50.0, 50.0),
        z: b.f64(-3.0, 3.0),
        p_residual: 0.0,
        s_residual: b.f64(-1.0, 1.0),
    }];
    if !(st[0].x.is_finite()
        && st[0].y.is_finite()
        && st[0].z.is_finite()
        && st[0].s_residual.is_finite())
    {
        return;
    }
    for _ in 0..8 {
        let v = Volume::new(
            b.f64(-80.0, 80.0),
            b.f64(-80.0, 80.0),
            b.f64(-5.0, 40.0),
            b.f64(-100.0, 100.0),
            b.f64(0.0, 50.0),
            b.f64(0.0, 50.0),
            b.f64(0.0, 20.0),
            b.f64(0.0, 30.0),
        );
        let phase = if b.bool() { Phase::P } else { Phase::S };
        let _ = model.travel_time(&v, phase, 0, &st);
        let _ = model.contains(&v, b.f64(-100.0, 100.0), phase, 0, &st);
    }
});
