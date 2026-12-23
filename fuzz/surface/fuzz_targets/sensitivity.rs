//! `sensitivity` (which does all that `dispersion` does) on random models,
//! periods and parameters: an error, or modes that are in order, slower
//! than the half-space and have finite velocities and derivatives.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_surface::{Model, sensitivity};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let [top, vp, vs, density] = b.model();
    let model = Model {
        top: &top,
        vp: &vp,
        vs: &vs,
        density: &density,
    };
    let periods: Vec<f64> = (0..b.below(3))
        .map(|_| 10f64.powf(b.f64(-1.5, 2.5)))
        .collect();
    let params = b.params();
    let Ok(out) = sensitivity(&model, &periods, &params) else {
        return;
    };
    let (c, u) = (
        &out.dispersion.phase_velocity,
        &out.dispersion.group_velocity,
    );
    assert_eq!(c.len(), params.n_modes * periods.len());
    let halfspace = vs[vs.len() - 1] * (1.0 + 1e-12);
    for (i, (c, u)) in c.iter().zip(u).enumerate() {
        let exists = !c.is_nan();
        assert_eq!(exists, u.is_finite(), "{c} {u}");
        assert!(!exists || (*c > 0.0 && (params.spherical || *c <= halfspace)));
        let n = top.len();
        for column in [&out.phase.vs, &out.phase.thickness, &out.group.density] {
            assert!(column[i * n..][..n].iter().all(|v| v.is_finite() == exists));
        }
    }
});
