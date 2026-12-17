//! Synthesis from fuzzed node sets, sources, pairs and groups: an error,
//! or outputs with three equal-length components.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::{Array1, Array2, Array3};
use seis_greens::synth::{
    Corner, Group, NodeSet, Pair, Quantity, Radiator, Source, Term, synthesize,
};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let nsets = b.below(3);
    let mut owned = Vec::new();
    for _ in 0..nsets {
        let (n, nc, nt) = (b.below(3) + 1, b.below(4) + 1, b.below(60));
        let values: Vec<f32> = (0..n * nc * nt).map(|_| b.f64(-1.0, 1.0) as f32).collect();
        let statics: Vec<f32> = (0..n * nc).map(|_| b.f64(-1.0, 1.0) as f32).collect();
        let t0 = Array1::from(b.vec(n, -1.0, 5.0));
        let slots: Vec<usize> = (0..nc).map(|_| b.below(16)).collect();
        let dt = [0.01, 0.02, 0.04, b.f64(1e-3, 0.1)][b.below(4)];
        owned.push((
            Array3::from_shape_vec((n, nc, nt), values).unwrap(),
            t0,
            Array2::from_shape_vec((n, nc), statics).unwrap(),
            slots,
            dt,
        ));
    }
    let sets: Vec<NodeSet<'_>> = owned
        .iter()
        .map(|(d, t0, s, slots, dt)| NodeSet {
            data: d.view(),
            t0: t0.view(),
            statics: s.view(),
            slots: slots.clone(),
            dt: *dt,
        })
        .collect();
    let sources: Vec<Source> = (0..b.below(3))
        .map(|_| Source {
            terms: (0..b.below(3))
                .map(|_| {
                    let radiator = if b.bool() {
                        Radiator::Moment(std::array::from_fn(|_| b.f64(-1.0, 1.0)))
                    } else {
                        Radiator::Force(std::array::from_fn(|_| b.f64(-1.0, 1.0)))
                    };
                    let k = b.below(5);
                    Term {
                        radiator,
                        weights: b.vec(k, -1.0, 1.0),
                    }
                })
                .collect(),
        })
        .collect();
    let pairs: Vec<Pair> = (0..b.below(4))
        .map(|_| Pair {
            source: b.below(4),
            origin: b.f64(-2.0, 2.0),
            azimuth: b.f64(-360.0, 720.0),
            back_azimuth: b.f64(-360.0, 720.0),
            corners: (0..b.below(4))
                .map(|_| Corner {
                    set: b.below(3),
                    node: b.below(4),
                    weight: b.f64(-0.5, 1.5),
                })
                .collect(),
        })
        .collect();
    let groups: Vec<Group> = (0..b.below(3))
        .map(|_| Group {
            pairs: (0..b.below(3)).map(|_| b.below(5)).collect(),
            rotate: if b.bool() {
                Some(b.f64(-360.0, 720.0))
            } else {
                None
            },
            start: if b.bool() {
                Some(b.f64(-2.0, 2.0))
            } else {
                None
            },
        })
        .collect();
    let dt = [0.01, 0.02, 0.03, b.f64(1e-3, 0.1)][b.below(4)];
    let quantity = [
        Quantity::Displacement,
        Quantity::Velocity,
        Quantity::Acceleration,
    ][b.below(3)];
    let n = if b.bool() { Some(b.below(300)) } else { None };
    if let Ok(out) = synthesize(&sets, &sources, &pairs, &groups, dt, quantity, n) {
        assert_eq!(out.len(), groups.len());
        for o in &out {
            assert!(o.data[0].len() == o.data[1].len() && o.data[1].len() == o.data[2].len());
        }
    }
});
