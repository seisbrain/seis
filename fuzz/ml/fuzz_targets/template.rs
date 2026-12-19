//! Templates: decoding, slots and filling with weights of any names,
//! shapes and values give an error or a network; arbitrary bytes are
//! refused, not misread, by the template code and by tract's loader.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array3;
use seis_ml::template::{TEMPLATES, Weight, check_supported, fill, slots};
use seis_ml::{Network, TractNetwork};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    if b.u8() % 8 == 0 {
        let raw = b.0;
        let _ = slots(raw);
        let _ = check_supported(raw);
        let _ = fill(raw, &[]);
        let _ = TractNetwork::from_onnx(raw); // tract's loader: an error, never a panic
        return;
    }
    let (name, t) = TEMPLATES[b.below(TEMPLATES.len())];
    let mut s = slots(t).unwrap();
    // Change a few names and shapes, drop or duplicate one.
    for _ in 0..b.below(3) {
        let i = b.below(s.len());
        match b.u8() % 4 {
            0 => s[i].0.push('x'),
            1 => s[i].1.push(1),
            2 => {
                s.remove(i);
            }
            _ => s.push(s[i].clone()),
        }
    }
    let fill_value = b.f64(-1.0, 1.0) as f32;
    let values: Vec<Vec<f32>> = s
        .iter()
        .map(|(_, shape)| vec![fill_value; shape.iter().product()])
        .collect();
    let weights: Vec<Weight<'_>> = s
        .iter()
        .zip(&values)
        .map(|((n, shape), v)| Weight {
            name: n,
            shape,
            values: v,
        })
        .collect();
    let Ok(bytes) = fill(t, &weights) else {
        return;
    };
    // Running the network is slow: now and then.
    if name != "phasenet" || b.u8() % 4 != 0 {
        return;
    }
    let net = TractNetwork::from_onnx(&bytes).unwrap();
    let y = net
        .run(Array3::from_elem((1, net.channels(), net.samples()), 0.5).view())
        .unwrap();
    assert_eq!(y.dim(), (1, net.classes(), net.samples()));
});
