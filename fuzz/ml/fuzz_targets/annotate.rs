//! The annotate pipeline on messy streams with a stand-in network: an
//! error or annotations of the network's classes at the model's rate,
//! the same whether windows run in parallel or in batches.
#![no_main]

mod common;

use std::borrow::Cow;

use common::{Bytes, Fake};
use libfuzzer_sys::fuzz_target;
use seis_ml::annotate;
use seis_ml::stream::Trace;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let ids = b.ids();
    let n = 1 + b.below(8);
    let traces: Vec<(usize, i64, f64, i32, f64, Vec<f64>)> = (0..n)
        .map(|_| {
            // Now and then an id beyond the list, which annotate refuses.
            let beyond = usize::from(b.u8() == 0);
            let id = b.below(ids.len() + beyond);
            let dtype = [12, 11, 5, 7][b.below(4)];
            let calib = if b.u8() == 0 { 2.0 } else { 1.0 };
            (id, b.start(), b.rate(), dtype, calib, b.data(700))
        })
        .collect();
    let spec = b.spec();
    let params = b.params(spec.in_samples);
    let classes = 1 + b.below(3);
    let run = |parallel: bool| {
        let input: Vec<Trace<'_>> = traces
            .iter()
            .map(|(id, start, sr, dtype, calib, d)| Trace {
                id: *id,
                start: *start,
                sampling_rate: *sr,
                data: Cow::Borrowed(d),
                dtype: *dtype,
                calib: *calib,
                t_offset: 0.0,
            })
            .collect();
        let net = Fake {
            channels: spec.channels().max(1),
            samples: spec.in_samples,
            classes,
            parallel,
        };
        annotate(input, &ids, &spec, &params, &net)
    };
    let a = run(true);
    if let Ok(out) = &a {
        for x in &out.annotations {
            // Empty when blinding or NaN leaves nothing (SeisBench's trim).
            assert!(x.id < ids.len() && x.label < classes);
            assert_eq!(x.sampling_rate, spec.sampling_rate);
            assert!(x.data.iter().all(|v| v.is_nan() || (0.0..=1.0).contains(v)));
        }
    }
    let b = run(false);
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
});
