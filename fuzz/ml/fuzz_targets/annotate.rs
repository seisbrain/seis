//! The annotate pipeline on messy streams with a stand-in network: an
//! error or annotations of the network's classes at the model's rate,
//! the same whether windows run in parallel or in batches.
#![no_main]

mod common;

use std::borrow::Cow;

use common::{Bytes, Fake};
use libfuzzer_sys::fuzz_target;
use seis_ml::annotate;
use seis_ml::classify::{Kind, Rule};
use seis_ml::group::Span;
use seis_ml::pieces::{Picker, shares};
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
    let size = b.u8();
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
            })
            .collect();
        let net = Fake {
            channels: spec.channels().max(1),
            samples: spec.in_samples,
            classes,
            parallel,
        };
        annotate(input, &ids, &[], &spec, &params, &net)
    };
    let a = run(true);
    if let Ok(out) = &a {
        for x in &out.annotations {
            // Empty when blinding or NaN leaves nothing (SeisBench's trim).
            assert!(x.id < ids.len() && x.label < classes);
            assert_eq!(x.sampling_rate, spec.sampling_rate);
            assert!(x.data.iter().all(|v| v.is_nan() || (0.0..=1.0).contains(v)));
        }
        // One instrument of a station at a time.
        for x in &out.annotations {
            for y in &out.annotations {
                let (a, b) = (&ids[x.id], &ids[y.id]);
                if x.label != y.label || a.site() != b.site() || a.instrument() == b.instrument() {
                    continue;
                }
                let before = (x.start, x.data.len()) <= (y.start, y.data.len());
                let since = (i128::from(y.start) - i128::from(x.start)) as f64 / 1e9;
                let last = (x.data.len() as f64 - 1.0) / spec.sampling_rate;
                let near = 2e-6 + 2e-3 / spec.sampling_rate;
                assert!(!before || y.data.is_empty() || since > last - near);
            }
        }
    }
    let b = run(false);
    assert_eq!(format!("{a:?}"), format!("{b:?}"));

    // The picks in pieces of any size: those of the whole where no filter or
    // rate is involved.
    let rules: Vec<Rule> = (0..classes)
        .map(|label| Rule {
            label,
            threshold: 0.4,
            kind: Kind::Pick,
        })
        .collect();
    let net = Fake {
        channels: spec.channels().max(1),
        samples: spec.in_samples,
        classes,
        parallel: true,
    };
    let spans: Vec<Span> = (traces.iter())
        .map(|(id, start, sampling_rate, .., d)| Span {
            id: *id,
            start: *start,
            sampling_rate: *sampling_rate,
            npts: d.len(),
            t_offset: 0.0,
        })
        .collect();
    let dtypes: Vec<i32> = traces.iter().map(|t| t.3).collect();
    for s in shares(&spans, &dtypes, &ids, &[], &spec, &params).unwrap_or_default() {
        assert!(s.alone.is_nan() || s.chosen <= s.alone + 1e-6);
        assert!(s.read || s.chosen == 0.0);
    }
    let find = |longest: usize| -> seis_ml::Result<Vec<(usize, i64, i64, i64, u32)>> {
        let spans = spans.clone();
        let mut picker = Picker::new(
            spans,
            &dtypes,
            &ids,
            &[],
            &spec,
            &params,
            &rules,
            &net,
            longest,
        )?;
        while let Some(reads) = picker.next()? {
            let samples = (reads.iter())
                .map(|r| Cow::Borrowed(&traces[r.trace].5[r.first..r.first + r.count]))
                .collect();
            picker.give(samples)?;
        }
        let mut out: Vec<_> = (picker.finish().0.iter())
            .map(|f| (f.rule, f.start, f.end, f.peak, f.peak_value.to_bits()))
            .collect();
        out.sort_unstable();
        Ok(out)
    };
    let whole = find(usize::MAX);
    let pieces = find(1 + usize::from(size));
    let plain = spec.filter.is_none() && traces.iter().all(|t| t.2 == spec.sampling_rate);
    if let (true, Ok(whole), Ok(pieces)) = (plain, whole, pieces) {
        assert_eq!(whole, pieces);
    }
});
