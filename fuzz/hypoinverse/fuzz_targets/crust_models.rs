#![no_main]
//! CRH and CRT readers, and the writers on what they read.

#[path = "common.rs"]
mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_hypoinverse::formats::{read_crh, read_crt, write_crh, write_crt};

fuzz_target!(|data: &[u8]| {
    let text = Bytes(data).text();
    if let Ok((name, m)) = read_crh(&text)
        && let Ok(out) = write_crh(&name, &m)
    {
        let (_, again) = read_crh(&out).expect("written CRH reads back");
        // Written to hundredths: layers whose velocities round together
        // merge, so compare the velocity at each original layer top.
        for (v, z) in m.velocity().iter().zip(m.top()) {
            let written: f64 = format!("{z:.2}").parse().unwrap();
            let k = again
                .top()
                .iter()
                .rposition(|t| *t <= written + 1e-6)
                .unwrap();
            assert!((again.velocity()[k] - v).abs() <= 0.0051, "{m:?} {again:?}");
        }
    }
    // Values read with more decimals than the format holds may not write.
    if let Ok(t) = read_crt(&text)
        && let Ok(out) = write_crt(&t)
    {
        let again = read_crt(&out).expect("written CRT reads back");
        assert_eq!(again.kt(), t.kt());
    }
});
