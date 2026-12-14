#![no_main]
//! Station and delay readers, and the writers on what they read.

#[path = "common.rs"]
mod common;

use aseis_hypoinverse::formats::{read_delays, read_stations, write_delays, write_stations};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = Bytes(data).text();
    if let Ok(s) = read_stations(&text)
        && let Ok(out) = write_stations(&s)
    {
        assert_eq!(
            read_stations(&out)
                .expect("written stations read back")
                .len(),
            s.len()
        );
    }
    if let Ok(d) = read_delays(&text)
        && let Ok(out) = write_delays(&d)
    {
        assert_eq!(
            read_delays(&out).expect("written delays read back").len(),
            d.len()
        );
    }
});
