#![no_main]
//! Archive (phase) reader, and the writer on what it reads.

#[path = "common.rs"]
mod common;

use aseis_hypoinverse::formats::{read_archive, write_archive};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = Bytes(data).text();
    if let Ok(events) = read_archive(&text)
        && let Ok(out) = write_archive(&events)
    {
        let again = read_archive(&out).expect("a written archive reads back");
        assert_eq!(again.len(), events.len());
    }
});
