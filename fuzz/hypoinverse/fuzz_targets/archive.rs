#![no_main]
//! Archive (phase) reader, and the writer on what it reads.

#[path = "common.rs"]
mod common;

use seis_hypoinverse::formats::{ArchiveEvent, read_archive, write_archive};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = Bytes(data).text();
    if let Ok(events) = read_archive(&text)
        && let Ok(out) = write_archive(&events)
    {
        let again = read_archive(&out).expect("a written archive reads back");
        let phases = |e: &[ArchiveEvent]| e.iter().map(|e| e.phases.len()).collect::<Vec<_>>();
        assert_eq!(phases(&again), phases(&events));
    }
});
