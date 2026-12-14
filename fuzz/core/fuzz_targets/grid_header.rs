#![no_main]
//! Grid header text and grid buffers: parse, format, projection, decode.

use aseis_core::grid::buf::{decode, encode};
use aseis_core::grid::{FloatType, GridHeader};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let split = data.iter().position(|&b| b == 0xff).unwrap_or(data.len());
    let (head, buf) = data.split_at(split);
    let Ok(text) = std::str::from_utf8(head) else {
        return;
    };
    let Ok(h) = GridHeader::parse(text) else {
        return;
    };
    let _ = h.projection();
    let _ = h.buffer_bytes();
    let again = GridHeader::parse(&h.format()).expect("formatted header parses");
    assert_eq!(
        again.format(),
        GridHeader::parse(&again.format()).unwrap().format()
    );
    if let Ok(g) = decode(buf, h.geometry.shape, h.float_type) {
        let bytes = encode(&g.view(), h.float_type);
        let n = h.geometry.shape.iter().product::<usize>() * h.float_type.size();
        assert_eq!(bytes.len(), n);
        let _ = decode(&bytes, h.geometry.shape, FloatType::Float);
    }
});
