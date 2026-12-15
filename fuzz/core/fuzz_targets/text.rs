#![no_main]
//! Text decoding and line splitting of any bytes (`aseis_core::text`).

use std::borrow::Cow;

use aseis_core::text::{BOM, decode, lines, normalize_newlines};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = decode(data);
    assert!(!text.contains('\r'));
    assert!(matches!(normalize_newlines(&text), Cow::Borrowed(_)));
    // the lines of the decoded text are those of the raw (lossy) text
    let lossy = String::from_utf8_lossy(data.strip_prefix(BOM).unwrap_or(data));
    let raw: Vec<&str> = lines(&lossy).collect();
    let decoded: Vec<&str> = lines(&text).collect();
    assert_eq!(raw, decoded);
    // and those `split('\n')` finds, without an empty last one
    let mut split: Vec<&str> = text.split('\n').collect();
    if text.is_empty() || text.ends_with('\n') {
        split.pop();
    }
    assert_eq!(decoded, split);
    // valid UTF-8 without \r or a leading mark is returned as it is
    if let Ok(s) = std::str::from_utf8(data)
        && !s.contains('\r')
        && !data.starts_with(BOM)
    {
        assert!(matches!(decode(data), Cow::Borrowed(t) if t == s));
    }
});
