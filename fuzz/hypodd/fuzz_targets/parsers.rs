#![no_main]
//! Every file parser on arbitrary text, and the writers on what parses.

use aseis_hypodd::{control, io, output};
use libfuzzer_sys::fuzz_target;
use ndarray::Array1;

fuzz_target!(|data: &[u8]| {
    let Some((&which, rest)) = data.split_first() else {
        return;
    };
    let text = String::from_utf8_lossy(rest);
    let codes: Vec<String> = ["NCCAI", "NCCBW", "A", "STA1"].map(String::from).to_vec();
    let ids = Array1::from(vec![38542_i64, 38520, 1, 2, 3]);
    match which % 10 {
        0 => {
            if let Ok(s) = io::parse_stations(&text) {
                let _ = io::format_stations(&s.code, s.view());
            }
        }
        1 => {
            if let Ok(p) = io::parse_phase(&text, &codes) {
                let _ = io::format_phase(p.events.view(), p.picks.view(), &codes);
            }
        }
        2 => {
            if let Ok(e) = io::parse_events(&text) {
                let _ = io::format_events(e.view());
            }
        }
        3 => {
            if let Ok((d, _)) = io::parse_dt_ct(&text, ids.view(), &codes) {
                let _ = io::format_dt_ct(d.view(), ids.view(), &codes);
            }
        }
        4 => {
            if let Ok((d, _)) = io::parse_dt_cc(&text, ids.view(), &codes) {
                let _ = io::format_dt_cc(d.view(), ids.view(), &codes);
            }
        }
        5 => {
            if let Ok(c) = control::parse_ph2dt_inp(&text) {
                let _ = control::format_ph2dt_inp(&c);
            }
        }
        6 => {
            if let Ok(c) = control::parse_hypodd_inp(&text) {
                let again = control::format_hypodd_inp(&c);
                let _ = control::parse_hypodd_inp(&again);
            }
        }
        7 => {
            let _ = output::parse_reloc(&text);
        }
        8 => {
            let _ = output::parse_res(&text);
        }
        _ => {
            let _ = output::parse_sta(&text);
        }
    }
});
