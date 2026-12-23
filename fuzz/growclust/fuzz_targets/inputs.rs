//! Input file parsers: event lists (formats 0-3), station lists (0-2),
//! cross-correlation data and velocity models. Whatever parses and
//! formats must parse again and format to the same text. The streaming
//! dt.cc reader must agree with parsing then resolving.

#![no_main]

use libfuzzer_sys::fuzz_target;
use seis_growclust::io::{
    EventList, StationList, format_event_list, format_station_list, format_velocity_model,
    format_xcor, parse_event_list, parse_station_list, parse_velocity_model, parse_xcor, read_xcor,
};

fuzz_target!(|data: &[u8]| {
    let Some((&kind, rest)) = data.split_first() else {
        return;
    };
    // (a file's leading byte order mark is dropped before its text is parsed)
    let text = String::from_utf8_lossy(rest.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(rest));
    match kind % 4 {
        0 => {
            let fmt = i64::from(kind / 4 % 5) - 1;
            if let Ok(ev) = parse_event_list(&text, fmt, "fuzz") {
                let _ = ev.index();
                if let Ok(out) = format_event_list(&ev, fmt) {
                    let again = parse_event_list(&out, fmt, "fuzz").expect("reparse events");
                    assert_eq!(format_event_list(&again, fmt).unwrap(), out);
                }
            }
        }
        1 => {
            let fmt = i64::from(kind / 4 % 4) - 1;
            if let Ok(st) = parse_station_list(&text, fmt, "fuzz") {
                let _ = st.index();
                if let Ok(out) = format_station_list(&st, fmt) {
                    let again = parse_station_list(&out, fmt, "fuzz").expect("reparse stations");
                    assert_eq!(format_station_list(&again, fmt).unwrap(), out);
                }
            }
        }
        2 => {
            // Events 1-3 (3 twice when `kind` says so) and stations A, B.
            let ids = if kind & 4 == 0 {
                vec![1, 2, 3]
            } else {
                vec![1, 3, 3]
            };
            let events = EventList {
                time: vec![0.0; 3],
                lat: vec![0.0; 3],
                lon: vec![0.0; 3],
                depth: vec![0.0; 3],
                mag: vec![0.0; 3],
                id: ids,
            };
            let stations = StationList {
                name: vec!["A".into(), "B".into()],
                lat: vec![0.0; 2],
                lon: vec![0.0; 2],
                elev: vec![0.0; 2],
            };
            let streamed = read_xcor(rest, "fuzz", &events, &stations);
            let resolved = parse_xcor(&text, "fuzz").and_then(|x| x.resolve(&events, &stations));
            assert_eq!(format!("{streamed:?}"), format!("{resolved:?}"));
            if let Ok(x) = parse_xcor(&text, "fuzz") {
                let out = format_xcor(&x);
                let again = parse_xcor(&out, "fuzz").expect("reparse xcor");
                assert_eq!(format_xcor(&again), out);
            }
        }
        _ => {
            if let Ok(m) = parse_velocity_model(&text, "fuzz") {
                let out = format_velocity_model(&m);
                let again = parse_velocity_model(&out, "fuzz").expect("reparse model");
                assert_eq!(format_velocity_model(&again), out);
            }
        }
    }
});
