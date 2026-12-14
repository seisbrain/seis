//! Control file and `&growclust_params` namelist parsers.

#![no_main]

use aseis_growclust::Config;
use aseis_growclust::io::{
    apply_namelist, format_control_file, format_namelist, parse_control_file,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&kind, rest)) = data.split_first() else {
        return;
    };
    let text = String::from_utf8_lossy(rest);
    if kind % 2 == 0 {
        if let Ok(c) = parse_control_file(&text, "fuzz") {
            let out = format_control_file(&c);
            let again = parse_control_file(&out, "fuzz").expect("reparse control file");
            assert_eq!(format_control_file(&again), out);
        }
    } else {
        let mut config = Config::default();
        if apply_namelist(&text, &mut config, "fuzz").is_ok() {
            let out = format_namelist(&config);
            let mut again = Config::default();
            apply_namelist(&out, &mut again, "fuzz").expect("reparse namelist");
            assert_eq!(format_namelist(&again), out);
        }
    }
});
