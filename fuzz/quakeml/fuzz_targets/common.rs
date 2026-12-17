//! What every target checks: a document reads to an error or a store, the
//! same sequentially and in parallel; the writer writes every store read,
//! and what it writes reads again and writes the same.

pub fn exercise(data: &[u8]) {
    let Ok(store) = seis_quakeml::read(data, false) else {
        assert!(seis_quakeml::read(data, true).is_err());
        return;
    };
    let parallel = seis_quakeml::read(data, true).expect("reads in parallel too");
    assert_eq!(store, parallel);
    assert!(store.check().is_ok());
    let text = seis_quakeml::write(&store).expect("a store read writes");
    let again = seis_quakeml::read(text.as_bytes(), false).expect("written text reads");
    assert_eq!(seis_quakeml::write(&again).expect("writes again"), text);
}
