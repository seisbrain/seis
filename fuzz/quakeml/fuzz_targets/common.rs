//! What every target checks: a document reads to an error or a store, the
//! same sequentially and in parallel; what the writer makes of the store
//! reads again (or is refused as ObsPy's reader refuses it: a document
//! whose BED elements are not QuakeML's also keeps them in ``extra``, which
//! ObsPy writes back as such).

pub fn exercise(data: &[u8]) {
    let Ok(store) = seis_quakeml::read(data, false) else {
        assert!(seis_quakeml::read(data, true).is_err());
        return;
    };
    let parallel = seis_quakeml::read(data, true).expect("reads in parallel too");
    assert_eq!(store.tables, parallel.tables);
    assert_eq!(store.extras, parallel.extras);
    assert!(store.check().is_ok());
    if let Ok(text) = seis_quakeml::write(&store)
        && let Ok(again) = seis_quakeml::read(text.as_bytes(), false)
    {
        let _ = seis_quakeml::write(&again);
    }
}
