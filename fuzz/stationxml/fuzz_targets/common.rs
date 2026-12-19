//! Everything a read document offers, exercised.

use seis_stationxml::compile::{compilable, compile};
use seis_stationxml::index::Index;
use seis_stationxml::model::{Document, Place};
use seis_stationxml::write::Kept;
use seis_stationxml::{Part, fragment, read, write};

/// What a document holds, without the places of its parts and what is not
/// written (channels that were not read).
fn bare(doc: &Document) -> String {
    let (mut networks, mut stations, mut channels) =
        (doc.networks.clone(), doc.stations.clone(), doc.channels.clone());
    for n in &mut networks {
        (n.place, n.children) = (Place::default(), Vec::new());
    }
    for s in &mut stations {
        (s.place, s.children) = (Place::default(), Vec::new());
        s.child_channels.clear();
    }
    for c in &mut channels {
        c.place = Place::default();
    }
    format!("{networks:?}{stations:?}{channels:?}{:?}", doc.responses)
}

/// Read `bytes` sequentially and in parallel (the same result), then
/// write it and read that (the same networks, stations and channels),
/// resolve its dates, index it, look up every channel, build fragments
/// and compile the responses.
pub fn exercise(bytes: &[u8]) {
    let sequential = read(bytes, false);
    let parallel = read(bytes, true);
    // (Debug: NaN values compare unequal.)
    assert_eq!(format!("{sequential:?}"), format!("{parallel:?}"));
    let Ok((text, mut doc)) = sequential else {
        return;
    };
    let written = write(&text, &doc, None);
    let (again, copy) = read(written.as_bytes(), false).expect("a written document");
    assert_eq!(bare(&copy), bare(&doc));
    assert_eq!(write(&again, &copy, None), written);
    // Without every other channel, and every third station and network.
    let some = |len: usize, n: usize| (0..len).filter(|i| i % n != 1).collect::<Vec<_>>();
    let (networks, stations, channels) = (
        some(doc.networks.len(), 3),
        some(doc.stations.len(), 3),
        some(doc.channels.len(), 2),
    );
    let kept = Kept {
        networks: &networks,
        stations: &stations,
        channels: &channels,
    };
    let part = write(&text, &doc, Some(kept));
    read(part.as_bytes(), false).expect("a written part");
    let texts = doc.time_texts();
    let values: Vec<Option<i128>> = (0..texts.len())
        .map(|i| (i % 2 == 0).then_some(i as i128 * 1_000_000_007))
        .collect();
    doc.resolve_times(&values);
    let index = Index::new(&doc);
    for c in doc.channels.iter().take(64) {
        let s = &doc.stations[c.station];
        let id = format!(
            "{}.{}.{}.{}",
            doc.networks[s.network].code, s.code, c.location, c.code
        );
        let found = index.channels(&id).to_vec();
        for t in [0, i128::MIN, i128::MAX, 1_262_304_000_000_000_000] {
            for k in index.matches(&doc, &id, t) {
                assert!(found.contains(&k));
            }
        }
    }
    let text = text.as_bytes();
    let mut parts = vec![Part::Root];
    parts.extend((0..doc.networks.len().min(8)).map(Part::Network));
    parts.extend((0..doc.stations.len().min(8)).map(Part::Station));
    parts.extend((0..doc.channels.len().min(8)).map(Part::Channel));
    for p in parts {
        let f = fragment(text, &doc, p);
        assert!(f.starts_with(b"<"));
    }
    for r in doc.responses.iter().take(16) {
        if compilable(r) {
            for (a, b) in [(None, None), (Some(1), Some(1)), (Some(2), None), (Some(0), Some(-1))] {
                let c = compile(r, a, b);
                assert!(c.stages.len() <= r.stages.len());
            }
        }
    }
}
