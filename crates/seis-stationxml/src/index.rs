//! Channel lookup by SEED id and time, as ObsPy's ``Inventory.get_response``
//! matches channels.

use std::collections::HashMap;

use crate::model::Document;
use crate::time::round_micros;

/// The channels of a document by SEED id (``NET.STA.LOC.CHA``).
#[derive(Debug, Clone, Default)]
pub struct Index {
    by_id: HashMap<String, Vec<usize>>,
}

impl Index {
    /// The index of `doc`'s channels. Channels whose codes contain a ``.``
    /// are left out: no SEED id splits into them.
    #[must_use]
    pub fn new(doc: &Document) -> Self {
        let mut by_id: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, c) in doc.channels.iter().enumerate() {
            let s = &doc.stations[c.station];
            let n = &doc.networks[s.network];
            let codes = [&n.code, &s.code, &c.location, &c.code];
            if codes.iter().any(|x| x.contains('.')) {
                continue;
            }
            let id = format!("{}.{}.{}.{}", n.code, s.code, c.location, c.code);
            by_id.entry(id).or_default().push(i);
        }
        Self { by_id }
    }

    /// The channels with the SEED id `id`, in document order.
    #[must_use]
    pub fn channels(&self, id: &str) -> &[usize] {
        self.by_id.get(id).map_or(&[], Vec::as_slice)
    }

    /// The channels with id `id` and a response whose epoch contains `t`
    /// (nanoseconds), in document order: ObsPy's rule (``start <= t <=
    /// end``, open ends) with ``UTCDateTime``'s comparison at its default
    /// precision (microseconds, halves to even).
    pub fn matches<'a>(
        &'a self,
        doc: &'a Document,
        id: &str,
        t: i128,
    ) -> impl Iterator<Item = usize> + 'a {
        let t = round_micros(t);
        self.channels(id).iter().copied().filter(move |&i| {
            let c = &doc.channels[i];
            c.response.is_some()
                && c.start.ns().is_none_or(|s| round_micros(s) <= t)
                && c.end.ns().is_none_or(|e| round_micros(e) >= t)
        })
    }
}
