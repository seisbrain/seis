//! The channels of a SEED id.

use std::collections::HashMap;

use crate::model::Document;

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
            let id = doc.seed_id(c);
            if id.matches('.').count() == 3 {
                by_id.entry(id).or_default().push(i);
            }
        }
        Self { by_id }
    }

    /// The channels with the SEED id `id`, in document order.
    #[must_use]
    pub fn channels(&self, id: &str) -> &[usize] {
        self.by_id.get(id).map_or(&[], Vec::as_slice)
    }
}
