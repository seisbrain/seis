//! A catalog as columns: one table per class of [`crate::schema`], one
//! row per object, children linked by row index. The reader fills it; the
//! writer writes it; the Python bindings build ObsPy objects or event tables
//! from it and fill it from them.

use std::sync::Arc;

use crate::schema::{Cls, Kind, N_CLASSES, Num};

/// A value of a numeric or time column.
#[derive(Debug, Clone, PartialEq)]
pub enum Cell<T> {
    /// None.
    None,
    /// The value.
    Val(T),
    /// Text that the reader leaves to Python to convert (a form it does not
    /// decide exactly as Python, or one Python refuses, with the warning or
    /// error ObsPy gives).
    Text(String),
}

impl<T> Cell<T> {
    /// Whether this is not None.
    pub fn is_some(&self) -> bool {
        !matches!(self, Cell::None)
    }
}

/// A time: integer nanoseconds since 1970 and ObsPy's ``precision`` (the
/// decimals its ``str()`` writes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Time {
    pub ns: i128,
    pub precision: u8,
}

/// ``UTCDateTime``'s default precision.
pub const DEFAULT_PRECISION: u8 = 6;

/// One column of a table.
#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    /// Text, enumerations and resource ids.
    Text(Vec<Option<String>>),
    Float(Vec<Cell<f64>>),
    Int(Vec<Cell<i64>>),
    Time(Vec<Cell<Time>>),
    Bool(Vec<Option<bool>>),
    /// One child object: its row in the child class's table.
    Child(Vec<Option<u32>>),
    /// A list of child objects: the first row and the number of rows in the
    /// child class's table.
    List(Vec<(u32, u32)>),
}

impl Column {
    fn push_none(&mut self) {
        match self {
            Column::Text(v) => v.push(None),
            Column::Float(v) => v.push(Cell::None),
            Column::Int(v) => v.push(Cell::None),
            Column::Time(v) => v.push(Cell::None),
            Column::Bool(v) => v.push(None),
            Column::Child(v) => v.push(None),
            Column::List(v) => v.push((0, 0)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Column::Text(v) => v.len(),
            Column::Float(v) => v.len(),
            Column::Int(v) => v.len(),
            Column::Time(v) => v.len(),
            Column::Bool(v) => v.len(),
            Column::Child(v) => v.len(),
            Column::List(v) => v.len(),
        }
    }
}

/// What a column holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColKind {
    Text,
    Float,
    Int,
    Time,
    Bool,
    Child(Cls),
    List(Cls),
}

/// The name and kind of a column, and the field it belongs to.
#[derive(Debug, Clone)]
pub struct ColSpec {
    /// ObsPy's attribute name.
    pub name: String,
    pub kind: ColKind,
    /// The index of its field in the class's `fields`.
    pub field: usize,
}

/// The columns of the table of `cls`, in order.
#[must_use]
pub fn columns(cls: Cls) -> Vec<ColSpec> {
    let mut out = Vec::new();
    for (i, f) in cls.def().fields.iter().enumerate() {
        let num = |n: Num| match n {
            Num::Float => ColKind::Float,
            Num::Int => ColKind::Int,
            Num::Time => ColKind::Time,
        };
        let kind = match f.kind {
            Kind::Text
            | Kind::TextOrEmpty
            | Kind::Rid
            | Kind::RidOrEmpty
            | Kind::Enum(_)
            | Kind::EventType
            | Kind::PublicId
            | Kind::CommentId
            | Kind::CodeAttr { .. }
            | Kind::OwnText => ColKind::Text,
            Kind::Number(n) => num(n),
            Kind::SetterFloat => ColKind::Float,
            Kind::PreferredPlane => ColKind::Int,
            Kind::Bool => ColKind::Bool,
            Kind::Value(n) => {
                out.push(ColSpec {
                    name: f.attr.to_owned(),
                    kind: num(n),
                    field: i,
                });
                let errors = if n == Num::Int {
                    Cls::IntError
                } else {
                    Cls::Error
                };
                ColKind::Child(errors)
            }
            Kind::Child(c, _) => ColKind::Child(c),
            Kind::WaveformId => ColKind::Child(Cls::WaveformStreamId),
            Kind::List(c) => ColKind::List(c),
            Kind::WaveformIds => ColKind::List(Cls::WaveformStreamId),
        };
        let name = if matches!(f.kind, Kind::Value(_)) {
            format!("{}_errors", f.attr)
        } else {
            f.attr.to_owned()
        };
        out.push(ColSpec {
            name,
            kind,
            field: i,
        });
    }
    out
}

fn empty_column(kind: ColKind) -> Column {
    match kind {
        ColKind::Text => Column::Text(Vec::new()),
        ColKind::Float => Column::Float(Vec::new()),
        ColKind::Int => Column::Int(Vec::new()),
        ColKind::Time => Column::Time(Vec::new()),
        ColKind::Bool => Column::Bool(Vec::new()),
        ColKind::Child(_) => Column::Child(Vec::new()),
        ColKind::List(_) => Column::List(Vec::new()),
    }
}

/// The objects of one class.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub rows: usize,
    pub columns: Vec<Column>,
    /// The object's ``extra``: a range of [`Store::extras`] (`None`: the
    /// object has no ``extra``).
    pub extra: Vec<Option<(u32, u32)>>,
}

/// The value of an ``extra`` item.
#[derive(Debug, Clone, PartialEq)]
pub enum ExtraValue {
    /// The element's text (``None`` for an empty element), or the
    /// attribute's value.
    Text(Option<String>),
    /// The items of an element with child elements: a range of
    /// [`Store::extras`].
    Nested(u32, u32),
}

/// One item of an ``extra``: ``extra[name] = {"value": ..., "namespace":
/// ..., ["attrib": {...}], ["type": "attribute"]}``.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtraItem {
    pub name: String,
    /// (Shared by the items of one namespace: a long namespace is held once.)
    pub namespace: Arc<str>,
    /// An attribute (``"type": "attribute"``), else an element.
    pub attribute: bool,
    pub value: ExtraValue,
    /// The element's attributes (keys ``{namespace}name`` or ``name``);
    /// `None`: no ``attrib`` key.
    pub attrib: Option<Vec<(String, String)>>,
}

/// A warning ObsPy's reader gives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Warning {
    /// A value that is not one of an enumeration's: ``attr`` is left None.
    Enum {
        attr: &'static str,
        value: String,
        enumeration: &'static str,
    },
    /// An event type that is not QuakeML's: the event is left out.
    EventType { value: String },
    /// Text in a number or time column ([`Cell::Text`]) that the caller
    /// converts here, in document order among the warnings (its conversion
    /// may warn or raise, as ObsPy's does).
    Deferred { cls: Cls, column: usize, row: u32 },
}

/// A catalog in columns.
#[derive(Debug, Clone, PartialEq)]
pub struct Store {
    /// One table per class, indexed by [`Cls::index`].
    pub tables: Vec<Table>,
    pub extras: Vec<ExtraItem>,
    /// The namespace declarations of the root (prefix, ``""`` for the
    /// default namespace; URI), in order.
    pub nsmap: Vec<(String, String)>,
    pub warnings: Vec<Warning>,
}

impl Default for Store {
    fn default() -> Self {
        Self::new()
    }
}

impl Store {
    /// An empty store.
    #[must_use]
    pub fn new() -> Self {
        let tables = Cls::ALL
            .iter()
            .map(|&c| Table {
                rows: 0,
                columns: columns(c).iter().map(|s| empty_column(s.kind)).collect(),
                extra: Vec::new(),
            })
            .collect();
        Self {
            tables,
            extras: Vec::new(),
            nsmap: Vec::new(),
            warnings: Vec::new(),
        }
    }

    /// The table of `cls`.
    #[must_use]
    pub fn table(&self, cls: Cls) -> &Table {
        &self.tables[cls.index()]
    }

    /// The table of `cls`, to change.
    pub fn table_mut(&mut self, cls: Cls) -> &mut Table {
        &mut self.tables[cls.index()]
    }

    /// A new object of `cls`, every field None; its row.
    pub fn push(&mut self, cls: Cls) -> u32 {
        let t = &mut self.tables[cls.index()];
        for c in &mut t.columns {
            c.push_none();
        }
        t.extra.push(None);
        t.rows += 1;
        u32::try_from(t.rows - 1).expect("fewer than 2^32 objects of a class")
    }

    /// Check that every column has a value per row and every link is in
    /// range and links its object or ``extra`` item alone: a tree, which
    /// the writer writes in time linear in its size (for stores made from
    /// Python).
    pub fn check(&self) -> Result<(), String> {
        self.check_ranges()?;
        // (Each object and item linked at most once.)
        let mut linked: Vec<Vec<bool>> = Cls::ALL
            .iter()
            .map(|&c| vec![false; self.table(c).rows])
            .collect();
        let mut items = vec![false; self.extras.len()];
        let claim = |used: &mut [bool], s: usize, l: usize| {
            used[s..s + l]
                .iter_mut()
                .all(|u| !std::mem::replace(u, true))
        };
        for &cls in &Cls::ALL {
            let t = self.table(cls);
            for (c, spec) in t.columns.iter().zip(&columns(cls)) {
                let ok = match (c, spec.kind) {
                    (Column::Child(v), ColKind::Child(child)) => v
                        .iter()
                        .flatten()
                        .all(|&i| claim(&mut linked[child.index()], i as usize, 1)),
                    (Column::List(v), ColKind::List(child)) => v
                        .iter()
                        .all(|&(s, l)| claim(&mut linked[child.index()], s as usize, l as usize)),
                    _ => true,
                };
                if !ok {
                    return Err(format!(
                        "{}.{}: an object linked twice",
                        cls.def().name,
                        spec.name
                    ));
                }
            }
            if !t
                .extra
                .iter()
                .flatten()
                .all(|&(s, l)| claim(&mut items, s as usize, l as usize))
            {
                return Err(format!("{}: extra items linked twice", cls.def().name));
            }
        }
        for item in &self.extras {
            if let ExtraValue::Nested(s, l) = item.value
                && !claim(&mut items, s as usize, l as usize)
            {
                return Err("extra: nested items linked twice".to_owned());
            }
        }
        Ok(())
    }

    fn check_ranges(&self) -> Result<(), String> {
        for &cls in &Cls::ALL {
            let t = self.table(cls);
            let specs = columns(cls);
            if t.columns.len() != specs.len() || t.extra.len() != t.rows {
                return Err(format!("{}: wrong number of columns", cls.def().name));
            }
            for (c, spec) in t.columns.iter().zip(&specs) {
                if c.len() != t.rows {
                    return Err(format!(
                        "{}.{}: {} values for {} objects",
                        cls.def().name,
                        spec.name,
                        c.len(),
                        t.rows
                    ));
                }
                let bad = |n: usize| {
                    format!("{}.{}: a link out of range", cls.def().name, spec.name)
                        + &format!(" ({n} objects)")
                };
                match (c, spec.kind) {
                    (Column::Child(v), ColKind::Child(child)) => {
                        let n = self.table(child).rows;
                        if v.iter().flatten().any(|&i| i as usize >= n) {
                            return Err(bad(n));
                        }
                    }
                    (Column::List(v), ColKind::List(child)) => {
                        let n = self.table(child).rows;
                        if v.iter()
                            .any(|&(s, l)| (s as usize).saturating_add(l as usize) > n)
                        {
                            return Err(bad(n));
                        }
                    }
                    _ => {}
                }
            }
            let n = self.extras.len();
            if t.extra
                .iter()
                .flatten()
                .any(|&(s, l)| (s as usize).saturating_add(l as usize) > n)
            {
                return Err(format!("{}: extra out of range", cls.def().name));
            }
        }
        let n = self.extras.len();
        for item in &self.extras {
            if let ExtraValue::Nested(s, l) = item.value
                && (s as usize).saturating_add(l as usize) > n
            {
                return Err("extra: nested items out of range".to_owned());
            }
        }
        Ok(())
    }

    /// Append the objects of `other`, its links moved to the rows they take
    /// here; returns the row of `other`'s first object of each class.
    pub fn append(&mut self, other: Store) -> [u32; N_CLASSES] {
        let mut offsets = [0u32; N_CLASSES];
        for (i, t) in self.tables.iter().enumerate() {
            offsets[i] = u32::try_from(t.rows).expect("fewer than 2^32 objects");
        }
        let extra_offset = u32::try_from(self.extras.len()).expect("fewer than 2^32 items");
        for (i, (mine, theirs)) in self.tables.iter_mut().zip(other.tables).enumerate() {
            let specs = columns(Cls::ALL[i]);
            for ((a, b), spec) in mine.columns.iter_mut().zip(theirs.columns).zip(&specs) {
                match (a, b, spec.kind) {
                    (Column::Text(a), Column::Text(b), _) => a.extend(b),
                    (Column::Float(a), Column::Float(b), _) => a.extend(b),
                    (Column::Int(a), Column::Int(b), _) => a.extend(b),
                    (Column::Time(a), Column::Time(b), _) => a.extend(b),
                    (Column::Bool(a), Column::Bool(b), _) => a.extend(b),
                    (Column::Child(a), Column::Child(b), ColKind::Child(c)) => {
                        let o = offsets[c.index()];
                        a.extend(b.into_iter().map(|x| x.map(|x| x + o)));
                    }
                    (Column::List(a), Column::List(b), ColKind::List(c)) => {
                        let o = offsets[c.index()];
                        a.extend(b.into_iter().map(|(s, l)| (s + o, l)));
                    }
                    _ => unreachable!("tables of one schema"),
                }
            }
            mine.extra.extend(
                theirs
                    .extra
                    .into_iter()
                    .map(|x| x.map(|(s, l)| (s + extra_offset, l))),
            );
            mine.rows += theirs.rows;
        }
        self.extras.extend(other.extras.into_iter().map(|mut item| {
            if let ExtraValue::Nested(s, l) = item.value {
                item.value = ExtraValue::Nested(s + extra_offset, l);
            }
            item
        }));
        self.warnings
            .extend(other.warnings.into_iter().map(|w| match w {
                Warning::Deferred { cls, column, row } => Warning::Deferred {
                    cls,
                    column,
                    row: row + offsets[cls.index()],
                },
                w => w,
            }));
        offsets
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_moves_links() {
        let mut a = Store::new();
        let e = a.push(Cls::Event);
        let p = a.push(Cls::Pick);
        let ev = columns(Cls::Event)
            .iter()
            .position(|s| s.name == "picks")
            .unwrap();
        if let Column::List(v) = &mut a.table_mut(Cls::Event).columns[ev] {
            v[e as usize] = (p, 1);
        }
        let b = a.clone();
        let offsets = a.append(b);
        assert_eq!(offsets[Cls::Pick.index()], 1);
        let Column::List(v) = &a.table(Cls::Event).columns[ev] else {
            panic!()
        };
        assert_eq!(v, &vec![(0, 1), (1, 1)]);
        assert!(a.check().is_ok());
    }
}
