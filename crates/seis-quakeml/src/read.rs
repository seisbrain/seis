//! The reader: a document into a [`Store`], as ObsPy 1.5.2's
//! ``obspy.io.quakeml.core.Unpickler`` reads it.
//!
//! One pass over the document finds the ``eventParameters`` element and
//! the byte range of each of its ``event`` children; the events are then
//! read in parallel, in batches of consecutive events, each into a store
//! of its own, and the stores are appended in document order, so the
//! result does not depend on the number of threads.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::*;
use seis_stationxml::text::{Num as PyNum, py_float, py_int};
use seis_stationxml::time::parse_iso;
use seis_stationxml::xml::{Binding, Elem, Tok, Xml, check_document};

use crate::dom::Dom;
use crate::error::{Error, ErrorKind, Result};
use crate::schema::{Card, Cls, EVENT_TYPE_OTHER, EventType, Kind, Num};
use crate::store::{Cell, Column, DEFAULT_PRECISION, ExtraItem, ExtraValue, Store, Time, Warning};

/// The start of the namespace of QuakeML's root element (ObsPy's
/// ``QUAKEML_ROOTTAG_REGEX``); the version follows.
pub const QUAKEML_NS_PREFIX: &str = "http://quakeml.org/xmlns/quakeml/";
/// The start of the namespace of the BED elements; the version follows.
pub const BED_NS_PREFIX: &str = "http://quakeml.org/xmlns/bed/";

/// Events are read in batches of about this many bytes.
const BATCH_BYTES: usize = 1 << 20;

/// Read the QuakeML document `bytes` (UTF-8 or ISO-8859-1, as its
/// declaration says). Events are read in parallel on the current rayon
/// pool when `parallel` is set.
pub fn read(bytes: &[u8], parallel: bool) -> Result<Store> {
    if bytes.starts_with(b"<\0") || bytes.starts_with(b"\0<") {
        // (UTF-16 without a byte order mark, which lxml reads.)
        return Err(Error::new(ErrorKind::Unsupported, 0, "UTF-16 text"));
    }
    let text = seis_stationxml::parse::decode(bytes)?;
    check_document(&text)?;
    let doc = scan(&text)?;
    let qml = [
        doc.root_ns.clone(),
        format!("{BED_NS_PREFIX}{}", &doc.root_ns[QUAKEML_NS_PREFIX.len()..]),
    ];
    let mut store = Store::new();
    store.nsmap = doc.nsmap;
    {
        let mut r = Reader::new(&doc.catalog, &mut store, &qml);
        r.object(Cls::Catalog, doc.catalog_root)?;
    }
    let batches = batches(&doc.events);
    let read_batch = |spans: &[Range<usize>]| -> Result<Store> {
        let mut out = Store::new();
        for span in spans {
            let mut x = Xml::new(&text[span.clone()], span.start, doc.bindings.clone());
            let Tok::Start(e) = x.token()? else {
                unreachable!("an event's range starts with its start tag")
            };
            let mut dom = Dom::new();
            let root = dom.read(&mut x, e, None, |_, _, _, _| Ok(false))?;
            Reader::new(&dom, &mut out, &qml).event(root)?;
        }
        Ok(out)
    };
    let stores: Vec<Result<Store>> = if parallel && batches.len() > 1 {
        batches.par_iter().map(|b| read_batch(b)).collect()
    } else {
        batches.iter().map(|b| read_batch(b)).collect()
    };
    for s in stores {
        store.append(s?);
    }
    let n = u32::try_from(store.table(Cls::Event).rows).expect("fewer than 2^32 events");
    let events = crate::store::columns(Cls::Catalog)
        .iter()
        .position(|c| c.name == "events")
        .expect("Catalog.events");
    let Column::List(v) = &mut store.table_mut(Cls::Catalog).columns[events] else {
        unreachable!("Catalog.events is a list")
    };
    v[0] = (0, n);
    Ok(store)
}

/// Consecutive events of about [`BATCH_BYTES`] together.
fn batches(spans: &[Range<usize>]) -> Vec<&[Range<usize>]> {
    let mut out = Vec::new();
    let (mut start, mut bytes) = (0, 0);
    for (i, s) in spans.iter().enumerate() {
        bytes += s.len();
        if bytes >= BATCH_BYTES {
            out.push(&spans[start..=i]);
            start = i + 1;
            bytes = 0;
        }
    }
    if start < spans.len() {
        out.push(&spans[start..]);
    }
    out
}

/// What the first pass finds.
struct Scanned {
    /// The namespace of the root element.
    root_ns: String,
    /// The namespace declarations of the root.
    nsmap: Vec<(String, String)>,
    /// ``eventParameters`` without its events.
    catalog: Dom,
    catalog_root: u32,
    /// The byte range of each event.
    events: Vec<Range<usize>>,
    /// The namespace bindings in scope around the events.
    bindings: Vec<Binding>,
}

fn not_quakeml(at: usize, message: &str) -> Error {
    Error::new(ErrorKind::NotQuakeMl, at, message)
}

/// Consume the element `e` (its start tag just read), checking it.
fn skip<'a>(x: &mut Xml<'a>, e: Elem<'a>) -> Result<()> {
    Dom::new().read(x, e, None, |_, _, _, _| Ok(false))?;
    Ok(())
}

fn scan(text: &str) -> Result<Scanned> {
    let mut x = Xml::new(text, 0, Vec::new());
    let root = loop {
        match x.token()? {
            Tok::Start(e) => break e,
            Tok::DocType => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    x.position(),
                    "a document type declaration",
                ));
            }
            Tok::Eof => return Err(not_quakeml(0, "no root element")),
            Tok::End(at) => {
                return Err(Error::new(
                    ErrorKind::Malformed,
                    at,
                    "an end tag before the root",
                ));
            }
            Tok::Text(t) if !t.trim_matches([' ', '\t', '\r', '\n']).is_empty() => {
                return Err(Error::new(
                    ErrorKind::Malformed,
                    x.position(),
                    "text before the root element",
                ));
            }
            Tok::Decl(..) | Tok::Node | Tok::Text(_) => {}
        }
    };
    let root_ns = x.namespace(&root)?;
    let version_ok =
        root_ns.starts_with(QUAKEML_NS_PREFIX) && !root_ns[QUAKEML_NS_PREFIX.len()..].contains('}');
    if !version_ok || !root.local.starts_with("quakeml") {
        return Err(not_quakeml(
            root.start,
            "the root is not a quakeml element of a QuakeML namespace",
        ));
    }
    if root_ns != crate::write::QUAKEML_NS {
        // (ObsPy reads the BED elements of another version as 1.2's and
        // also keeps them in ``extra``: what it writes of them is not
        // always readable. Left to ObsPy.)
        return Err(Error::new(
            ErrorKind::Unsupported,
            root.start,
            format!("QuakeML of namespace {root_ns:?}"),
        ));
    }
    let nsmap = x
        .bindings()
        .iter()
        .map(|b| (b.prefix.clone(), b.uri.clone()))
        .collect();
    let bed = format!("{BED_NS_PREFIX}{}", &root_ns[QUAKEML_NS_PREFIX.len()..]);
    let mut catalog = Dom::new();
    let mut catalog_root = None;
    let mut events = Vec::new();
    // (Events outside the QuakeML namespaces, which ObsPy also keeps in the
    // catalog's extra: their ranges and places among its children.)
    let mut also_extra = Vec::new();
    let mut bindings = None;
    if !root.empty {
        let mut first_ns: Option<String> = None;
        loop {
            match x.token()? {
                Tok::Start(e) => {
                    let ns = x.namespace(&e)?;
                    let first = first_ns.get_or_insert_with(|| ns.clone());
                    if catalog_root.is_none() && e.local == "eventParameters" && ns == *first {
                        let i = catalog.read(&mut x, e, None, |x, child, dom, parent| {
                            let default = dom.ns(dom.node(parent).default_ns);
                            if child.local != "event" || x.namespace(child)? != default {
                                return Ok(false);
                            }
                            if bindings.is_none() {
                                bindings = Some(x.outer_bindings().to_vec());
                            }
                            x.skip_raw(child)?;
                            let span = child.start..x.position();
                            if default != root_ns && default != bed {
                                let at = dom.node(parent).children.len();
                                also_extra.push((span.clone(), at));
                            }
                            events.push(span);
                            Ok(true)
                        })?;
                        catalog_root = Some(i);
                    } else {
                        skip(&mut x, e)?;
                    }
                }
                Tok::End(_) => break,
                Tok::Text(_) | Tok::Node => {}
                Tok::Eof => {
                    return Err(Error::new(
                        ErrorKind::Malformed,
                        root.start,
                        "unclosed root element",
                    ));
                }
                Tok::Decl(..) | Tok::DocType => {
                    return Err(Error::new(
                        ErrorKind::Malformed,
                        x.position(),
                        "misplaced declaration",
                    ));
                }
            }
        }
    }
    loop {
        match x.token()? {
            Tok::Eof => break,
            Tok::Text(t) if t.trim_ascii().is_empty() => {}
            Tok::Node => {}
            _ => {
                return Err(Error::new(
                    ErrorKind::Malformed,
                    x.position(),
                    "content after the root element",
                ));
            }
        }
    }
    let catalog_root =
        catalog_root.ok_or_else(|| not_quakeml(root.start, "no eventParameters element"))?;
    let bindings = bindings.unwrap_or_default();
    for (k, (span, at)) in also_extra.into_iter().enumerate() {
        let mut x = Xml::new(&text[span.clone()], span.start, bindings.clone());
        let Tok::Start(e) = x.token()? else {
            unreachable!("an event's range starts with its start tag")
        };
        catalog.read(&mut x, e, Some(catalog_root), |_, _, _, _| Ok(false))?;
        let children = &mut catalog.nodes[catalog_root as usize].children;
        let node = children.pop().expect("the event just read");
        children.insert(at + k, node);
    }
    Ok(Scanned {
        root_ns,
        nsmap,
        catalog,
        catalog_root,
        events,
        bindings,
    })
}

/// ``float()`` of text, deferred to Python unless it is a finite number in
/// a form decided here.
fn float_cell(t: Option<&str>) -> Cell<f64> {
    match t {
        None => Cell::None,
        Some(s) => match py_float(s) {
            PyNum::Ok(v) if v.is_finite() => Cell::Val(v),
            _ => Cell::Text(s.to_owned()),
        },
    }
}

/// ``int()`` of text, deferred to Python unless decided here.
fn int_cell(t: Option<&str>) -> Cell<i64> {
    match t {
        None => Cell::None,
        Some(s) => match py_int(s) {
            PyNum::Ok(v) => Cell::Val(v),
            _ => Cell::Text(s.to_owned()),
        },
    }
}

/// ``UTCDateTime()`` of text, deferred to Python unless decided here.
fn time_cell(t: Option<&str>) -> Cell<Time> {
    match t {
        None => Cell::None,
        Some(s) => match parse_iso(s) {
            Some(ns) => Cell::Val(Time {
                ns,
                precision: DEFAULT_PRECISION,
            }),
            None => Cell::Text(s.to_owned()),
        },
    }
}

/// ObsPy's event type of the text of ``<type>``: ``Ok(None)`` without one,
/// ``Err(value)`` for one that drops the event.
pub fn event_type(t: Option<&str>) -> std::result::Result<Option<&'static str>, String> {
    let Some(t) = t else { return Ok(None) };
    let t = if t == "null" {
        "not reported".to_owned()
    } else {
        t.replace('_', " ")
    };
    if t == EVENT_TYPE_OTHER.0 {
        return Ok(Some(EVENT_TYPE_OTHER.1));
    }
    EventType.lookup(&t).map(Some).ok_or(t)
}

struct Reader<'a> {
    dom: &'a Dom,
    store: &'a mut Store,
    /// The QuakeML namespaces in the tree, whose elements are not ``extra``.
    quakeml: [Option<u32>; 2],
    /// The namespaces of ``extra`` items, by the tree's namespace index.
    namespaces: HashMap<u32, Arc<str>>,
}

impl<'a> Reader<'a> {
    fn new(dom: &'a Dom, store: &'a mut Store, qml: &[String; 2]) -> Self {
        Self {
            dom,
            store,
            quakeml: [dom.find_ns(&qml[0]), dom.find_ns(&qml[1])],
            namespaces: HashMap::new(),
        }
    }

    /// Read an event; none if its type drops it.
    fn event(&mut self, node: u32) -> Result<Option<u32>> {
        if let Err(value) = event_type(self.dom.child_text(node, "type")) {
            self.store.warnings.push(Warning::EventType { value });
            return Ok(None);
        }
        self.object(Cls::Event, node).map(Some)
    }

    /// A new object of `cls` read from `node`; its row.
    fn object(&mut self, cls: Cls, node: u32) -> Result<u32> {
        let row = self.store.push(cls);
        let before = self.store.warnings.len();
        self.fill(cls, row, node)?;
        if matches!(cls, Cls::Error | Cls::IntError) {
            // (ObsPy's ``_value`` converts the confidence level first.)
            let ws = &mut self.store.warnings[before..];
            let last = cls.def().fields.len() - 1; // (no value fields: one column each)
            if let Some(i) = ws
                .iter()
                .position(|w| matches!(w, Warning::Deferred { column, .. } if *column == last))
            {
                ws[..=i].rotate_right(1);
            }
        }
        Ok(row)
    }

    fn set(&mut self, cls: Cls, col: usize, row: u32, value: Value) {
        if matches!(
            value,
            Value::Float(Cell::Text(_)) | Value::Int(Cell::Text(_)) | Value::Time(Cell::Text(_))
        ) {
            self.store.warnings.push(Warning::Deferred {
                cls,
                column: col,
                row,
            });
        }
        let column = &mut self.store.table_mut(cls).columns[col];
        let r = row as usize;
        match (column, value) {
            (Column::Text(v), Value::Text(x)) => v[r] = x,
            (Column::Float(v), Value::Float(x)) => v[r] = x,
            (Column::Int(v), Value::Int(x)) => v[r] = x,
            (Column::Time(v), Value::Time(x)) => v[r] = x,
            (Column::Bool(v), Value::Bool(x)) => v[r] = x,
            (Column::Child(v), Value::Child(x)) => v[r] = x,
            (Column::List(v), Value::List(x)) => v[r] = x,
            _ => unreachable!("a value of the column's kind"),
        }
    }

    fn fill(&mut self, cls: Cls, row: u32, node: u32) -> Result<()> {
        let dom = self.dom;
        let mut col = 0;
        for field in cls.def().fields {
            let text = || dom.child_text(node, field.tag);
            let value = match field.kind {
                Kind::Text | Kind::Rid => Value::Text(text().map(str::to_owned)),
                Kind::TextOrEmpty | Kind::RidOrEmpty => {
                    Value::Text(Some(text().unwrap_or("").to_owned()))
                }
                Kind::Number(Num::Float) | Kind::SetterFloat => Value::Float(float_cell(text())),
                Kind::Number(Num::Int) => Value::Int(int_cell(text())),
                Kind::Number(Num::Time) => Value::Time(time_cell(text())),
                Kind::Bool => Value::Bool(text().and_then(|t| match t.to_lowercase().as_str() {
                    "true" | "1" => Some(true),
                    "false" | "0" => Some(false),
                    _ => None,
                })),
                Kind::Enum(e) => Value::Text(text().and_then(|t| match e.lookup(t) {
                    Some(v) => Some(v.to_owned()),
                    None => {
                        self.store.warnings.push(Warning::Enum {
                            attr: field.attr,
                            value: t.to_owned(),
                            enumeration: e.name,
                        });
                        None
                    }
                })),
                Kind::EventType => Value::Text(
                    event_type(text())
                        .expect("events of bad types are left out")
                        .map(str::to_owned),
                ),
                Kind::Value(num) => {
                    // (The value is converted before its errors, as ObsPy's
                    // ``_value`` converts them.)
                    let errors = match dom.first(node, field.tag) {
                        None => {
                            self.set(cls, col, row, Value::none(num));
                            None
                        }
                        Some(el) => {
                            let t = dom.child_text(el, "value");
                            let value = match num {
                                Num::Float => Value::Float(float_cell(t)),
                                Num::Int => Value::Int(int_cell(t)),
                                Num::Time => Value::Time(time_cell(t)),
                            };
                            self.set(cls, col, row, value);
                            let ecls = if num == Num::Int {
                                Cls::IntError
                            } else {
                                Cls::Error
                            };
                            Some(self.object(ecls, el)?)
                        }
                    };
                    col += 1;
                    Value::Child(errors)
                }
                Kind::Child(child, card) => {
                    let mut found = dom.children(node, field.tag);
                    let first = found.next();
                    if card == Card::One && found.next().is_some() {
                        return Err(Error::new(
                            ErrorKind::Invalid,
                            dom.node(node).at,
                            format!("Only one {} allowed.", child.def().name),
                        ));
                    }
                    Value::Child(match (first, card) {
                        (Some(el), _) => Some(self.object(child, el)?),
                        (None, Card::OrEmpty) => Some(self.store.push(child)),
                        (None, _) => None,
                    })
                }
                Kind::WaveformId => Value::Child(match dom.first(node, field.tag) {
                    Some(el) => Some(self.object(Cls::WaveformStreamId, el)?),
                    None => None,
                }),
                // (The catalog's events are read from their ranges; set later.)
                Kind::List(Cls::Event) => Value::List((0, 0)),
                Kind::List(child) => Value::List(self.list(child, node, field.tag)?),
                Kind::WaveformIds => {
                    Value::List(self.list(Cls::WaveformStreamId, node, field.tag)?)
                }
                Kind::PublicId | Kind::CommentId => {
                    Value::Text(dom.attr(node, field.tag).map(str::to_owned))
                }
                Kind::CodeAttr { or_empty } => {
                    let v = dom.attr(node, field.tag);
                    let v = if or_empty {
                        Some(v.filter(|s| !s.is_empty()).unwrap_or(""))
                    } else {
                        v
                    };
                    Value::Text(v.map(str::to_owned))
                }
                Kind::OwnText => Value::Text(dom.node(node).text.clone().filter(|t| !t.is_empty())),
                Kind::PreferredPlane => Value::Int(match dom.attr(node, field.tag) {
                    None => Cell::None,
                    Some(s) => match py_int(s) {
                        PyNum::Ok(v) => Cell::Val(v),
                        PyNum::Invalid => Cell::None,
                        PyNum::Unsure => Cell::Text(s.to_owned()),
                    },
                }),
            };
            self.set(cls, col, row, value);
            col += 1;
        }
        if cls.def().extra {
            let items = self.extra_items(node)?;
            if !items.is_empty() {
                let range = self.push_items(items);
                self.store.table_mut(cls).extra[row as usize] = Some(range);
            }
        }
        Ok(())
    }

    /// The objects of `cls` read from the children `tag` of `node`, in
    /// consecutive rows.
    fn list(&mut self, cls: Cls, node: u32, tag: &str) -> Result<(u32, u32)> {
        let nodes: Vec<u32> = self.dom.children(node, tag).collect();
        let first = u32::try_from(self.store.table(cls).rows).expect("fewer than 2^32 objects");
        let rows: Vec<u32> = nodes.iter().map(|_| self.store.push(cls)).collect();
        for (&row, &el) in rows.iter().zip(&nodes) {
            self.fill(cls, row, el)?;
        }
        let n = u32::try_from(nodes.len()).expect("fewer than 2^32 children");
        Ok((first, n))
    }

    fn push_items(&mut self, items: Vec<ExtraItem>) -> (u32, u32) {
        let start = u32::try_from(self.store.extras.len()).expect("fewer than 2^32 items");
        let n = u32::try_from(items.len()).expect("fewer than 2^32 items");
        self.store.extras.extend(items);
        (start, n)
    }

    /// The namespace URI `ns`, shared by the items of every ``extra``.
    fn namespace(&mut self, ns: u32) -> Arc<str> {
        let dom = self.dom;
        self.namespaces
            .entry(ns)
            .or_insert_with(|| Arc::from(dom.ns(ns)))
            .clone()
    }

    /// ObsPy's ``_extra``: the child elements and attributes of `node` in
    /// namespaces other than QuakeML's, by local name (a later one
    /// replacing an earlier one of the same name in its place).
    fn extra_items(&mut self, node: u32) -> Result<Vec<ExtraItem>> {
        let dom = self.dom;
        // (Names that XML reads but lxml does not write, such as names with
        // format characters: ObsPy reads them but cannot write them back.
        // Left to ObsPy, so that what the Rust reader reads also writes.)
        let writable = |at: usize, name: &str| {
            if crate::write::ncname(name) {
                Ok(())
            } else {
                Err(Error::new(
                    ErrorKind::Unsupported,
                    at,
                    format!("the name {name:?}, which lxml does not write"),
                ))
            }
        };
        let mut items: Vec<ExtraItem> = Vec::new();
        // (A dict: a repeated name replaces the item in its first place.)
        let mut at: HashMap<String, usize> = HashMap::new();
        let mut upsert = |items: &mut Vec<ExtraItem>, item: ExtraItem| match at.get(&item.name) {
            Some(&i) => items[i] = item,
            None => {
                at.insert(item.name.clone(), items.len());
                items.push(item);
            }
        };
        let n = dom.node(node);
        for &c in &n.children {
            let child = dom.node(c);
            if child.ns == 0 || self.quakeml.contains(&Some(child.ns)) {
                continue;
            }
            writable(child.at, &child.local)?;
            for a in &child.attrs {
                writable(child.at, &a.local)?;
            }
            let value = if child.children.is_empty() {
                ExtraValue::Text(child.text.clone())
            } else {
                let sub = self.extra_items(c)?;
                let (s, l) = self.push_items(sub);
                ExtraValue::Nested(s, l)
            };
            let attrib = (!child.attrs.is_empty()).then(|| {
                child
                    .attrs
                    .iter()
                    .map(|a| {
                        let key = if a.ns == 0 {
                            a.local.clone()
                        } else {
                            format!("{{{}}}{}", dom.ns(a.ns), a.local)
                        };
                        (key, a.value.clone())
                    })
                    .collect()
            });
            upsert(
                &mut items,
                ExtraItem {
                    name: child.local.clone(),
                    namespace: self.namespace(child.ns),
                    attribute: false,
                    value,
                    attrib,
                },
            );
        }
        for a in n.attrs.iter().filter(|a| a.ns != 0) {
            writable(n.at, &a.local)?;
            upsert(
                &mut items,
                ExtraItem {
                    name: a.local.clone(),
                    namespace: self.namespace(a.ns),
                    attribute: true,
                    value: ExtraValue::Text(Some(a.value.clone())),
                    attrib: None,
                },
            );
        }
        Ok(items)
    }
}

/// A value for one column.
enum Value {
    Text(Option<String>),
    Float(Cell<f64>),
    Int(Cell<i64>),
    Time(Cell<Time>),
    Bool(Option<bool>),
    Child(Option<u32>),
    List((u32, u32)),
}

impl Value {
    fn none(num: Num) -> Self {
        match num {
            Num::Float => Value::Float(Cell::None),
            Num::Int => Value::Int(Cell::None),
            Num::Time => Value::Time(Cell::None),
        }
    }
}
