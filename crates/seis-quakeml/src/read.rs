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
use seis_xml::date::parse_iso;
use seis_xml::text::{Num as PyNum, py_float, py_int};
use seis_xml::{Binding, check_document};

use crate::dom::{Dom, Elem, Tok, Xml};
use crate::error::{Error, ErrorKind, Result};
use crate::schema::{Card, Cls, EVENT_TYPE_OTHER, EventType, Kind, Num};
use crate::store::{
    Cell, Column, DEFAULT_PRECISION, ExtraItem, ExtraValue, Noted, Store, Time, columns,
};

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
    let text = seis_xml::decode::<ErrorKind>(bytes)?;
    check_document::<ErrorKind>(&text)?;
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
            let mut x = Xml::part(&text[span.clone()], span.start, doc.bindings.clone(), 2);
            let Tok::Start(e) = x.token()? else {
                unreachable!("an event's range starts with its start tag")
            };
            let mut dom = Dom::new();
            let root = dom.read(&mut x, e, None, |_, _, _, _| Ok(false))?;
            Reader::new(&dom, &mut out, &qml).object(Cls::Event, root)?;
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
    let mut x = Xml::new(text);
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
        let mut x = Xml::part(&text[span.clone()], span.start, bindings.clone(), 2);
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

/// The value of the text of an event's ``<type>``, as ObsPy reads it.
fn event_type(t: &str) -> Option<&'static str> {
    match t {
        "null" => Some("not reported"),
        t if t == EVENT_TYPE_OTHER.0 => Some(EVENT_TYPE_OTHER.1),
        t => EventType.lookup(&t.replace('_', " ")),
    }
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

    /// A new object of `cls` read from `node`; its row.
    fn object(&mut self, cls: Cls, node: u32) -> Result<u32> {
        let row = self.store.push(cls);
        self.fill(cls, row, node)?;
        Ok(row)
    }

    /// Note a value that the format does not allow, or that Python must read.
    fn note(&mut self, name: &str, value: &str, time: Option<(Cls, usize, u32)>) {
        self.store.noted.push(Noted {
            name: name.to_owned(),
            value: value.to_owned(),
            of: None,
            time,
        });
    }

    /// The number or time that is the text of `tag`; none, and noted, if it is
    /// not one.
    fn number(&mut self, num: Num, tag: &str, text: Option<&str>) -> Value {
        let Some(t) = text else {
            return Value::none(num);
        };
        let value = match num {
            Num::Float => match py_float(t) {
                PyNum::Ok(v) if v.is_finite() => Value::Float(Cell::Val(v)),
                _ => Value::none(num),
            },
            Num::Int => match py_int(t) {
                PyNum::Ok(v) => Value::Int(Cell::Val(v)),
                _ => Value::none(num),
            },
            // (Python knows more forms of a time: `set` notes the text.)
            Num::Time => Value::Time(parse_iso(t).map_or_else(
                || Cell::Text(t.to_owned()),
                |ns| {
                    Cell::Val(Time {
                        ns,
                        precision: DEFAULT_PRECISION,
                    })
                },
            )),
        };
        if matches!(value, Value::Float(Cell::None) | Value::Int(Cell::None)) {
            self.note(tag, t, None);
        }
        value
    }

    fn set(&mut self, cls: Cls, col: usize, row: u32, value: Value) {
        if let Value::Time(Cell::Text(t)) = &value {
            let tag = cls.def().fields[columns(cls)[col].field].tag;
            self.note(tag, t, Some((cls, col, row)));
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
        let before = self.store.noted.len();
        let mut col = 0;
        for field in cls.def().fields {
            let text = || dom.child_text(node, field.tag);
            let value = match field.kind {
                Kind::Text | Kind::Rid => Value::Text(text().map(str::to_owned)),
                Kind::TextOrEmpty | Kind::RidOrEmpty => {
                    Value::Text(Some(text().unwrap_or("").to_owned()))
                }
                Kind::Number(num) => self.number(num, field.tag, text()),
                Kind::Bool => Value::Bool(text().and_then(|t| match t.to_lowercase().as_str() {
                    "true" | "1" => Some(true),
                    "false" | "0" => Some(false),
                    _ => None,
                })),
                Kind::Enum(_) | Kind::EventType => {
                    let t = text();
                    let value = t.and_then(|t| match field.kind {
                        Kind::Enum(e) => e.lookup(t),
                        _ => event_type(t),
                    });
                    if let (Some(t), None) = (t, value) {
                        self.note(field.tag, t, None);
                    }
                    Value::Text(value.map(str::to_owned))
                }
                Kind::Value(num) => {
                    let errors = match dom.first(node, field.tag) {
                        None => {
                            self.set(cls, col, row, Value::none(num));
                            None
                        }
                        Some(el) => {
                            let value = self.number(num, field.tag, dom.child_text(el, "value"));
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
                Kind::PreferredPlane => self.number(Num::Int, field.tag, dom.attr(node, field.tag)),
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
        // (Up to the first object with an id, a name says what holds the value.)
        let (tag, id) = (&dom.node(node).local, dom.attr(node, "publicID"));
        let noted = &mut self.store.noted[before..];
        for v in noted.iter_mut().filter(|v| v.of.is_none()) {
            match id {
                Some(id) => v.of = Some(format!("{tag} {id}")),
                None => v.name = format!("{tag} {}", v.name),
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
