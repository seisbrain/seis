//! The writer: a [`Store`] holding one catalog as QuakeML 1.2 text, as
//! ObsPy 1.5.2's ``obspy.io.quakeml.core.Pickler`` writes it (the order of
//! elements, which are left out, ``extra``), pretty-printed as lxml does.
//! Differences: see `PORTING.md`.

use std::collections::HashSet;

use crate::error::{Error, ErrorKind, Result};
use crate::pyfmt::{repr_f64, utc_str};
use crate::schema::{Cls, Kind, Write};
use crate::store::{Cell, ColKind, Column, ExtraItem, ExtraValue, Store, columns};

/// The namespace of the root element.
pub const QUAKEML_NS: &str = "http://quakeml.org/xmlns/quakeml/1.2";
/// The namespace of every other QuakeML element.
pub const BED_NS: &str = "http://quakeml.org/xmlns/bed/1.2";
/// The namespace of the ``xml`` prefix.
const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Invalid, 0, message)
}

/// Whether `c` may appear in an XML 1.0 document.
fn xml_char(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | '\u{20}'..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..)
}

/// Whether `name` is an XML name without a colon (an ``NCName``), as lxml
/// checks the names it writes.
pub(crate) fn ncname(name: &str) -> bool {
    let mut chars = name.chars();
    let start = |c: char| c.is_alphabetic() || c == '_';
    chars.next().is_some_and(start)
        && chars.all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '\u{b7}'))
}

/// Write the catalog of `store` (its one ``Catalog`` object).
pub fn write(store: &Store) -> Result<String> {
    store.check().map_err(invalid)?;
    if store.table(Cls::Catalog).rows != 1 {
        return Err(invalid("a store to write holds one catalog"));
    }
    let mut w = Writer {
        store,
        out: String::with_capacity(1 << 16),
        prefixes: prefixes(store)?,
        specs: Cls::ALL.iter().map(|&c| columns(c)).collect(),
    };
    // (lxml names the root by the first prefix of QuakeML's namespace.)
    let (root, _) = w
        .prefixes
        .iter()
        .find(|(p, u)| u == QUAKEML_NS && !p.is_empty())
        .expect("q is QuakeML's namespace")
        .clone();
    w.out.push_str("<?xml version='1.0' encoding='utf-8'?>\n<");
    w.out.push_str(&root);
    w.out.push_str(":quakeml");
    for (prefix, uri) in &w.prefixes {
        w.out.push_str(" xmlns");
        if !prefix.is_empty() {
            w.out.push(':');
            w.out.push_str(prefix);
        }
        w.out.push_str("=\"");
        attr_escape(&mut w.out, uri)?;
        w.out.push('"');
    }
    w.out.push_str(">\n");
    w.object(Cls::Catalog, 0, "eventParameters", 1)?;
    w.out.push_str("</");
    w.out.push_str(&root);
    w.out.push_str(":quakeml>\n");
    Ok(w.out)
}

/// The namespace declarations of the root, as ObsPy's writer makes them:
/// the catalog's (``nsmap``, in order; empty prefix: the default
/// namespace) with the default namespace and ``q`` set to QuakeML's (in
/// place, else added), then ``ns0``, ``ns1``, ... for the other namespaces
/// of ``extra``, in the order they first appear (ObsPy's order varies).
fn prefixes(store: &Store) -> Result<Vec<(String, String)>> {
    let mut out: Vec<(String, String)> = Vec::new();
    for (prefix, uri) in &store.nsmap {
        let uri = match prefix.as_str() {
            "" => BED_NS,
            "q" => QUAKEML_NS,
            _ if !ncname(prefix) || prefix.to_lowercase().starts_with("xml") => {
                return Err(invalid(format!("invalid namespace prefix {prefix:?}")));
            }
            _ if uri.is_empty() => {
                return Err(invalid(format!("prefix {prefix:?} of an empty namespace")));
            }
            _ => uri,
        };
        if !out.iter().any(|(p, _)| p == prefix) {
            out.push((prefix.clone(), uri.to_owned()));
        }
    }
    for (prefix, uri) in [("", BED_NS), ("q", QUAKEML_NS)] {
        if !out.iter().any(|(p, _)| p == prefix) {
            out.push((prefix.to_owned(), uri.to_owned()));
        }
    }
    let mut uris: HashSet<String> = out.iter().map(|(_, u)| u.clone()).collect();
    uris.insert(XML_NS.to_owned()); // (bound to ``xml``, never declared)
    let mut taken: HashSet<String> = out.iter().map(|(p, _)| p.clone()).collect();
    let mut i = 0; // (ObsPy's counter, which only grows)
    let mut add = |out: &mut Vec<(String, String)>, uri: &str| -> Result<()> {
        if uri.is_empty() {
            return Err(invalid("an extra item without a namespace"));
        }
        if !uris.insert(uri.to_owned()) {
            return Ok(());
        }
        while taken.contains(&format!("ns{i}")) {
            i += 1;
        }
        let prefix = format!("ns{i}");
        taken.insert(prefix.clone());
        out.push((prefix, uri.to_owned()));
        Ok(())
    };
    for item in &store.extras {
        add(&mut out, &item.namespace)?;
        for (key, _) in item.attrib.iter().flatten() {
            if let Some((uri, _)) = clark(key) {
                add(&mut out, uri)?;
            }
        }
    }
    Ok(out)
}

/// The namespace and local name of a key ``{namespace}name``.
fn clark(key: &str) -> Option<(&str, &str)> {
    key.strip_prefix('{')?.split_once('}')
}

fn text_escape(out: &mut String, s: &str) -> Result<()> {
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\r' => out.push_str("&#13;"),
            c if xml_char(c) => out.push(c),
            c => return Err(invalid(format!("character {c:?} cannot be written in XML"))),
        }
    }
    Ok(())
}

fn attr_escape(out: &mut String, s: &str) -> Result<()> {
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            '\t' => out.push_str("&#9;"),
            c if xml_char(c) => out.push(c),
            c => return Err(invalid(format!("character {c:?} cannot be written in XML"))),
        }
    }
    Ok(())
}

struct Writer<'a> {
    store: &'a Store,
    out: String,
    prefixes: Vec<(String, String)>,
    specs: Vec<Vec<crate::store::ColSpec>>,
}

/// An element being written: its start tag is left open until its first
/// child (or its end).
struct Open {
    /// Where the element starts in the output (to drop it).
    mark: usize,
    name: String,
    depth: usize,
    children: usize,
}

impl Writer<'_> {
    fn indent(&mut self, depth: usize) {
        self.out.extend(std::iter::repeat_n(' ', 2 * depth));
    }

    fn start(&mut self, name: &str, depth: usize, attrs: &[(String, String)]) -> Result<Open> {
        let mark = self.out.len();
        self.indent(depth);
        self.out.push('<');
        self.out.push_str(name);
        for (k, v) in attrs {
            self.out.push(' ');
            self.out.push_str(k);
            self.out.push_str("=\"");
            attr_escape(&mut self.out, v)?;
            self.out.push('"');
        }
        Ok(Open {
            mark,
            name: name.to_owned(),
            depth,
            children: 0,
        })
    }

    /// Before a child element of `open`.
    fn child(&mut self, open: &mut Open) {
        if open.children == 0 {
            self.out.push_str(">\n");
        }
        open.children += 1;
    }

    fn end(&mut self, open: Open) {
        if open.children == 0 {
            self.out.push_str("/>\n");
        } else {
            self.indent(open.depth);
            self.out.push_str("</");
            self.out.push_str(&open.name);
            self.out.push_str(">\n");
        }
    }

    /// A child element of `open` holding text (`None`: empty).
    fn leaf(&mut self, open: &mut Open, name: &str, text: Option<&str>) -> Result<()> {
        self.child(open);
        self.indent(open.depth + 1);
        self.out.push('<');
        self.out.push_str(name);
        match text {
            None => self.out.push_str("/>\n"),
            Some(t) => {
                self.out.push('>');
                text_escape(&mut self.out, t)?;
                self.out.push_str("</");
                self.out.push_str(name);
                self.out.push_str(">\n");
            }
        }
        Ok(())
    }

    /// The qualified name of `local` in namespace `uri`.
    fn qname(&self, uri: &str, local: &str) -> Result<String> {
        if !ncname(local) {
            return Err(invalid(format!("invalid name {local:?} in extra")));
        }
        if uri == BED_NS {
            return Ok(local.to_owned());
        }
        if uri == XML_NS {
            return Ok(format!("xml:{local}"));
        }
        let (prefix, _) = self
            .prefixes
            .iter()
            .find(|(p, u)| u == uri && !p.is_empty())
            .expect("every namespace of extra has a prefix");
        Ok(format!("{prefix}:{local}"))
    }

    /// The attributes an ``extra`` adds to its element.
    fn extra_attrs(
        &self,
        range: Option<(u32, u32)>,
        out: &mut Vec<(String, String)>,
    ) -> Result<()> {
        for item in self.items(range) {
            if item.attribute {
                let value = match &item.value {
                    ExtraValue::Text(t) => t.clone().unwrap_or_default(),
                    ExtraValue::Nested(..) => {
                        return Err(invalid(format!(
                            "extra attribute {:?} holds items",
                            item.name
                        )));
                    }
                };
                let name = self.qname(&item.namespace, &item.name)?;
                out.retain(|(k, _)| *k != name);
                out.push((name, value));
            }
        }
        Ok(())
    }

    fn items(&self, range: Option<(u32, u32)>) -> &[ExtraItem] {
        match range {
            Some((s, l)) => &self.store.extras[s as usize..(s + l) as usize],
            None => &[],
        }
    }

    /// The elements an ``extra`` adds to `open`.
    fn extra_elements(&mut self, range: Option<(u32, u32)>, open: &mut Open) -> Result<()> {
        if open.depth > crate::dom::MAX_DEPTH {
            return Err(invalid("extra nested too deep"));
        }
        let items: Vec<ExtraItem> = self
            .items(range)
            .iter()
            .filter(|i| !i.attribute)
            .cloned()
            .collect();
        for item in items {
            let name = self.qname(&item.namespace, &item.name)?;
            let mut attrs = Vec::new();
            for (k, v) in item.attrib.iter().flatten() {
                let key = match clark(k) {
                    Some((uri, local)) => self.qname(uri, local)?,
                    None if ncname(k) => k.clone(),
                    None => return Err(invalid(format!("invalid attribute name {k:?} in extra"))),
                };
                attrs.push((key, v.clone()));
            }
            match item.value {
                ExtraValue::Text(t) => {
                    self.child(open);
                    let e = self.start(&name, open.depth + 1, &attrs)?;
                    match t {
                        None => self.end(e),
                        Some(t) => {
                            self.out.push('>');
                            text_escape(&mut self.out, &t)?;
                            self.out.push_str("</");
                            self.out.push_str(&name);
                            self.out.push_str(">\n");
                        }
                    }
                }
                ExtraValue::Nested(s, l) => {
                    self.extra_attrs(Some((s, l)), &mut attrs)?;
                    self.child(open);
                    let mut e = self.start(&name, open.depth + 1, &attrs)?;
                    self.extra_elements(Some((s, l)), &mut e)?;
                    self.end(e);
                }
            }
        }
        Ok(())
    }

    /// ObsPy's truthiness of an object (``bool(obj)``): a field set (text
    /// not empty), an object that is truthy, a list not empty.
    fn truthy(&self, cls: Cls, row: u32) -> bool {
        let t = self.store.table(cls);
        let r = row as usize;
        let fields = cls.def().fields;
        self.specs[cls.index()]
            .iter()
            .zip(&t.columns)
            .any(|(spec, col)| match (col, spec.kind) {
                (Column::Text(v), _) => match &v[r] {
                    None => false,
                    Some(s) => {
                        matches!(
                            fields[spec.field].kind,
                            Kind::Rid
                                | Kind::RidOrEmpty
                                | Kind::PublicId
                                | Kind::CommentId
                                | Kind::OwnText
                        ) || !s.is_empty()
                    }
                },
                (Column::Float(v), _) => v[r].is_some(),
                (Column::Int(v), _) => v[r].is_some(),
                (Column::Time(v), _) => v[r].is_some(),
                (Column::Bool(v), _) => v[r].is_some(),
                (Column::Child(v), ColKind::Child(c)) => v[r].is_some_and(|i| self.truthy(c, i)),
                (Column::List(v), _) => v[r].1 > 0,
                _ => false,
            })
    }

    fn number_text(&self, col: &Column, r: usize) -> Result<Option<String>> {
        Ok(match col {
            Column::Float(v) => match &v[r] {
                Cell::None => None,
                Cell::Val(x) => Some(repr_f64(*x)),
                Cell::Text(s) => Some(s.clone()),
            },
            Column::Int(v) => match &v[r] {
                Cell::None => None,
                Cell::Val(x) => Some(x.to_string()),
                Cell::Text(s) => Some(s.clone()),
            },
            Column::Time(v) => match &v[r] {
                Cell::None => None,
                Cell::Val(t) => Some(
                    utc_str(t.ns, t.precision)
                        .ok_or_else(|| invalid("a time outside the years 1 to 9999"))?,
                ),
                Cell::Text(s) => Some(s.clone()),
            },
            Column::Text(v) => v[r].clone(),
            Column::Bool(v) => v[r].map(|b| if b { "true" } else { "false" }.to_owned()),
            Column::Child(_) | Column::List(_) => unreachable!("a value column"),
        })
    }

    /// Write object `row` of `cls` as the element `name` at `depth`;
    /// whether it was written (a class that is left out when empty).
    fn object(&mut self, cls: Cls, row: u32, name: &str, depth: usize) -> Result<bool> {
        let store = self.store;
        let table = store.table(cls);
        let def = cls.def();
        let r = row as usize;
        let specs = self.specs[cls.index()].clone();
        // Attributes first.
        let mut attrs: Vec<(String, String)> = Vec::new();
        for (spec, col) in specs.iter().zip(&table.columns) {
            let field = &def.fields[spec.field];
            let value = match (field.kind, col) {
                (Kind::PublicId | Kind::CommentId, Column::Text(v)) => {
                    v[r].clone().filter(|s| !s.is_empty())
                }
                (Kind::PreferredPlane, Column::Int(v)) => match &v[r] {
                    Cell::Val(0) | Cell::None => None,
                    Cell::Val(x) => Some(x.to_string()),
                    Cell::Text(s) => Some(s.clone()),
                },
                _ => continue,
            };
            if let Some(v) = value {
                attrs.push((field.tag.to_owned(), v));
            }
        }
        self.extra_attrs(table.extra[r], &mut attrs)?;
        let mut open = self.start(name, depth, &attrs)?;
        let mut i = 0;
        while i < specs.len() {
            let spec = &specs[i];
            let field = &def.fields[spec.field];
            let col = &table.columns[i];
            i += 1;
            match field.kind {
                Kind::PublicId
                | Kind::CommentId
                | Kind::CodeAttr { .. }
                | Kind::PreferredPlane
                | Kind::OwnText => {}
                Kind::Value(_) => {
                    let errors = &table.columns[i];
                    i += 1;
                    let value = self.number_text(col, r)?;
                    if value.is_none() && field.write != Write::Always {
                        continue;
                    }
                    let Column::Child(errs) = errors else {
                        unreachable!("errors are a child")
                    };
                    let ecls = match spec.kind {
                        ColKind::Int => Cls::IntError,
                        _ => Cls::Error,
                    };
                    let et = store.table(ecls);
                    // (The error's extra attributes are the element's.)
                    let mut eattrs = Vec::new();
                    if let Some(err) = errs[r] {
                        self.extra_attrs(et.extra[err as usize], &mut eattrs)?;
                    }
                    self.child(&mut open);
                    let mut e = self.start(field.tag, depth + 1, &eattrs)?;
                    if let Some(v) = value {
                        self.leaf(&mut e, "value", Some(&v))?;
                    }
                    if let Some(err) = errs[r] {
                        let especs = self.specs[ecls.index()].clone();
                        for (k, ec) in especs.iter().zip(&et.columns) {
                            if let Some(t) = self.number_text(ec, err as usize)? {
                                let tag = ecls.def().fields[k.field].tag;
                                self.leaf(&mut e, tag, Some(&t))?;
                            }
                        }
                        self.extra_elements(et.extra[err as usize], &mut e)?;
                    }
                    self.end(e);
                }
                Kind::Child(child, _) => {
                    let Column::Child(v) = col else {
                        unreachable!("a child column")
                    };
                    if let Some(c) = v[r] {
                        if field.write == Write::Truthy && !self.truthy(child, c) {
                            continue;
                        }
                        self.nested(&mut open, child, c, field.tag)?;
                    }
                }
                Kind::List(child) => {
                    let Column::List(v) = col else {
                        unreachable!("a list column")
                    };
                    let (s, l) = v[r];
                    for c in s..s + l {
                        self.nested(&mut open, child, c, field.tag)?;
                    }
                }
                Kind::WaveformId => {
                    let Column::Child(v) = col else {
                        unreachable!("a child column")
                    };
                    if let Some(c) = v[r] {
                        self.waveform_id(&mut open, c, field.tag, field.write == Write::Always)?;
                    }
                }
                Kind::WaveformIds => {
                    let Column::List(v) = col else {
                        unreachable!("a list column")
                    };
                    let (s, l) = v[r];
                    for c in s..s + l {
                        self.waveform_id(&mut open, c, field.tag, false)?;
                    }
                }
                Kind::Text
                | Kind::TextOrEmpty
                | Kind::Rid
                | Kind::RidOrEmpty
                | Kind::Enum(_)
                | Kind::EventType
                | Kind::Number(_)
                | Kind::SetterFloat
                | Kind::Bool => {
                    let value = self.number_text(col, r)?;
                    match (value, field.write) {
                        (None, Write::Always) => self.leaf(&mut open, field.tag, None)?,
                        (None, _) => {}
                        (Some(v), Write::Truthy) if v.is_empty() => {}
                        (Some(v), _) => self.leaf(&mut open, field.tag, Some(&v))?,
                    }
                }
            }
        }
        self.extra_elements(table.extra[r], &mut open)?;
        if def.skip_empty && open.children == 0 {
            self.out.truncate(open.mark);
            return Ok(false);
        }
        self.end(open);
        Ok(true)
    }

    /// Write object `row` of `cls` as the child `name` of `open`.
    fn nested(&mut self, open: &mut Open, cls: Cls, row: u32, name: &str) -> Result<()> {
        let mark = self.out.len();
        let before = open.children;
        self.child(open);
        if !self.object(cls, row, name, open.depth + 1)? {
            self.out.truncate(mark);
            open.children = before;
        }
        Ok(())
    }

    /// ObsPy's ``_waveform_id``: the codes that are set as attributes, the
    /// resource URI as text; left out without codes unless `required`.
    fn waveform_id(&mut self, open: &mut Open, row: u32, name: &str, required: bool) -> Result<()> {
        let t = self.store.table(Cls::WaveformStreamId);
        let r = row as usize;
        let mut attrs = Vec::new();
        let mut uri = None;
        for (spec, col) in self.specs[Cls::WaveformStreamId.index()]
            .iter()
            .zip(&t.columns)
        {
            let field = &Cls::WaveformStreamId.def().fields[spec.field];
            let Column::Text(v) = col else {
                unreachable!("waveform ids hold text")
            };
            match field.kind {
                Kind::CodeAttr { .. } => {
                    if let Some(code) = &v[r] {
                        attrs.push((field.tag.to_owned(), code.clone()));
                    }
                }
                _ => uri = v[r].clone().filter(|u| !u.is_empty()),
            }
        }
        if attrs.is_empty() && !required {
            return Ok(());
        }
        self.child(open);
        // (ObsPy's text is "" without a URI: an end tag, not an empty element.)
        self.start(name, open.depth + 1, &attrs)?;
        self.out.push('>');
        text_escape(&mut self.out, uri.as_deref().unwrap_or(""))?;
        self.out.push_str("</");
        self.out.push_str(name);
        self.out.push_str(">\n");
        Ok(())
    }
}
