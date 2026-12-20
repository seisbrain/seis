//! A pull reader over quick-xml with namespace resolution, element text as
//! lxml's ``element.text`` gives it, and byte offsets of every element.

use std::borrow::Cow;
use std::marker::PhantomData;

use quick_xml::events::{BytesStart, Event};
use quick_xml::{Reader, XmlVersion};

use crate::error::{Format, Result, XmlError};

/// A namespace binding in scope: prefix (empty for the default namespace)
/// and URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binding {
    /// The prefix (`""`: the default namespace).
    pub prefix: String,
    /// The namespace URI (`""` undeclares the default namespace).
    pub uri: String,
}

/// An element whose start tag has just been read.
#[derive(Debug, Clone)]
pub struct Elem<'a, K> {
    /// Byte offset of its ``<`` in the document.
    pub start: usize,
    /// Byte offset just after its start tag's ``>``.
    pub tag_end: usize,
    /// Whether it is an empty-element tag (``<a/>``).
    pub empty: bool,
    /// Whether it is in the format's namespace ([`Format::NAMESPACE`]).
    pub own: bool,
    /// Its local name.
    pub local: &'a str,
    /// Its qualified name as written.
    pub qname: &'a str,
    tag: BytesStart<'a>,
    format: PhantomData<K>,
}

impl<K: Format> Elem<'_, K> {
    /// Whether this is the format's element `local`.
    pub fn is(&self, local: &str) -> bool {
        self.own && self.local == local
    }

    /// The value of the attribute `name` without a prefix, normalized as an
    /// XML parser does (``element.get(name)`` in lxml).
    pub fn attr(&self, name: &str) -> Result<Option<String>, K> {
        Ok(self.attr_ref(name)?.map(Cow::into_owned))
    }

    /// [`Elem::attr`], borrowed where no normalization was needed.
    pub fn attr_ref(&self, name: &str) -> Result<Option<Cow<'_, str>>, K> {
        for a in self.tag.attributes() {
            let a = a.map_err(|e| malformed(self.start, e))?;
            if a.key.0 == name {
                // (Every attribute was checked when the tag was read.)
                let v = a
                    .normalized_value(XmlVersion::Implicit1_0)
                    .expect("a checked attribute");
                return Ok(Some(v));
            }
        }
        Ok(None)
    }

    /// Every attribute as written (qualified name, normalized value), in
    /// document order, namespace declarations excluded (``element.attrib``
    /// in lxml, before prefixes are resolved with [`Xml::resolve_prefix`]).
    pub fn attributes(&self) -> Result<Vec<(String, String)>, K> {
        let mut out = Vec::new();
        for a in self.tag.attributes() {
            let a = a.map_err(|e| malformed(self.start, e))?;
            if a.key.as_namespace_binding().is_none() {
                // (Every attribute was checked when the tag was read.)
                let v = a
                    .normalized_value(XmlVersion::Implicit1_0)
                    .expect("a checked attribute");
                out.push((a.key.0.to_owned(), v.into_owned()));
            }
        }
        Ok(out)
    }

    /// The number of attributes, namespace declarations excluded (``len(
    /// element.attrib)`` in lxml).
    pub fn attr_count(&self) -> Result<usize, K> {
        let mut n = 0;
        for a in self.tag.attributes() {
            let a = a.map_err(|e| malformed(self.start, e))?;
            if a.key.as_namespace_binding().is_none() {
                n += 1;
            }
        }
        Ok(n)
    }
}

fn malformed<K: Format>(position: usize, e: impl std::fmt::Display) -> XmlError<K> {
    XmlError::new(K::MALFORMED, position, e.to_string())
}

/// What [`Xml::token`] read.
#[derive(Debug)]
pub enum Tok<'a, K> {
    /// A start or empty-element tag.
    Start(Elem<'a, K>),
    /// An end tag; the offset just after it.
    End(usize),
    /// Character data (text, CDATA or a resolved reference).
    Text(Cow<'a, str>),
    /// A comment or processing instruction (a child node for lxml).
    Node,
    /// The XML declaration; its ``encoding`` and ``version``.
    Decl(Option<String>, Option<String>),
    /// A document type declaration.
    DocType,
    /// The end of the input.
    Eof,
}

/// A pull reader over (a part of) a document of the format `K`.
pub struct Xml<'a, K> {
    src: &'a str,
    reader: Reader<&'a [u8]>,
    base: usize,
    /// The elements around `src`.
    depth: usize,
    bindings: Vec<Binding>,
    /// Where the bindings of each open element start.
    marks: Vec<usize>,
    /// Whether the element just returned by `token` is empty (its scope is
    /// popped by the next call).
    pending_pop: bool,
    /// The element name checked last (names repeat).
    checked_name: &'a str,
    /// Whether the default namespace in scope is the format's (most
    /// elements have no prefix).
    default_own: bool,
    format: PhantomData<K>,
}

/// The offset of the first character of `b` (UTF-8) that may not appear
/// in an XML 1.0 document: control characters other than tab, line feed
/// and carriage return, and U+FFFE and U+FFFF (EF BF BE/BF).
fn bad_char(b: &[u8]) -> Option<usize> {
    let suspect = |c: u8| {
        u8::from(c < 0x20) & u8::from(c != b'\t') & u8::from(c != b'\n') & u8::from(c != b'\r')
            | u8::from(c == 0xef)
    };
    let mut at = 0;
    for chunk in b.chunks(4096) {
        // (Without branches, so that it vectorizes.)
        if chunk.iter().fold(0, |acc, &c| acc | suspect(c)) != 0 {
            for (i, &c) in chunk.iter().enumerate() {
                let next = |k: usize| b.get(at + i + k).copied();
                if (c < 0x20 && !matches!(c, b'\t' | b'\n' | b'\r'))
                    || (c == 0xef && next(1) == Some(0xbf) && next(2).is_some_and(|d| d >= 0xbe))
                {
                    return Some(at + i);
                }
            }
        }
        at += chunk.len();
    }
    None
}

/// Check that every character of the document `text` may appear in XML
/// 1.0 (references are checked where they are resolved).
pub fn check_document<K: Format>(text: &str) -> Result<(), K> {
    match bad_char(text.as_bytes()) {
        Some(at) => Err(malformed(at, "a character not allowed in XML")),
        None => Ok(()),
    }
}

/// `text` if each of its characters may appear in an XML 1.0 document.
fn check_chars<T: AsRef<str>, K: Format>(text: T, at: usize) -> Result<T, K> {
    if bad_char(text.as_ref().as_bytes()).is_some() {
        Err(malformed(at, "a character not allowed in XML"))
    } else {
        Ok(text)
    }
}

/// Whether each byte may appear in a name: ASCII letters, digits and
/// ``._-:``, and every byte of non-ASCII characters (which are not checked;
/// lxml refuses a few, such as ``×``).
const NAME_BYTES: [bool; 256] = {
    let mut t = [false; 256];
    let mut c = 0;
    while c < 256 {
        let b = c as u8;
        t[c] = b >= 128 || b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':');
        c += 1;
    }
    t
};

/// Whether `uri` holds only characters of plain URIs: ASCII letters,
/// digits, ``-._~:/?#@!$&'()*+,;=``, ``%`` before two hex digits, and at
/// most one ``#``.
fn plain_uri(uri: &str) -> bool {
    let b = uri.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'%' {
            if !(i + 2 < b.len() && b[i + 1].is_ascii_hexdigit() && b[i + 2].is_ascii_hexdigit()) {
                return false;
            }
            i += 3;
            continue;
        }
        if !(c.is_ascii_alphanumeric() || b"-._~:/?#@!$&'()*+,;=".contains(&c)) {
            return false;
        }
        i += 1;
    }
    b.iter().filter(|&&c| c == b'#').count() <= 1
}

/// Check the name `name` (of an element, attribute or processing
/// instruction): characters a name may hold ([`NAME_BYTES`]), not
/// starting with a digit, ``.``, ``-`` or ``:``, and at most one ``:``,
/// not at the end (XML namespaces' QName).
fn check_name<K: Format>(name: &str, at: usize) -> Result<(), K> {
    let b = name.as_bytes();
    let (mut ok, mut colons) = (true, 0usize);
    for &c in b {
        ok &= NAME_BYTES[usize::from(c)];
        colons += usize::from(c == b':');
    }
    let ok = ok
        && b.first()
            .is_some_and(|c| !c.is_ascii_digit() && !matches!(c, b'.' | b'-' | b':'))
        && (colons == 0 || (colons == 1 && b.last() != Some(&b':')))
        // (A local name after a prefix starts as a name does.)
        && name.split_once(':').is_none_or(|(_, local)| {
            local
                .as_bytes()
                .first()
                .is_some_and(|c| !c.is_ascii_digit() && !matches!(c, b'.' | b'-'))
        });
    if ok {
        Ok(())
    } else {
        Err(malformed(at, format!("invalid name {name:?}")))
    }
}

/// The version and encoding of an XML declaration (`decl`: from ``xml``
/// to before ``?>``), if it follows XML 1.0's ``XMLDecl`` production.
pub(crate) fn xml_decl(decl: &str) -> Option<(&str, Option<&str>)> {
    let space = |c: char| matches!(c, ' ' | '\t' | '\r' | '\n');
    let mut rest = decl.strip_prefix("xml")?;
    let mut pseudo = Vec::new();
    loop {
        let after = rest.trim_start_matches(space);
        if after.is_empty() {
            break;
        }
        if after.len() == rest.len() {
            // (No white space before a pseudo-attribute.)
            return None;
        }
        let name_end = after.find(|c: char| c == '=' || space(c))?;
        let value = after[name_end..]
            .trim_start_matches(space)
            .strip_prefix('=')?;
        let value = value.trim_start_matches(space);
        let quote = value.chars().next().filter(|&c| c == '"' || c == '\'')?;
        let end = value[1..].find(quote)? + 1;
        pseudo.push((&after[..name_end], &value[1..end]));
        rest = &value[end + 1..];
    }
    let mut it = pseudo.into_iter().peekable();
    let (name, version) = it.next()?;
    let digits = version.strip_prefix("1.")?;
    if name != "version" || digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let encoding = it.next_if(|(n, _)| *n == "encoding").map(|(_, v)| v);
    if let Some(e) = encoding {
        let mut b = e.bytes();
        if !b.next().is_some_and(|c| c.is_ascii_alphabetic())
            || !b.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
        {
            return None;
        }
    }
    if let Some((_, v)) = it.next_if(|(n, _)| *n == "standalone")
        && v != "yes"
        && v != "no"
    {
        return None;
    }
    it.next().is_none().then_some((version, encoding))
}

/// The namespace of the ``xml`` prefix.
const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";
/// The namespace of the ``xmlns`` prefix.
const XMLNS_NS: &str = "http://www.w3.org/2000/xmlns/";

/// Whether `c` may appear in an XML 1.0 document.
pub fn xml_char(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | '\u{20}'..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..)
}

/// How deep elements may nest: libxml2's limit (``XML_PARSE_HUGE`` unset),
/// which lxml and so ObsPy apply. (It also bounds what recursion over a
/// document needs of the stack.)
pub const MAX_DEPTH: usize = 256;

impl<'a, K: Format> Xml<'a, K> {
    /// A reader of the document `src`.
    pub fn new(src: &'a str) -> Self {
        Self::part(src, 0, Vec::new(), 0)
    }

    /// A reader of `src`, a part of a document that starts at byte `base`
    /// of it, inside `depth` elements, with the namespace bindings
    /// `bindings` in scope.
    pub fn part(src: &'a str, base: usize, bindings: Vec<Binding>, depth: usize) -> Self {
        let mut reader = Reader::from_str(src);
        let config = reader.config_mut();
        config.check_end_names = true;
        config.check_comments = true;
        let mut x = Self {
            src,
            reader,
            base,
            depth,
            bindings,
            marks: Vec::new(),
            pending_pop: false,
            checked_name: "",
            default_own: false,
            format: PhantomData,
        };
        x.scope_changed();
        x
    }

    fn scope_changed(&mut self) {
        let default = self.bindings.iter().rev().find(|b| b.prefix.is_empty());
        self.default_own = default.is_some_and(|b| b.uri == K::NAMESPACE);
    }

    /// The byte offset of the reader in the document.
    pub fn position(&self) -> usize {
        self.base + self.reader.buffer_position() as usize
    }

    /// Every namespace binding in scope at the element just returned by
    /// [`Xml::token`], its own declarations last.
    pub fn bindings(&self) -> &[Binding] {
        &self.bindings
    }

    /// The namespace bindings in scope around the element just returned by
    /// [`Xml::token`] (without its own declarations).
    pub fn outer_bindings(&self) -> &[Binding] {
        let mark = *self.marks.last().expect("an open element");
        &self.bindings[..mark]
    }

    /// The namespace URI of `elem`, the element just returned by
    /// [`Xml::token`].
    pub fn namespace(&self, elem: &Elem<'_, K>) -> Result<String, K> {
        let prefix = elem.qname.split_once(':').map_or("", |(p, _)| p);
        self.resolve(prefix, elem.start).map(str::to_owned)
    }

    /// The namespace URI bound to `prefix` (`""`: the default namespace,
    /// `""` if none is in scope) around the element just returned by
    /// [`Xml::token`], its own declarations included; an error for an
    /// undeclared prefix (`at`: the offset to report).
    pub fn resolve_prefix(&self, prefix: &str, at: usize) -> Result<&str, K> {
        self.resolve(prefix, at)
    }

    fn resolve(&self, prefix: &str, at: usize) -> Result<&str, K> {
        if prefix == "xml" {
            return Ok(XML_NS);
        }
        match self.bindings.iter().rev().find(|b| b.prefix == prefix) {
            Some(b) => Ok(&b.uri),
            None if prefix.is_empty() => Ok(""),
            None => Err(malformed(
                at,
                format!("undeclared namespace prefix {prefix:?}"),
            )),
        }
    }

    /// Push the namespace declarations of `tag`.
    fn declare(&mut self, tag: &BytesStart<'a>, start: usize) -> Result<(), K> {
        for a in tag.attributes() {
            let a = a.map_err(|e| malformed(start, e))?;
            let key = a.key.0;
            let prefix = if key == "xmlns" {
                ""
            } else if let Some(p) = key.strip_prefix("xmlns:") {
                p
            } else {
                continue;
            };
            let uri = a
                .normalized_value(XmlVersion::Implicit1_0)
                .map_err(|e| malformed(start, e))?
                .into_owned();
            // (The constraints of XML namespaces.)
            let reserved = prefix == "xmlns"
                || (prefix == "xml") != (uri == XML_NS)
                || uri == XMLNS_NS
                || (!prefix.is_empty() && uri.is_empty());
            if reserved {
                return Err(malformed(
                    start,
                    format!("namespace declaration {key}={uri:?} not allowed"),
                ));
            }
            if !plain_uri(&uri) {
                // (lxml refuses many of these as not URIs, by rules not
                // ported here: left to the caller's fallback.)
                return Err(XmlError::new(
                    K::UNSUPPORTED,
                    start,
                    format!("namespace {uri:?} with characters outside plain URIs"),
                ));
            }
            self.bindings.push(Binding {
                prefix: prefix.to_owned(),
                uri,
            });
            self.scope_changed();
        }
        Ok(())
    }

    /// Check the attributes of `tag` as an XML parser does: no
    /// duplicates, declared prefixes, defined references, allowed
    /// characters.
    fn check_attributes(&self, tag: &BytesStart<'a>, start: usize) -> Result<(), K> {
        // Attributes are separated by white space.
        let raw = tag.attributes_raw().as_bytes();
        let mut quote = None;
        for (i, &c) in raw.iter().enumerate() {
            match quote {
                None if c == b'"' || c == b'\'' => quote = Some(c),
                Some(q) if c == q => {
                    quote = None;
                    if raw.get(i + 1).is_some_and(|n| !n.is_ascii_whitespace()) {
                        return Err(malformed(start, "attributes not separated by white space"));
                    }
                }
                _ => {}
            }
        }
        let mut qualified: Vec<(&str, &str)> = Vec::new();
        for a in tag.attributes() {
            let a = a.map_err(|e| malformed(start, e))?;
            check_name(a.key.0, start)?;
            if a.value.contains('<') {
                return Err(malformed(start, "'<' in an attribute value"));
            }
            if let Some((prefix, local)) = a.key.0.split_once(':')
                && prefix != "xmlns"
            {
                let uri = self.resolve(prefix, start)?;
                if qualified.contains(&(uri, local)) {
                    return Err(malformed(
                        start,
                        format!("attribute {local:?} in {uri:?} repeated"),
                    ));
                }
                qualified.push((uri, local));
            }
            let v = a
                .normalized_value(XmlVersion::Implicit1_0)
                .map_err(|e| malformed(start, e))?;
            check_chars(&v, start)?;
        }
        Ok(())
    }

    fn open(&mut self, tag: BytesStart<'a>, start: usize, empty: bool) -> Result<Elem<'a, K>, K> {
        self.marks.push(self.bindings.len());
        if self.depth + self.marks.len() > MAX_DEPTH {
            let message = format!("elements nested deeper than {MAX_DEPTH}");
            return Err(malformed(start, message));
        }
        if !tag.attributes_raw().trim_ascii().is_empty() {
            self.declare(&tag, start)?;
            self.check_attributes(&tag, start)?;
        }
        // The name as written, borrowed from the input (after the `<`).
        let rel = start - self.base + 1;
        let qname: &'a str = self
            .src
            .get(rel..rel + tag.name().0.len())
            .ok_or_else(|| malformed(start, "a start tag out of place"))?;
        if qname != self.checked_name {
            check_name(qname, start)?;
            self.checked_name = qname;
        }
        let (prefix, local) = match qname.split_once(':') {
            Some((p, l)) => (p, l),
            None => ("", qname),
        };
        let own = if prefix.is_empty() {
            self.default_own
        } else {
            self.resolve(prefix, start)? == K::NAMESPACE
        };
        if empty {
            self.pending_pop = true;
        }
        Ok(Elem {
            start,
            tag_end: self.position(),
            empty,
            own,
            local,
            qname,
            tag,
            format: PhantomData,
        })
    }

    fn close(&mut self) {
        let mark = self.marks.pop().expect("an open element");
        if mark < self.bindings.len() {
            self.bindings.truncate(mark);
            self.scope_changed();
        }
    }

    /// The next token.
    pub fn token(&mut self) -> Result<Tok<'a, K>, K> {
        if std::mem::take(&mut self.pending_pop) {
            self.close();
        }
        let start = self.position();
        let event = self
            .reader
            .read_event()
            .map_err(|e| malformed(self.base + self.reader.error_position() as usize, e))?;
        Ok(match event {
            Event::Start(t) => Tok::Start(self.open(t, start, false)?),
            Event::Empty(t) => Tok::Start(self.open(t, start, true)?),
            Event::End(_) => {
                self.close();
                Tok::End(self.position())
            }
            // (The characters of the document are checked by
            // [`check_document`].)
            Event::Text(t) => {
                // (The text as it is in the input, already valid UTF-8,
                // unless line ends are to be normalized.)
                let raw = &self.src[start - self.base..self.position() - self.base];
                let text = if raw.as_bytes().contains(&b'\r') {
                    t.xml10_content()
                } else {
                    Cow::Borrowed(raw)
                };
                if text.as_bytes().contains(&b']') && text.contains("]]>") {
                    return Err(malformed(start, "']]>' in character data"));
                }
                Tok::Text(text)
            }
            Event::CData(t) => Tok::Text(t.xml10_content()),
            Event::GeneralRef(r) => {
                let c = match r.resolve_char_ref().map_err(|e| malformed(start, e))? {
                    Some(c) => c,
                    None => match &*r {
                        "lt" => '<',
                        "gt" => '>',
                        "amp" => '&',
                        "apos" => '\'',
                        "quot" => '"',
                        name => {
                            return Err(malformed(start, format!("undefined entity &{name};")));
                        }
                    },
                };
                if !xml_char(c) {
                    return Err(malformed(start, format!("character {c:?} not allowed")));
                }
                Tok::Text(Cow::Owned(c.to_string()))
            }
            Event::Comment(_) => Tok::Node,
            Event::PI(p) => {
                let target = p.target();
                check_name(target, start)?;
                if target.eq_ignore_ascii_case("xml") {
                    return Err(malformed(start, "a processing instruction named xml"));
                }
                Tok::Node
            }
            Event::Decl(d) => {
                let (version, encoding) =
                    xml_decl(&d).ok_or_else(|| malformed(start, "malformed XML declaration"))?;
                Tok::Decl(encoding.map(str::to_owned), Some(version.to_owned()))
            }
            Event::DocType(_) => Tok::DocType,
            Event::Eof => Tok::Eof,
        })
    }

    /// Consume the rest of `elem` (after its start tag), checking only that
    /// its tags match (its content is read again later).
    pub fn skip_raw(&mut self, elem: &Elem<'_, K>) -> Result<(), K> {
        if std::mem::take(&mut self.pending_pop) {
            self.close();
        }
        if elem.empty {
            return Ok(());
        }
        self.reader
            .read_to_end(quick_xml::name::QName(elem.qname))
            .map_err(|e| malformed(self.base + self.reader.error_position() as usize, e))?;
        self.close();
        Ok(())
    }

    /// Consume the rest of `elem` (after its start tag).
    ///
    /// ObsPy's ``_read_extra`` fails on a comment, a processing
    /// instruction or an element without a namespace inside an element of
    /// another namespace than the format's, so those are left to it.
    pub fn skip(&mut self, elem: &Elem<'_, K>) -> Result<(), K> {
        if std::mem::take(&mut self.pending_pop) {
            self.close();
        }
        if elem.empty {
            return Ok(());
        }
        let extension = !elem.own;
        let unsupported = |at| {
            XmlError::new(
                K::UNSUPPORTED,
                at,
                "a comment, processing instruction or element without a namespace in an extension",
            )
        };
        let mut depth = 0usize;
        loop {
            match self.token()? {
                Tok::Start(e) if extension && self.namespace(&e)?.is_empty() => {
                    return Err(unsupported(e.start));
                }
                Tok::Node if extension => return Err(unsupported(elem.start)),
                Tok::Start(e) if !e.empty => depth += 1,
                Tok::End(_) if depth == 0 => return Ok(()),
                Tok::End(_) => depth -= 1,
                Tok::Eof => return Err(eof(elem)),
                Tok::Decl(..) | Tok::DocType => {
                    return Err(malformed(elem.start, "misplaced declaration"));
                }
                _ => {}
            }
        }
    }

    /// The text of `elem` as lxml's ``element.text`` (the character data
    /// before its first child node; `None` if there is none), consuming the
    /// element.
    pub fn text(&mut self, elem: &Elem<'_, K>) -> Result<Option<Cow<'a, str>>, K> {
        if elem.empty {
            return Ok(None);
        }
        let mut text: Option<Cow<'a, str>> = None;
        loop {
            match self.token()? {
                Tok::Text(t) => match &mut text {
                    None => text = Some(t),
                    Some(s) => s.to_mut().push_str(&t),
                },
                Tok::End(_) => return Ok(text),
                Tok::Start(child) => {
                    self.skip(&child)?;
                    return self.finish(elem).map(|()| text);
                }
                Tok::Node => return self.finish(elem).map(|()| text),
                Tok::Eof => return Err(eof(elem)),
                // (Not inside an element.)
                Tok::Decl(..) | Tok::DocType => {
                    return Err(malformed(elem.start, "misplaced declaration"));
                }
            }
        }
    }

    /// Consume the remaining children of `elem`.
    fn finish(&mut self, elem: &Elem<'_, K>) -> Result<(), K> {
        self.children(elem, |x, child| x.skip(&child)).map(|_| ())
    }

    /// Call `f` on each child element of `elem` (which must consume it),
    /// consuming `elem`. Returns the end offset of `elem` and the number
    /// of its child nodes (elements, comments and processing
    /// instructions; ``len(element)`` in lxml).
    pub fn children(
        &mut self,
        elem: &Elem<'_, K>,
        mut f: impl FnMut(&mut Self, Elem<'a, K>) -> Result<(), K>,
    ) -> Result<(usize, usize), K> {
        if elem.empty {
            return Ok((elem.tag_end, 0));
        }
        let mut nodes = 0;
        loop {
            match self.token()? {
                Tok::Start(child) => {
                    nodes += 1;
                    f(self, child)?;
                }
                Tok::Node => nodes += 1,
                Tok::Text(_) => {}
                Tok::End(end) => return Ok((end, nodes)),
                Tok::Eof => return Err(eof(elem)),
                Tok::Decl(..) | Tok::DocType => {
                    return Err(malformed(elem.start, "misplaced declaration"));
                }
            }
        }
    }
}

fn eof<K: Format>(elem: &Elem<'_, K>) -> XmlError<K> {
    malformed(elem.start, format!("unclosed element <{}>", elem.qname))
}
