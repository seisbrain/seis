//! A small element tree as lxml gives it to ObsPy's reader: each element's
//! namespace, the default namespace in scope (in which ObsPy looks up its
//! children), its attributes with namespaces resolved, its text
//! (``element.text``: the character data before its first child node) and
//! its child elements.

use std::collections::HashMap;

use crate::error::{Error, ErrorKind, Result};

/// The XML reader and its tokens, with QuakeML's errors.
pub type Xml<'a> = seis_xml::Xml<'a, ErrorKind>;
pub type Tok<'a> = seis_xml::Tok<'a, ErrorKind>;
pub type Elem<'a> = seis_xml::Elem<'a, ErrorKind>;

/// libxml2's limit on the depth of elements (``XML_PARSE_HUGE`` unset),
/// which lxml and so ObsPy apply.
pub const MAX_DEPTH: usize = 256;

/// An attribute.
#[derive(Debug, Clone)]
pub struct Attr {
    /// Its namespace ([`Dom::ns`]; 0 for none).
    pub ns: u32,
    pub local: String,
    pub value: String,
}

/// An element.
#[derive(Debug, Clone)]
pub struct Node {
    /// Its namespace ([`Dom::ns`]; 0 for none).
    pub ns: u32,
    pub local: String,
    /// The default namespace in scope at it (0 for none).
    pub default_ns: u32,
    pub attrs: Vec<Attr>,
    /// ``element.text``.
    pub text: Option<String>,
    /// Its child elements.
    pub children: Vec<u32>,
    /// The byte offset of its start tag.
    pub at: usize,
}

/// Elements and the namespaces they use.
#[derive(Debug, Clone)]
pub struct Dom {
    pub nodes: Vec<Node>,
    names: HashMap<String, u32>,
    ns: Vec<String>,
}

impl Default for Dom {
    fn default() -> Self {
        Self::new()
    }
}

impl Dom {
    /// An empty tree.
    #[must_use]
    pub fn new() -> Self {
        let mut names = HashMap::new();
        names.insert(String::new(), 0);
        Self {
            nodes: Vec::new(),
            names,
            ns: vec![String::new()],
        }
    }

    /// The index of namespace `uri`, added if new.
    pub fn intern(&mut self, uri: &str) -> u32 {
        if let Some(&i) = self.names.get(uri) {
            return i;
        }
        let i = u32::try_from(self.ns.len()).expect("fewer than 2^32 namespaces");
        self.ns.push(uri.to_owned());
        self.names.insert(uri.to_owned(), i);
        i
    }

    /// The index of namespace `uri`, if the tree uses it.
    #[must_use]
    pub fn find_ns(&self, uri: &str) -> Option<u32> {
        self.names.get(uri).copied()
    }

    /// The URI of namespace `i`.
    #[must_use]
    pub fn ns(&self, i: u32) -> &str {
        &self.ns[i as usize]
    }

    /// Node `i`.
    #[must_use]
    pub fn node(&self, i: u32) -> &Node {
        &self.nodes[i as usize]
    }

    /// The child elements of `node` named `local` in the default namespace
    /// in scope at `node` (ObsPy's ``_xpath``), in document order.
    pub fn children<'a>(&'a self, node: u32, local: &'a str) -> impl Iterator<Item = u32> + 'a {
        let n = self.node(node);
        let ns = n.default_ns;
        n.children.iter().copied().filter(move |&c| {
            let c = self.node(c);
            c.ns == ns && c.local == local
        })
    }

    /// The first child of [`Dom::children`].
    #[must_use]
    pub fn first(&self, node: u32, local: &str) -> Option<u32> {
        self.children(node, local).next()
    }

    /// The text of the first child named `local` (ObsPy's ``_xpath2obj``:
    /// None if there is none or it is empty).
    #[must_use]
    pub fn child_text(&self, node: u32, local: &str) -> Option<&str> {
        self.first(node, local)
            .and_then(|c| self.node(c).text.as_deref())
            .filter(|t| !t.is_empty())
    }

    /// The value of the attribute `local` without a namespace.
    #[must_use]
    pub fn attr(&self, node: u32, local: &str) -> Option<&str> {
        self.node(node)
            .attrs
            .iter()
            .find(|a| a.ns == 0 && a.local == local)
            .map(|a| a.value.as_str())
    }

    /// Add the element `e` just read by `x` (its start tag), and its
    /// content, as a child of `parent` (`None`: a root). Returns its index.
    /// `divert(x, e, depth)` is asked about each element below it at
    /// `depth` (1 for children): if it returns true, it has consumed that
    /// element, which is not added.
    pub fn read<'a>(
        &mut self,
        x: &mut Xml<'a>,
        e: Elem<'a>,
        parent: Option<u32>,
        mut divert: impl FnMut(&mut Xml<'a>, &Elem<'a>, &Dom, u32) -> Result<bool>,
    ) -> Result<u32> {
        let root = self.open(x, &e, parent)?;
        if e.empty {
            return Ok(root);
        }
        // (open element, whether its text has ended)
        let mut stack: Vec<(u32, bool)> = vec![(root, false)];
        loop {
            match x.token()? {
                Tok::Start(child) => {
                    let (top, _) = *stack.last().expect("an open element");
                    stack.last_mut().expect("an open element").1 = true;
                    if stack.len() == 1 && divert(x, &child, self, top)? {
                        continue;
                    }
                    if stack.len() >= MAX_DEPTH {
                        return Err(Error::new(
                            ErrorKind::Malformed,
                            child.start,
                            format!("elements nested deeper than {MAX_DEPTH}"),
                        ));
                    }
                    let i = self.open(x, &child, Some(top))?;
                    if !child.empty {
                        stack.push((i, false));
                    }
                }
                Tok::End(_) => {
                    stack.pop();
                    if stack.is_empty() {
                        return Ok(root);
                    }
                }
                Tok::Text(t) => {
                    let (top, ended) = *stack.last().expect("an open element");
                    if !ended {
                        let node = &mut self.nodes[top as usize];
                        match &mut node.text {
                            None => node.text = Some(t.into_owned()),
                            Some(s) => s.push_str(&t),
                        }
                    }
                }
                Tok::Node => stack.last_mut().expect("an open element").1 = true,
                Tok::Eof => {
                    return Err(Error::new(
                        ErrorKind::Malformed,
                        e.start,
                        format!("unclosed element <{}>", e.qname),
                    ));
                }
                Tok::Decl(..) | Tok::DocType => {
                    return Err(Error::new(
                        ErrorKind::Malformed,
                        e.start,
                        "misplaced declaration",
                    ));
                }
            }
        }
    }

    /// Add the element whose start tag `x` has just read.
    fn open(&mut self, x: &Xml<'_>, e: &Elem<'_>, parent: Option<u32>) -> Result<u32> {
        let ns_uri = x.namespace(e)?;
        let ns = self.intern(&ns_uri);
        let default_ns = self.intern(x.resolve_prefix("", e.start)?);
        let mut attrs = Vec::new();
        for (qname, value) in e.attributes()? {
            let (ns, local) = match qname.split_once(':') {
                Some((prefix, local)) => (self.intern(x.resolve_prefix(prefix, e.start)?), local),
                None => (0, qname.as_str()),
            };
            attrs.push(Attr {
                ns,
                local: local.to_owned(),
                value,
            });
        }
        let i = u32::try_from(self.nodes.len()).expect("fewer than 2^32 elements");
        self.nodes.push(Node {
            ns,
            local: e.local.to_owned(),
            default_ns,
            attrs,
            text: None,
            children: Vec::new(),
            at: e.start,
        });
        if let Some(p) = parent {
            self.nodes[p as usize].children.push(i);
        }
        Ok(i)
    }
}
