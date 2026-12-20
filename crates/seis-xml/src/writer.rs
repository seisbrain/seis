//! Writing indented XML, laid out as lxml's ``pretty_print`` does.

use crate::escape::{escape_attribute, escape_text};

/// A character XML does not allow, in the text of an element or the value
/// of an attribute.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{name}: character {character:?} cannot be written in XML")]
pub struct BadCharacter {
    /// The element or attribute.
    pub name: String,
    /// The character.
    pub character: char,
}

/// The attributes of an element without any.
pub const NONE: [(&str, &str); 0] = [];

/// An element whose end tag is not written yet. Its start tag is left open
/// until its first child.
struct Open {
    /// Where it starts in the output.
    mark: usize,
    name: String,
    children: usize,
}

/// A document being written: each element on a line of its own, indented by
/// two spaces for each element around it.
pub struct Writer {
    out: String,
    open: Vec<Open>,
}

impl Writer {
    /// A document that starts with `declaration` (a line).
    #[must_use]
    pub fn new(declaration: &str) -> Self {
        Self {
            out: declaration.to_owned(),
            open: Vec::new(),
        }
    }

    /// The number of open elements.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.open.len()
    }

    /// A start tag, up to its last attribute, as a child of the open element.
    fn tag<N: AsRef<str>, V: AsRef<str>>(
        &mut self,
        name: &str,
        attributes: &[(N, V)],
    ) -> Result<(), BadCharacter> {
        let depth = self.depth();
        if let Some(parent) = self.open.last_mut() {
            if parent.children == 0 {
                self.out.push_str(">\n");
            }
            parent.children += 1;
        }
        self.indent(depth);
        self.out.push('<');
        self.out.push_str(name);
        for (attribute, value) in attributes {
            let attribute = attribute.as_ref();
            self.out.push(' ');
            self.out.push_str(attribute);
            self.out.push_str("=\"");
            escape_attribute(&mut self.out, value.as_ref()).map_err(bad(attribute))?;
            self.out.push('"');
        }
        Ok(())
    }

    fn indent(&mut self, depth: usize) {
        self.out.extend(std::iter::repeat_n("  ", depth));
    }

    fn end_tag(&mut self, name: &str) {
        self.out.push_str("</");
        self.out.push_str(name);
        self.out.push_str(">\n");
    }

    /// Open an element, which holds what is written until [`Writer::end`].
    pub fn start<N: AsRef<str>, V: AsRef<str>>(
        &mut self,
        name: &str,
        attributes: &[(N, V)],
    ) -> Result<(), BadCharacter> {
        let mark = self.out.len();
        self.tag(name, attributes)?;
        self.open.push(Open {
            mark,
            name: name.to_owned(),
            children: 0,
        });
        Ok(())
    }

    /// End the open element.
    pub fn end(&mut self) {
        let e = self.open.pop().expect("an open element");
        if e.children == 0 {
            self.out.push_str("/>\n");
        } else {
            self.indent(self.depth());
            self.end_tag(&e.name);
        }
    }

    /// End the open element; one without child elements is taken back, as
    /// if it was never started.
    pub fn end_unless_empty(&mut self) {
        let e = self.open.last().expect("an open element");
        if e.children > 0 {
            return self.end();
        }
        self.out.truncate(e.mark);
        self.open.pop();
        if let Some(parent) = self.open.last_mut() {
            parent.children -= 1;
        }
    }

    /// An element without attributes that holds `text` (`None`: an empty
    /// element, ``<name/>``).
    pub fn leaf(&mut self, name: &str, text: Option<&str>) -> Result<(), BadCharacter> {
        self.leaf_with(name, &NONE, text)
    }

    /// [`Writer::leaf`] with attributes.
    pub fn leaf_with<N: AsRef<str>, V: AsRef<str>>(
        &mut self,
        name: &str,
        attributes: &[(N, V)],
        text: Option<&str>,
    ) -> Result<(), BadCharacter> {
        self.tag(name, attributes)?;
        let Some(text) = text else {
            self.out.push_str("/>\n");
            return Ok(());
        };
        self.out.push('>');
        escape_text(&mut self.out, text).map_err(bad(name))?;
        self.end_tag(name);
        Ok(())
    }

    /// The document.
    #[must_use]
    pub fn finish(self) -> String {
        assert!(self.open.is_empty(), "every element is ended");
        self.out
    }
}

/// The error of a character of `name`.
fn bad(name: &str) -> impl FnOnce(char) -> BadCharacter + '_ {
    move |character| BadCharacter {
        name: name.to_owned(),
        character,
    }
}
