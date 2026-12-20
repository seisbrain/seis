//! Tests of the reader with a small format; the StationXML and QuakeML
//! crates test it on their documents.

use std::borrow::Cow;

use crate::reader::xml_decl;
use crate::{
    Binding, Elem, Format, MAX_DEPTH, NONE, Tok, Writer, Xml, XmlError, check_document, decode,
    xml_char,
};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Malformed,
    Unsupported,
}

impl std::fmt::Display for Kind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Malformed => "malformed XML",
            Self::Unsupported => "unsupported test",
        })
    }
}

impl Format for Kind {
    const MALFORMED: Self = Self::Malformed;
    const UNSUPPORTED: Self = Self::Unsupported;
    const NAMESPACE: &'static str = "urn:own";
}

type Result<T> = crate::Result<T, Kind>;

/// The first element of `text` and its reader.
fn open(text: &str) -> (Xml<'_, Kind>, Elem<'_, Kind>) {
    let mut x = Xml::new(text);
    match x.token() {
        Ok(Tok::Start(e)) => (x, e),
        other => panic!("{other:?}"),
    }
}

/// Read every token of `text`.
fn drain(text: &str) -> Result<()> {
    let mut x = Xml::<Kind>::new(text);
    while !matches!(x.token()?, Tok::Eof) {}
    Ok(())
}

#[test]
fn errors_name_the_kind_and_the_place() {
    let e = XmlError::new(Kind::Unsupported, 7, "a thing");
    assert_eq!(e.to_string(), "unsupported test: a thing (at byte 7)");
}

#[test]
fn elements_have_names_namespaces_and_attributes() {
    let text = "<a xmlns='urn:own' xmlns:p='urn:p' b='1&lt;' p:b='2'><p:c/><d/></a>";
    let (mut x, a) = open(text);
    assert!(a.own && a.is("a") && !a.is("b") && !a.empty);
    assert_eq!((a.start, &text[..a.tag_end]), (0, &text[..53]));
    assert_eq!(a.attr("b").unwrap().as_deref(), Some("1<"));
    assert_eq!(a.attr("c").unwrap(), None);
    assert_eq!(a.attr_count().unwrap(), 2);
    let attributes = a.attributes().unwrap();
    assert_eq!(attributes[1], ("p:b".to_string(), "2".to_string()));
    assert_eq!(x.namespace(&a).unwrap(), "urn:own");
    let bindings = [("", "urn:own"), ("p", "urn:p")].map(|(p, u)| Binding {
        prefix: p.into(),
        uri: u.into(),
    });
    assert_eq!(x.bindings(), bindings);
    assert!(x.outer_bindings().is_empty());
    let mut seen = Vec::new();
    let (end, nodes) = x
        .children(&a, |x, c| {
            seen.push((c.qname, c.local, c.own, x.namespace(&c)?));
            x.skip(&c)
        })
        .unwrap();
    assert_eq!((end, nodes), (text.len(), 2));
    let want = [
        ("p:c", "c", false, "urn:p".to_string()),
        ("d", "d", true, "urn:own".to_string()),
    ];
    assert_eq!(seen, want);
    // Part of a document, at its offset and with the bindings around it.
    let mut part = Xml::<Kind>::part("<p:c/>", 53, bindings.to_vec(), 1);
    let Tok::Start(c) = part.token().unwrap() else {
        panic!("a start tag")
    };
    assert_eq!((c.start, c.tag_end, c.empty), (53, 59, true));
    assert_eq!(part.resolve_prefix("p", 0).unwrap(), "urn:p");
    assert_eq!(part.resolve_prefix("xml", 0).unwrap().len(), 36);
    assert!(part.resolve_prefix("q", 0).is_err());
}

#[test]
fn text_is_what_precedes_the_first_child() {
    for (inner, want) in [
        ("", None),
        ("x", Some("x")),
        ("x&amp;<![CDATA[<y>]]>&#65;", Some("x&<y>A")),
        ("x\r\ny", Some("x\ny")),
        ("x<b>y</b>z", Some("x")),
        ("x<!-- c -->z", Some("x")),
        ("<b/>z", None),
    ] {
        let text = format!("<a xmlns='urn:own'>{inner}</a>");
        let (mut x, a) = open(&text);
        assert_eq!(x.text(&a).unwrap().as_deref(), want, "{inner}");
        assert!(matches!(x.token(), Ok(Tok::Eof)));
    }
    let (mut x, a) = open("<a/>");
    assert_eq!(x.text(&a).unwrap(), None);
    assert_eq!(x.children(&a, |_, _| Ok(())).unwrap(), (4, 0));
}

#[test]
fn skipping_checks_elements_or_only_their_tags() {
    let text = "<a xmlns='urn:own'><b><c/><d>x</d></b><b/></a>";
    for raw in [false, true] {
        let (mut x, a) = open(text);
        let skipped = x.children(&a, |x, b| if raw { x.skip_raw(&b) } else { x.skip(&b) });
        assert_eq!(skipped.unwrap(), (text.len(), 2));
    }
    // An undeclared prefix is found, or left for when it is read again.
    let (mut x, a) = open("<a><p:b/></a>");
    assert!(x.skip_raw(&a).is_ok());
    let (mut x, a) = open("<a xmlns='urn:own'><p:b/></a>");
    assert_eq!(x.skip(&a).unwrap_err().kind, Kind::Malformed);
    // A comment or an element without a namespace in an extension.
    for text in [
        "<p:a xmlns:p='u'><!-- c --></p:a>",
        "<p:a xmlns:p='u'><b/></p:a>",
    ] {
        let (mut x, a) = open(text);
        assert_eq!(x.skip(&a).unwrap_err().kind, Kind::Unsupported);
    }
}

#[test]
fn malformed_documents_are_refused() {
    for text in [
        "<a></b>",
        "<a b='1' b='1'/>",
        "<a b='1'c='1'/>",
        "<a b='<'/>",
        "<a b='&x;'/>",
        "<a b='&#1;'/>",
        "<a p:b='1'/>",
        "<a xmlns:p='u' xmlns:q='u' p:b='1' q:b='1'/>",
        "<a xmlns:p=''/>",
        "<a xmlns:xmlns='u'/>",
        "<a xmlns:p='http://www.w3.org/XML/1998/namespace'/>",
        "<1a/>",
        "<a$/>",
        "<a:/>",
        "<a:b:c xmlns:a='u'/>",
        "<a:1 xmlns:a='u'/>",
        "<a>]]></a>",
        "<a>&x;</a>",
        "<a>&#xZ;</a>",
        "<a>&#2;</a>",
        "<a><?xMl x?></a>",
        "<?xml version='2.0'?><a/>",
    ] {
        assert_eq!(drain(text).unwrap_err().kind, Kind::Malformed, "{text}");
    }
    for uri in ["a b", "a%2", "a#b#c", "é"] {
        let text = format!("<a xmlns:p='{uri}'/>");
        assert_eq!(drain(&text).unwrap_err().kind, Kind::Unsupported, "{text}");
    }
    assert!(
        drain("<?xml version='1.0'?><!DOCTYPE a><a xmlns:p='a%20b#c'>&gt;&apos;&quot;</a>").is_ok()
    );
    // Where an element ends early, or holds a declaration.
    for text in [
        "<a>",
        "<a><b/>",
        "<a>x<!-- c -->",
        "<a><?xml version='1.0'?></a>",
    ] {
        let (mut x, a) = open(text);
        assert!(x.text(&a).is_err(), "{text}");
        let (mut x, a) = open(text);
        assert!(x.skip(&a).is_err(), "{text}");
    }
}

#[test]
fn declarations_follow_xml_1() {
    let want = Some(("1.0", Some("UTF-8")));
    assert_eq!(xml_decl(r#"xml version="1.0" encoding="UTF-8""#), want);
    assert_eq!(
        xml_decl("xml version='1.1' standalone='no' "),
        Some(("1.1", None))
    );
    for decl in [
        "xml",
        r#"xml version="1.""#,
        r#"xml version="1.0"encoding="UTF-8""#,
        r#"xml encoding="UTF-8" version="1.0""#,
        r#"xml version="1.0" encoding="1x""#,
        r#"xml version="1.0" encoding="a b""#,
        r#"xml version="1.0" standalone="maybe""#,
        r#"xml version="1.0" x="1""#,
    ] {
        assert_eq!(xml_decl(decl), None, "{decl}");
    }
}

#[test]
fn characters_xml_allows() {
    assert!(check_document::<Kind>("\t\r\n é\u{fffd}\u{10000}").is_ok());
    for (c, at) in [
        ('\u{0}', 3),
        ('\u{1f}', 3),
        ('\u{fffe}', 3),
        ('\u{ffff}', 3),
    ] {
        assert!(!xml_char(c));
        let e = check_document::<Kind>(&format!("abc{c}")).unwrap_err();
        assert_eq!((e.kind, e.position), (Kind::Malformed, at), "{c:?}");
    }
    // Past the first block that is looked at.
    let e = check_document::<Kind>(&format!("{}\u{1}", "a".repeat(5000))).unwrap_err();
    assert_eq!(e.position, 5000);
    assert!(xml_char('\n') && xml_char('\u{e000}'));
}

#[test]
fn documents_are_decoded_by_their_declaration() {
    let text = |bytes: &[u8]| decode::<Kind>(bytes).map(Cow::into_owned);
    let kind = |bytes: &[u8]| text(bytes).unwrap_err().kind;
    assert_eq!(text(b"\xef\xbb\xbf<a/>").unwrap(), "<a/>");
    assert_eq!(text("é".as_bytes()).unwrap(), "é");
    let latin = b"<?xml version='1.0' encoding = \"Latin-1\"?><a>\xe9</a>";
    assert!(text(latin).unwrap().ends_with("<a>é</a>"));
    let ascii = b"<?xml version='1.0' encoding='latin1'?><a/>";
    assert!(matches!(decode::<Kind>(ascii), Ok(Cow::Borrowed(_))));
    assert_eq!(kind(b"\xff\xfe<\0"), Kind::Unsupported);
    assert_eq!(kind(b"<?xml encoding='utf-7'?>"), Kind::Unsupported);
    assert_eq!(kind(b"<?xml encoding='ascii'?>\xe9"), Kind::Unsupported);
    assert_eq!(kind(b"\xef\xbb\xbf\xef\xbb\xbf<a/>"), Kind::Malformed);
    assert_eq!(text(b"ab\xe9").unwrap_err().position, 2);
}

#[test]
fn elements_nest_as_deep_as_lxml_reads() {
    let nested = |n| format!("{}{}", "<a>".repeat(n), "</a>".repeat(n));
    assert!(drain(&nested(MAX_DEPTH)).is_ok());
    let deep = nested(MAX_DEPTH + 1);
    let e = drain(&deep).expect_err("too deep");
    assert_eq!((e.kind, e.position), (Kind::Malformed, 3 * MAX_DEPTH));
    // A part of a document counts the elements around it.
    let mut x = Xml::<Kind>::part("<a><b/></a>", 10, Vec::new(), MAX_DEPTH - 1);
    assert!(matches!(x.token(), Ok(Tok::Start(_))));
    assert_eq!(x.token().expect_err("too deep").position, 13);
}

#[test]
fn writes_indented_elements() {
    let mut w = Writer::new("<?xml?>\n");
    w.start("a", &[("x", "1\"\n"), ("y", "")]).expect("text");
    w.start("gone", &NONE).expect("text");
    w.end_unless_empty();
    w.start("b", &NONE).expect("text");
    w.leaf("c", Some("<&>")).expect("text");
    w.leaf("c", Some("")).expect("text");
    w.leaf_with("c", &[("z", "2")], None).expect("text");
    assert_eq!(w.depth(), 2);
    w.end_unless_empty();
    w.start("d", &NONE).expect("text");
    w.end();
    w.end();
    let want = "<?xml?>\n<a x=\"1&quot;&#10;\" y=\"\">\n  <b>\n    <c>&lt;&amp;&gt;</c>\n    \
                <c></c>\n    <c z=\"2\"/>\n  </b>\n  <d/>\n</a>\n";
    assert_eq!(w.finish(), want);
    // Nothing left in an element: as if nothing was started in it.
    let mut w = Writer::new("");
    w.start("a", &NONE).expect("text");
    w.start("gone", &NONE).expect("text");
    w.end_unless_empty();
    w.end();
    assert_eq!(w.finish(), "<a/>\n");
    let mut w = Writer::new("");
    let e = w.leaf("a", Some("\u{1}")).expect_err("a control character");
    assert_eq!(
        e.to_string(),
        "a: character '\\u{1}' cannot be written in XML"
    );
    let e = w.start("a", &[("b", "\0")]).expect_err("NUL");
    assert_eq!((&*e.name, e.character), ("b", '\0'));
}
