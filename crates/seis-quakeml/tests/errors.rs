//! The whole text of the reader's errors, most of them from its XML layer:
//! what `seis.io` shows for a broken document.

use seis_quakeml::read;

/// The start and the end of a document (`{H}` and `{T}` below).
const HEAD: &str = "<q:quakeml xmlns='http://quakeml.org/xmlns/bed/1.2' xmlns:q='http://quakeml.org/xmlns/quakeml/1.2'><eventParameters>";
const TAIL: &str = "</eventParameters></q:quakeml>";

#[test]
fn error_messages() {
    let cases = [
        (
            "no XML",
            "x",
            "malformed XML: text before the root element (at byte 1)",
        ),
        (
            "an entity",
            "{H}&bogus;{T}",
            "malformed XML: undefined entity &bogus; (at byte 116)",
        ),
        (
            "a character reference",
            "{H}&#1;{T}",
            "malformed XML: character '\\u{1}' not allowed (at byte 116)",
        ),
        (
            "a bad reference",
            "{H}&#xZZ;{T}",
            "malformed XML: invalid character reference: invalid digit found in string (at byte 116)",
        ),
        (
            "a character",
            "{H}\u{1}{T}",
            "malformed XML: a character not allowed in XML (at byte 116)",
        ),
        (
            "an undeclared prefix",
            "{H}<p:x/>{T}",
            "malformed XML: undeclared namespace prefix \"p\" (at byte 116)",
        ),
        (
            "a mismatched end tag",
            "{H}<a></b>{T}",
            "malformed XML: ill-formed document: expected `</a>`, but `</b>` was found (at byte 119)",
        ),
        (
            "an unclosed element",
            "{H}<a>",
            "malformed XML: unclosed element <eventParameters> (at byte 99)",
        ),
        (
            "a repeated attribute",
            "{H}<a b='1' b='2'/>{T}",
            "malformed XML: position 8: duplicated attribute, previous declaration at position 2 (at byte 116)",
        ),
        (
            "a repeated namespaced attribute",
            "{H}<a xmlns:p='u' xmlns:q='u' p:a='1' q:a='2'/>{T}",
            "malformed XML: attribute \"a\" in \"u\" repeated (at byte 116)",
        ),
        (
            "attributes without white space",
            "{H}<a b='1'c='2'/>{T}",
            "malformed XML: attributes not separated by white space (at byte 116)",
        ),
        (
            "'<' in an attribute",
            "{H}<a b='<'/>{T}",
            "malformed XML: '<' in an attribute value (at byte 116)",
        ),
        (
            "an entity in an attribute",
            "{H}<a b='&bogus;'/>{T}",
            "malformed XML: at 1..6: unrecognized entity `bogus` (at byte 116)",
        ),
        (
            "a name",
            "{H}<1a/>{T}",
            "malformed XML: invalid name \"1a\" (at byte 116)",
        ),
        (
            "a qualified name",
            "{H}<a:b:c xmlns:a='u'/>{T}",
            "malformed XML: invalid name \"a:b:c\" (at byte 116)",
        ),
        (
            "a reserved prefix",
            "{H}<a xmlns:xml='urn:x'/>{T}",
            "malformed XML: namespace declaration xmlns:xml=\"urn:x\" not allowed (at byte 116)",
        ),
        (
            "an empty namespace",
            "{H}<a xmlns:p=''/>{T}",
            "malformed XML: namespace declaration xmlns:p=\"\" not allowed (at byte 116)",
        ),
        (
            "a namespace that is not a plain URI",
            "{H}<a xmlns:p='a b'/>{T}",
            "unsupported QuakeML: namespace \"a b\" with characters outside plain URIs (at byte 116)",
        ),
        (
            "']]>' in text",
            "{H}]]>{T}",
            "malformed XML: ']]>' in character data (at byte 116)",
        ),
        (
            "a processing instruction",
            "{H}<?XmL x?>{T}",
            "malformed XML: a processing instruction named xml (at byte 116)",
        ),
        (
            "a misplaced declaration",
            "{H}<a><?xml version='1.0'?></a>{T}",
            "malformed XML: misplaced declaration (at byte 99)",
        ),
        (
            "a comment",
            "{H}<!-- a -- b -->{T}",
            "malformed XML: ill-formed document: forbidden string `--` was found in a comment (at byte 123)",
        ),
        (
            "an XML declaration",
            "<?xml version='1.0' foo='1'?>{H}{T}",
            "malformed XML: malformed XML declaration (at byte 0)",
        ),
        (
            "a document type",
            "<!DOCTYPE x>{H}{T}",
            "unsupported QuakeML: a document type declaration (at byte 12)",
        ),
        (
            "content after the root",
            "{H}{T}<a/>",
            "malformed XML: content after the root element (at byte 150)",
        ),
        (
            "text after the root",
            "{H}{T}x",
            "malformed XML: content after the root element (at byte 147)",
        ),
        (
            "another root",
            "<a/>",
            "not QuakeML: the root is not a quakeml element of a QuakeML namespace (at byte 0)",
        ),
        (
            "an encoding",
            "<?xml version='1.0' encoding='utf-7'?>{H}{T}",
            "unsupported QuakeML: encoding \"utf-7\" is not supported (at byte 0)",
        ),
        (
            "another version's namespace",
            "<q:quakeml xmlns:q='http://quakeml.org/xmlns/quakeml/1.1'/>",
            "unsupported QuakeML: QuakeML of namespace \"http://quakeml.org/xmlns/quakeml/1.1\" (at byte 0)",
        ),
        (
            "an element given twice",
            "{H}<event><creationInfo/><creationInfo/></event>{T}",
            "invalid QuakeML: Only one CreationInfo allowed. (at byte 116)",
        ),
        (
            "an unclosed event",
            "{H}<event><a>",
            "malformed XML: ill-formed document: start tag not closed: `</event>` not found before end of input (at byte 0)",
        ),
    ];
    for (what, body, want) in cases {
        let text = body.replace("{H}", HEAD).replace("{T}", TAIL);
        for parallel in [false, true] {
            let error = read(text.as_bytes(), parallel).unwrap_err();
            assert_eq!(error.to_string(), want, "{what}");
        }
    }
}
