//! The whole text of the reader's errors, most of them from its XML layer:
//! what `seis.io` shows for a broken document.

use seis_stationxml::read;

/// The start and the end of a document (`{H}` and `{T}` below).
const HEAD: &str = "<FDSNStationXML xmlns='http://www.fdsn.org/xml/station/1'>";
const TAIL: &str = "</FDSNStationXML>";

#[test]
fn error_messages() {
    let cases = [
        ("no XML", "x", "malformed XML: no root element (at byte 0)"),
        (
            "an entity",
            "{H}&bogus;{T}",
            "malformed XML: undefined entity &bogus; (at byte 58)",
        ),
        (
            "a character reference",
            "{H}&#1;{T}",
            "malformed XML: character '\\u{1}' not allowed (at byte 58)",
        ),
        (
            "a bad reference",
            "{H}&#xZZ;{T}",
            "malformed XML: invalid character reference: invalid digit found in string (at byte 58)",
        ),
        (
            "a character",
            "{H}\u{1}{T}",
            "malformed XML: a character not allowed in XML (at byte 58)",
        ),
        (
            "an undeclared prefix",
            "{H}<p:x/>{T}",
            "malformed XML: undeclared namespace prefix \"p\" (at byte 58)",
        ),
        (
            "a mismatched end tag",
            "{H}<a></b>{T}",
            "malformed XML: ill-formed document: expected `</a>`, but `</b>` was found (at byte 61)",
        ),
        (
            "an unclosed element",
            "{H}<a>",
            "malformed XML: unclosed element <a> (at byte 58)",
        ),
        (
            "a repeated attribute",
            "{H}<a b='1' b='2'/>{T}",
            "malformed XML: position 8: duplicated attribute, previous declaration at position 2 (at byte 58)",
        ),
        (
            "a repeated namespaced attribute",
            "{H}<a xmlns:p='u' xmlns:q='u' p:a='1' q:a='2'/>{T}",
            "malformed XML: attribute \"a\" in \"u\" repeated (at byte 58)",
        ),
        (
            "attributes without white space",
            "{H}<a b='1'c='2'/>{T}",
            "malformed XML: attributes not separated by white space (at byte 58)",
        ),
        (
            "'<' in an attribute",
            "{H}<a b='<'/>{T}",
            "malformed XML: '<' in an attribute value (at byte 58)",
        ),
        (
            "an entity in an attribute",
            "{H}<a b='&bogus;'/>{T}",
            "malformed XML: at 1..6: unrecognized entity `bogus` (at byte 58)",
        ),
        (
            "a name",
            "{H}<1a/>{T}",
            "malformed XML: invalid name \"1a\" (at byte 58)",
        ),
        (
            "a qualified name",
            "{H}<a:b:c xmlns:a='u'/>{T}",
            "malformed XML: invalid name \"a:b:c\" (at byte 58)",
        ),
        (
            "a reserved prefix",
            "{H}<a xmlns:xml='urn:x'/>{T}",
            "malformed XML: namespace declaration xmlns:xml=\"urn:x\" not allowed (at byte 58)",
        ),
        (
            "an empty namespace",
            "{H}<a xmlns:p=''/>{T}",
            "malformed XML: namespace declaration xmlns:p=\"\" not allowed (at byte 58)",
        ),
        (
            "a namespace that is not a plain URI",
            "{H}<a xmlns:p='a b'/>{T}",
            "unsupported StationXML: namespace \"a b\" with characters outside plain URIs (at byte 58)",
        ),
        (
            "']]>' in text",
            "{H}]]>{T}",
            "malformed XML: ']]>' in character data (at byte 58)",
        ),
        (
            "a processing instruction",
            "{H}<?XmL x?>{T}",
            "malformed XML: a processing instruction named xml (at byte 58)",
        ),
        (
            "a misplaced declaration",
            "{H}<a><?xml version='1.0'?></a>{T}",
            "malformed XML: misplaced declaration (at byte 58)",
        ),
        (
            "a comment",
            "{H}<!-- a -- b -->{T}",
            "malformed XML: ill-formed document: forbidden string `--` was found in a comment (at byte 65)",
        ),
        (
            "an XML declaration",
            "<?xml version='1.0' foo='1'?>{H}{T}",
            "malformed XML: malformed XML declaration (at byte 0)",
        ),
        (
            "a document type",
            "<!DOCTYPE x>{H}{T}",
            "unsupported StationXML: DTDs are not supported (at byte 0)",
        ),
        (
            "content after the root",
            "{H}{T}<a/>",
            "malformed XML: content after the root element (at byte 75)",
        ),
        (
            "text after the root",
            "{H}{T}x",
            "malformed XML: content after the root element (at byte 75)",
        ),
        (
            "another root",
            "<a/>",
            "not StationXML: the root is not an FDSNStationXML element of FDSN's namespace (at byte 0)",
        ),
        (
            "an encoding",
            "<?xml version='1.0' encoding='utf-7'?>{H}{T}",
            "unsupported StationXML: encoding \"utf-7\" is not supported (at byte 0)",
        ),
        (
            "another version's namespace",
            "<FDSNStationXML xmlns='http://www.fdsn.org/xml/station/2'/>",
            "unsupported StationXML: namespace \"http://www.fdsn.org/xml/station/2\" (at byte 0)",
        ),
        (
            "a missing code",
            "{H}<Network/>{T}",
            "invalid StationXML: <Network> without code (at byte 58)",
        ),
        (
            "a comment in an extension",
            "{H}<a:b xmlns:a='u'><!-- c --></a:b>{T}",
            "unsupported StationXML: a comment, processing instruction or element without a namespace in an extension (at byte 58)",
        ),
        (
            "the version of XML",
            "<?xml version='1.1'?>{H}{T}",
            "unsupported StationXML: XML version other than 1.0 (at byte 0)",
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
