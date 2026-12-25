//! The whole text of the reader's errors: what `seis.io` shows for a broken
//! document. (The other messages of the XML layer, which StationXML's reader
//! has too, are in `crates/seis-stationxml/tests/errors.rs`.)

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
            "a misplaced declaration",
            "{H}<a><?xml version='1.0'?></a>{T}",
            "malformed XML: misplaced declaration (at byte 99)",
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
