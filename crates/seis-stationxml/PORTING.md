# Porting notes: ObsPy's StationXML reader and writer to Rust

The original is ObsPy 1.5.2's FDSN StationXML reader (`obspy/io/stationxml/core.py`: `_read_stationxml`, `_read_network`, `_read_station`, `_read_channel`, `_read_response`, `_read_response_stage`, `_read_floattype`, `_read_floattype_list`, `_tag2obj`, `_attr2obj` and the helpers they call), the setters of the objects it builds (`obspy/core/inventory/*.py`, `obspy/core/util/obspy_types.py`) and `Response._attempt_to_fix_units`; LGPL-3.0. Attribution is in `src/lib.rs`. Behaviour not evident from the code was probed through ObsPy's public `read_inventory`.

## What is ported

| Original | Rust | Python |
|---|---|---|
| Codes, epochs, coordinates, azimuth, dip and sample rate of networks, stations and channels; ObsPy's dropping of channels without complete coordinates (with its warning) and skipping of channels without attributes | `parse::parse`, `model::Document` | `seis.inventory._inventory._Source` |
| Every response as ObsPy reads it: sensitivity, instrument polynomial, stages of every type with ObsPy's precedence (poles and zeros, coefficients, response list, FIR, polynomial), gains, decimations, units after `_attempt_to_fix_units` | `parse::parse`, `model::Response` | |
| ObsPy's checks that raise while reading (codes, station coordinates and site, bounded values such as `Latitude`, stage numbers, transfer function types, e-mail and phone patterns, negative counts and comment ids, operators without an agency, identifiers, data availability, numbers in lists, calibration dates) | `parse.rs` (`ErrorKind::Invalid`) | `read_inventory` falls back to ObsPy, which raises its own error |
| The response columns `seis.inventory._compile.compile_responses` builds from ObsPy `Response` objects | `compile::compile` (for `compile::compilable` responses) | `seis.inventory._compile.compile_any` |
| `Inventory.get_response`'s epoch match (inclusive, open ends, first match wins, `UTCDateTime` comparison at microsecond precision) | `index::Index` | `_View.finder` |

Everything else in a document (descriptions, comments, equipment, operators, extra namespaces, ...) is checked where ObsPy warns or raises, and built by ObsPy's own reader functions on the XML of the network, station or channel concerned (`lib.rs::fragment`) when the inventory's ObsPy objects are first used.

Stations are read in parallel on the current rayon pool when asked (`seis._seis.stationxml.parse` asks for documents of 4 MiB or more): a first pass reads the networks and records the byte range and namespace bindings of each station, then each station is read on its own. The result is identical for any thread count; on an error the document is read again sequentially, so that the error reported is the first in document order (`src/tests.rs::parallel_errors_are_the_first_in_order`, `tests/roundtrip.rs`, `tests/inventory/test_inventory_stationxml_bindings.py::test_thread_count_does_not_change_the_document`).

## Writing

`write::write` is not a port. ObsPy's writer (`_write_stationxml`) writes a new document from its objects; this one writes the text of the document that was read, or of some of its networks, stations and channels, so everything the file says is kept: the schema version, comments, elements of other namespaces, uncertainties, the digits of the numbers. Cut out are the networks, stations and channels that are not asked for, and channels ObsPy's reader drops. Elements out of the order of the FDSN schema, which ObsPy's reader accepts, are put into it (`write::children_of`, the sequences of `fdsn-station-1.2.xsd`; those of 1.0 and 1.1 are in the same order); elements the schema does not have stay behind the element before them. The output is UTF-8.

`write::write_new` writes networks, stations and channels with coordinates only (a channel table) with the elements, attributes, numbers and dates of ObsPy's writer (`src/tests.rs::writes_new_documents_as_obspy`).

| Check | Test |
|---|---|
| what is written reads as before, whole and in part, with elements in any order | `tests/roundtrip.rs`, and the fuzz targets |
| ObsPy reads the same inventory from the file seis writes as from the original, for ObsPy's StationXML test files and selections of them | `tests/inventory/test_inventory_write.py::TestObsPyFiles` |
| the channel table read from a file is the one of ObsPy's inventory | `TestObsPyFiles::test_tables` |
| valid files stay valid, and shuffled ones become valid, by the FDSN schemas 1.0, 1.1 and 1.2 | `TestObsPyFiles::test_whole`, `test_orders_elements_as_the_schema` |

## Values

- Numbers follow Python's `float()` and `int()` on `str` (underscores, `inf`, `nan`, surrounding whitespace), exactly for ASCII text (`crates/seis-xml/src/text.rs`). Element text follows lxml's `element.text` (the text before the first child node; CDATA and references included).
- Dates `YYYY-MM-DD` and `YYYY-MM-DDThh:mm:ss[.ffffff][Z]` are converted in Rust to nanoseconds as `UTCDateTime` converts them (`crates/seis-xml/src/date.rs`, checked against `UTCDateTime` in `test_inventory_stationxml_bindings.py::test_dates_like_utcdatetime`); every other form is left as text and converted by Python with `UTCDateTime`, with `_attr2obj`'s rule (`None` when it raises).
- `-0.0` in a pole or zero is read as `+0.0` (ObsPy's `real or 0`).

## Strictness: what is left to ObsPy

The reader never guesses. Where ObsPy would warn, or where its outcome depends on something this reader does not reproduce, the reader returns `ErrorKind::Unsupported` and `seis.read_inventory` reads the document with ObsPy (`src/tests.rs::unsupported_left_to_obspy`):

- encodings other than UTF-8, ISO-8859-1 (and its aliases) and ASCII; UTF-16; XML 1.1; documents with a DTD;
- a root in another StationXML namespace than `http://www.fdsn.org/xml/station/1` (ObsPy reads none of its elements);
- values ObsPy warns about and drops (`_read_floattype` on text that is not a number, or NaN);
- non-ASCII numbers (Python's Unicode digits and whitespace), integers beyond 64 bits;
- transfer function types with non-ASCII text;
- poles and zeros without a `NormalizationFactor` (ObsPy 1.5 calculates one with numpy, or raises for digital stages), and NaN in coefficient lists (ObsPy raises);
- `Comment` ids beyond 64 bits (ObsPy raises for negative ones), and comments, processing instructions or elements without a namespace inside an element of another namespace (ObsPy's `_read_extra` raises).

`seis.read_inventory` also leaves to ObsPy: documents with an identifier or `sourceID` that is not a URI, which the reader reads and notes (`Document::not_uris`) and ObsPy warns of; other formats and levels, URLs, several files, archives, and StationXML without `schemaVersion` when the format is detected (ObsPy's detection refuses it).

## Leniency: what lxml refuses and this reader reads

The reader checks well-formedness as lxml does for everything it reads or skips: matching tags; names (ASCII characters, the first character, one `:` at most); attributes (white space between them, no `<`, no duplicates, also after namespace resolution); namespace declarations (declared prefixes, the reserved `xml` and `xmlns` prefixes and namespaces, no empty namespace for a prefix); references; comments; processing instructions; `]]>` in character data; nesting (at most 256 elements, as in lxml without `huge_tree`; `src/tests.rs::nesting_is_limited_as_lxml_limits_it`); characters (one pass over the document); the prolog and the epilog (`src/tests.rs::malformed_and_not_stationxml`, `allowed_characters`). It is not a validating parser. What it does not check: non-ASCII characters in names (lxml refuses a few, such as `×`), and lxml's limit on the size of text nodes (10 MB, without `huge_tree`). Such documents are read here and refused by ObsPy, as are those with an e-mail address that has a combining mark Rust takes for a letter and Python's `\w` does not (`text::py_email`) (`tests/inventory/test_inventory_read.py::test_leniency_is_documented`); building the ObsPy objects of the part concerned then raises lxml's error.

## Deviations

None in values: a document is read either as ObsPy reads it or not at all. The differences of the lazy inventory (when warnings and errors about parts the reader does not keep are raised) are documented in `docs/about/inventory.qmd`.

`seis.io.read_stations` reads the channel table from the document without ObsPy and checks less of it: a file without `Source` or `Created`, or with dates that the table does not hold and that are no times, gives its table, where ObsPy refuses the file. Times are read by `seis.core._utc.parse_utc`, so a date with a space instead of the `T` and a time zone (`2020-01-01 12:00:00-05:00`, which the schema does not allow) is read in its zone, where ObsPy gives no date (`crates/seis-quakeml/PORTING.md`).
