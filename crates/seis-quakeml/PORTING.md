# Porting notes: ObsPy's QuakeML reader and writer to Rust

The original is ObsPy 1.5.2's QuakeML 1.2 reader and writer (`obspy/io/quakeml/core.py`: `Unpickler` and `Pickler` with the helpers they call), the setters of the event classes they build (`obspy/core/event/*.py`, `obspy/core/util/attribdict.py`) and lxml's serialisation; LGPL-3.0. Attribution is in `src/lib.rs`. Behaviour not evident from the code was probed through ObsPy's public `read_events` and `Catalog.write`.

## What is ported

| Original | Rust | Python |
|---|---|---|
| `Unpickler._deserialize` and every `_origin`, `_pick`, `_arrival`, `_magnitude`, `_station_magnitude`, `_amplitude`, `_focal_mechanism`, `_moment_tensor`, ... of the basic event description, with `_xpath2obj`'s conversions, `_set_enum`, the event type rules (`null`, `_`, events of other types dropped with ObsPy's warning) and the checks that raise (`Only one CreationInfo allowed.`, non-finite floats, `snr`) | `read::read` into a `store::Store` (one table per class, `schema.rs`) | `seis.io.quakeml._Builder` (frozen ObsPy objects, or plain ones for tables), `seis.io._quakeml_tables.tables_columns` (event tables, without ObsPy), `seis.core._utc.parse_utc` (times as `UTCDateTime` reads text) |
| `Unpickler._extra`: elements and attributes of other namespaces, nested, with their attributes, as ObsPy's `AttribDict`s | `read::Reader::extra` (`store::ExtraItem`) | `_Builder.extra` |
| `Pickler._serialize` and its helpers: element order, the elements always written, the objects left out when empty, `_id` (with its warning for ids that are not QuakeML URIs), number and time formatting, `extra`, the namespace map and its `ns0`, `ns1`, ... prefixes, lxml's pretty print | `write::write` (`pyfmt.rs`: Python's `repr(float)` and `str(UTCDateTime)`) | `seis.io.quakeml._Store` (a store from ObsPy objects, or from the plain ones of event tables and pydantic catalogs, made without ObsPy) |

Events are read in parallel on the current rayon pool when asked (`seis._seis.quakeml.read` asks for documents of 4 MiB or more): a first pass reads `eventParameters` without its events and records each event's byte range, then the events are read in batches of about 1 MiB and the batches' tables appended in document order. The result is identical for any thread count (`src/tests.rs::reads_in_parallel_as_serially`, `tests/io/test_io_quakeml.py::test_parallel_reading_is_deterministic`).

The differential tests read and write every file of ObsPy's `obspy/io/quakeml/tests/data` (`tests/io/test_io_quakeml.py::TestObsPyFiles`): the catalogs equal ObsPy's, with its warnings in its order, and the written bytes are ObsPy's. The files written from event tables and pydantic catalogs are those ObsPy writes of the same events as ObsPy objects (`TestTablesAndPydantic`).

Resource ids: each object's id is bound to it, and the references within an event (arrivals' picks, preferred ids, ...) to the event's object of that id, the last of those that repeat it, as ObsPy's `Event.scope_resource_ids` scopes them (`seis.core._obspy.scope_references`, also used by `seis.core.to_catalog`): references never resolve into another event or catalog (`test_references_stay_in_their_event`).

## Values

- Numbers follow Python's `float()` and `int()` on `str`, exactly for ASCII text (`seis_xml::text`). Times of the forms `UTCDateTime` reads most often are converted in Rust to nanoseconds; every other text (and numbers Rust does not decide, such as non-ASCII digits or integers beyond 64 bits) is kept as text and converted in Python as ObsPy converts it, with its warnings (`_float`, `_int`, `_time` in `seis/io/quakeml.py`).
- Text that Rust leaves to Python is converted in document order, among ObsPy's other warnings (`store::Warning::Deferred`), so the warnings come in ObsPy's order and an error comes where ObsPy raises (`test_warnings_in_obspy_order`).
- Written floats are Python's `repr`: the shortest digits that read back, correctly rounded with halves to even (`pyfmt::repr_f64`, `test_fuzz_floats_as_python`); written times `str(UTCDateTime)` at the time's precision. Values the store's columns do not hold (an integer in a float column, an integer beyond 64 bits, a time precision outside 0 to 9) are written as Python's `str()` of them, as ObsPy writes them (`test_writes_unusual_values_as_obspy`).

## What is left to ObsPy

`seis.io.read_events` and `read_quakeml` read with ObsPy, unchanged, the documents the Rust reader returns `ErrorKind::Unsupported` for (`test_documents_left_to_obspy`, `test_left_to_obspy_or_refused`):

- a document type declaration; encodings other than UTF-8 and ISO-8859-1, and UTF-16 without a byte order mark;
- a root of another QuakeML version than 1.2 (ObsPy reads its BED 1.2 elements, and also keeps them in `extra`, so what it writes of such a catalog is not always readable);
- namespace URIs with characters outside plain URIs (lxml refuses many of them, by rules not ported).

So the Rust writer writes every catalog the Rust reader reads, and what it writes reads back and writes the same bytes (`assert_writes_what_it_reads`, the cargo-fuzz targets). `legacy_obspy=True` reads and writes with ObsPy.

## Differences from ObsPy

| Original | Difference | Reason | Test |
|---|---|---|---|
| `Unpickler._extra` (`el.tag[1:]`) | XML comments and processing instructions inside objects are skipped. | ObsPy raises `TypeError` on any comment inside an element it reads `extra` from (almost every element). | `tests/io/test_io_quakeml.py::test_differences_from_obspy`, `src/tests.rs::finds_event_parameters_as_obspy_does` |
| `Unpickler._extra` (`sub_obj.extra`) | An element of another namespace whose children are all BED elements is an empty `AttribDict`. | ObsPy raises `AttributeError: extra`. | `test_differences_from_obspy` |
| `Unpickler` errors | A document ObsPy refuses raises `ValueError` naming the problem (with its byte offset where the Rust reader refuses it; the errors of values converted in Python are ObsPy's). | ObsPy raises `Exception`, `NotImplementedError`, `TypeError` or lxml's errors. | `test_errors`, `src/tests.rs::errors_name_their_kind_and_place` |
| `Unpickler` warnings | A document refused for a structural error (two creation infos, ...) raises without the warnings ObsPy gives before reaching the error. | The Rust reader stops at the error; its warnings are given only for documents it reads. | `test_reads_as_obspy_in_odd_cases` |
| `Unpickler._value` (`UTCDateTime`) | A time with a space and a time zone (`2020-01-01 12:00:00-05:00`) is read as the time it says (17:00). | ObsPy drops it with a warning, or reads the zone as seconds (`12:00-08` as 12:00:08). | `test_differences_from_obspy` |
| `Unpickler._value` | The errors of an absent quantity are an empty `QuantityError` where ObsPy may hold `None`. | Built as the other objects' errors; ObsPy's objects compare equal either way. | `TestObsPyFiles::test_reads_as_obspy` |
| `Pickler._str` | A required element whose value is `None` (an `Arrival`'s `pickID` or `phase`) is written empty; an event without a resource id is written without `publicID`. | ObsPy writes the text `None`, which reads back as a string, and raises `AttributeError` for the event. | `src/tests.rs::writes_required_elements_empty` |
| `Pickler._principal_axes` | A `PrincipalAxes` with an axis of `None` writes the other axes. | ObsPy raises `AttributeError`. | `test_differences_from_obspy` |
| `Pickler._get_namespace_map` | Prefixes for the namespaces of `extra` (`ns0`, `ns1`, ...) are numbered in order of first use in the catalog. | ObsPy numbers them in the order of a Python `set`, which can change from one process to the next; with one such namespace (the usual case) the output is the same. Namespaces declared on an extra element itself are declared on the root, where lxml keeps them on the element. | `TestObsPyFiles::test_writes_as_obspy`, `test_writes_extra_as_obspy` |
| libxml2's depth limit (without `huge_tree`) | Elements nest at most 256 deep inside an event or `eventParameters`; there is no other limit on sizes or counts. | Bounds the reader's work per element; libxml2's limit counts the levels of the whole document. | `src/tests.rs::refuses_what_obspy_refuses` |
