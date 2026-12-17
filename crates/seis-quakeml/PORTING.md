# Porting notes: ObsPy's QuakeML reader and writer to Rust

The original is ObsPy 1.5.2's QuakeML 1.2 reader and writer (`obspy/io/quakeml/core.py`: `Unpickler` and `Pickler` with the helpers they call), the setters of the event classes they build (`obspy/core/event/*.py`, `obspy/core/util/attribdict.py`) and lxml's serialisation; LGPL-3.0. Attribution is in `src/lib.rs`. Behaviour not evident from the code was probed through ObsPy's public `read_events` and `Catalog.write`.

## What is ported

| Original | Rust | Python |
|---|---|---|
| `Unpickler._deserialize` and every `_origin`, `_pick`, `_arrival`, `_magnitude`, `_station_magnitude`, `_amplitude`, `_focal_mechanism`, `_moment_tensor`, ... of the basic event description, with `_xpath2obj`'s conversions, `_set_enum`, the event type rules (`null`, `_`, events of other types dropped with ObsPy's warning) and the checks that raise (`Only one CreationInfo allowed.`, non-finite floats, `snr`) | `read::read` into a `store::Store` (one table per class, `schema.rs`) | `seis.io.quakeml._Builder` (frozen ObsPy objects), `seis.io._quakeml_tables.tables_columns` (event tables, no objects) |
| `Unpickler._extra`: elements and attributes of other namespaces, nested, with their attributes, as ObsPy's `AttribDict`s | `read::Reader::extra` (`store::ExtraItem`) | `_Builder.extra` |
| `Pickler._serialize` and its helpers: element order, the elements always written, the objects left out when empty, `_id` (with its warning for ids that are not QuakeML URIs), number and time formatting, `extra`, the namespace map and its `ns0`, `ns1`, ... prefixes, lxml's pretty print | `write::write` (`pyfmt.rs`: Python's `repr(float)` and `str(UTCDateTime)`) | `seis.io.quakeml._Store` (a store from ObsPy objects) |

Events are read in parallel on the current rayon pool when asked (`seis._seis.quakeml.read` asks for documents of 4 MiB or more): a first pass reads `eventParameters` without its events and records each event's byte range, then the events are read in batches of about 1 MiB and the batches' tables appended in document order. The result is identical for any thread count (`src/tests.rs::reads_in_parallel_as_serially`, `tests/io/test_io_quakeml.py::test_parallel_reading_is_deterministic`).

The differential tests read and write every file of ObsPy's `obspy/io/quakeml/tests/data` (`tests/io/test_io_quakeml.py::TestObsPyFiles`): the catalogs equal ObsPy's, with its warnings, and the written bytes are ObsPy's.

## Values

- Numbers follow Python's `float()` and `int()` on `str`, exactly for ASCII text (`seis_stationxml::text`). Times of the forms `UTCDateTime` reads most often are converted in Rust to nanoseconds; every other text (and numbers Rust does not decide, such as non-ASCII digits or integers beyond 64 bits) is kept as text and converted in Python as ObsPy converts it, with its warnings (`_float`, `_int`, `_time` in `seis/io/quakeml.py`).
- Written numbers are Python's `repr` of the float, written times `str(UTCDateTime)` at the catalog's precision (`pyfmt.rs`).

## What is left to ObsPy

`seis.io.read_events` reads with ObsPy, unchanged, documents with a document type declaration and encodings other than UTF-8 and ISO-8859-1 (`ErrorKind::Unsupported`; `test_documents_left_to_obspy`). `legacy_obspy=True` reads and writes with ObsPy.

## Differences from ObsPy

| Original | Difference | Reason | Test |
|---|---|---|---|
| `Unpickler._extra` (`el.tag[1:]`) | XML comments and processing instructions inside objects are skipped. | ObsPy raises `TypeError` on any comment inside an element it reads `extra` from (almost every element). | `tests/io/test_io_quakeml.py::test_differences_from_obspy`, `src/tests.rs::finds_event_parameters_as_obspy_does` |
| `Unpickler._extra` (`sub_obj.extra`) | An element of another namespace whose children are all BED elements is an empty `AttribDict`. | ObsPy raises `AttributeError: extra`. | `test_differences_from_obspy` |
| `Unpickler` errors | A document ObsPy refuses raises `ValueError` naming the problem and its byte offset. | ObsPy raises `Exception`, `NotImplementedError`, `TypeError` or lxml's errors. | `test_errors`, `src/tests.rs::errors_name_their_kind_and_place` |
| `_xpath2obj` of `*_errors` | An absent uncertainty is an empty `QuantityError`, not `None`. | The frozen catalogs share one empty `QuantityError`; ObsPy's objects compare equal either way. | `TestObsPyFiles::test_reads_as_obspy` |
| `Catalog.__init__` | A catalog without `publicID` gets a random `smi:local/` id, bound to it, as ObsPy's; the frozen objects' ids are not rescoped (`scope_resource_ids`). | Frozen resource ids stay bound to their objects. | `test_catalog_without_id_gets_one`, `test_resource_ids_bind_to_their_objects` |
| `Pickler._principal_axes` | A `PrincipalAxes` with an axis of `None` writes the other axes. | ObsPy raises `AttributeError`. | `test_differences_from_obspy` |
| `Pickler._serialize` (lxml's `ns0`, `ns1`, ...) | Prefixes for the namespaces of `extra` are numbered in order of first use in the catalog. | lxml numbers them as it meets them, which is the same order for every catalog ObsPy writes; stated so that it does not depend on lxml. | `TestObsPyFiles::test_writes_as_obspy` |
| libxml2's depth limit (without `huge_tree`) | Elements nest at most 256 deep inside an event or `eventParameters`; there is no other limit on sizes or counts. | Bounds the reader's work per element; libxml2's limit counts the levels of the whole document. | `src/tests.rs::refuses_what_obspy_refuses` |
