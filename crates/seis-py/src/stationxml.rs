//! Bindings of the StationXML reader and writer (``seis._seis.stationxml``).
//!
//! [`parse`] reads a document into a [`Document`], which keeps the input
//! bytes (for pickling) and the decoded text (for the fragments ObsPy's
//! reader builds objects from). Python resolves the dates the reader left
//! as text (``Document.time_texts``/``resolve_times``) with ObsPy's
//! ``UTCDateTime``. Columns come back as numpy arrays moved out of Rust,
//! codes as pyarrow strings, dates as lists of nanosecond integers (which
//! may exceed 64 bits, as ``UTCDateTime._ns`` may) or ``None``.

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use seis_response::model::C;
use seis_stationxml::compile::{CompiledResponse, compilable, compile};
use seis_stationxml::index::Index;
use seis_stationxml::model::Document as Model;
use seis_stationxml::time::Time;
use seis_stationxml::write::{Epoch, Header, Kept, NewChannel, NewNetwork, NewStation};
use seis_stationxml::{Part, fragment, read, write, write_new as new_document};

use crate::common::{self, Columns, value_error};
use crate::waveform::pool_threads;

/// Documents at least this large are read in parallel.
const PARALLEL_BYTES: usize = 1 << 22;

/// The decoded text of a document.
enum Text {
    /// The input bytes from this offset (UTF-8 without a byte order mark).
    Input(usize),
    /// Converted text (ISO-8859-1 input).
    Owned(String),
}

/// A StationXML document read by [`parse`].
#[pyclass(module = "seis._seis.stationxml")]
pub struct Document {
    data: Py<PyBytes>,
    text: Text,
    model: Model,
    index: Option<Index>,
    codes: Codes,
}

/// The text columns of [`Document::columns`], built once without the GIL
/// as the document is read: network, station and channel codes, and
/// channel location codes. Each call hands pyarrow clones sharing them.
struct Codes {
    network: common::Text,
    station: common::Text,
    channel: common::Text,
    location: common::Text,
}

impl Codes {
    fn new(u: &common::Unlocked, m: &Model) -> Self {
        let [network] = u.fields(&m.networks, [|n| &n.code]);
        let [station] = u.fields(&m.stations, [|s| &s.code]);
        let [channel, location] = u.fields(&m.channels, [|c| &c.code, |c| &c.location]);
        Self {
            network,
            station,
            channel,
            location,
        }
    }
}

fn time<'py>(py: Python<'py>, t: &Time) -> PyResult<Bound<'py, PyAny>> {
    Ok(match t.ns() {
        Some(ns) => ns.into_pyobject(py)?.into_any(),
        None => py.None().into_bound(py),
    })
}

fn times<'py, 'a>(
    py: Python<'py>,
    ts: impl Iterator<Item = &'a Time>,
) -> PyResult<Bound<'py, PyList>> {
    let items = ts.map(|t| time(py, t)).collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

/// Indices of a document's parts, each below `len` and ascending.
fn kept(indices: &PyReadonlyArray1<'_, i64>, len: usize, what: &str) -> PyResult<Vec<usize>> {
    let out = indices
        .as_array()
        .iter()
        .map(|&i| index_of(i, len, what))
        .collect::<PyResult<Vec<_>>>()?;
    if out.is_sorted_by(|a, b| a < b) {
        Ok(out)
    } else {
        Err(PyValueError::new_err(format!(
            "{what} indices are not ascending"
        )))
    }
}

fn index_of(i: i64, len: usize, what: &str) -> PyResult<usize> {
    usize::try_from(i)
        .ok()
        .filter(|&i| i < len)
        .ok_or_else(|| PyValueError::new_err(format!("{what} index {i} out of range ({len})")))
}

impl Document {
    fn text<'a>(&'a self, py: Python<'a>) -> &'a [u8] {
        match &self.text {
            Text::Input(offset) => &self.data.as_bytes(py)[*offset..],
            Text::Owned(s) => s.as_bytes(),
        }
    }

    fn index(&self) -> PyResult<&Index> {
        self.index
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("the dates of the document are not resolved"))
    }

    /// The channels `channels` (checked indices) that have a compilable
    /// response.
    fn compiled(
        &self,
        channels: numpy::ndarray::ArrayView1<'_, i64>,
        start: Option<i64>,
        end: Option<i64>,
    ) -> PyResult<Vec<CompiledResponse>> {
        channels
            .iter()
            .map(|&i| {
                let c = &self.model.channels[index_of(i, self.model.channels.len(), "channel")?];
                match c.response.map(|r| &self.model.responses[r]) {
                    Some(r) if compilable(r) => Ok(compile(r, start, end)),
                    _ => Err(PyValueError::new_err(format!(
                        "channel {i} has no response seis compiles"
                    ))),
                }
            })
            .collect()
    }
}

#[pymethods]
impl Document {
    /// The address of the text the reader read (the input bytes' buffer,
    /// after a byte order mark, unless the input was converted).
    fn _debug_text_address(&self, py: Python<'_>) -> usize {
        self.text(py).as_ptr() as usize
    }

    /// The input bytes.
    #[getter]
    fn data(&self, py: Python<'_>) -> Py<PyBytes> {
        self.data.clone_ref(py)
    }

    /// The ``schemaVersion`` attribute of the root.
    #[getter]
    fn version(&self) -> Option<String> {
        self.model.version.clone()
    }

    /// The date attributes the reader left as text, in the order
    /// ``resolve_times`` takes their values.
    fn time_texts(&mut self) -> Vec<String> {
        self.model.time_texts()
    }

    /// Set the dates left as text to ``values`` (nanoseconds or ``None``,
    /// one per text of ``time_texts``) and index the channels.
    fn resolve_times(&mut self, values: Vec<Option<i128>>) -> PyResult<()> {
        let n = self.model.time_texts().len();
        if values.len() != n {
            return Err(PyValueError::new_err(format!(
                "{} values for {n} dates",
                values.len()
            )));
        }
        self.model.resolve_times(&values);
        self.index = Some(Index::new(&self.model));
        Ok(())
    }

    /// Dates ObsPy converts with ``UTCDateTime`` (which raises on what is
    /// not a date) in elements the reader does not keep.
    fn checked_times(&self) -> Vec<String> {
        self.model.checked_times.clone()
    }

    /// The channels ObsPy drops for incomplete coordinates, with the
    /// warning it issues: ``(locationCode, code, station code)`` as written
    /// (``None`` when absent).
    fn dropped(&self) -> Vec<(Option<String>, Option<String>, Option<String>)> {
        self.model
            .dropped
            .iter()
            .map(|d| (d.location.clone(), d.code.clone(), d.station_code.clone()))
            .collect()
    }

    /// The networks, stations and channels as three dicts of columns.
    fn columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = &self.model;
        let as_i64 = |v: usize| i64::try_from(v).expect("an index fits i64");
        let codes = &self.codes;
        let net = Columns::new(py);
        net.put_text("code", codes.network.clone())?;
        net.put(
            "station_start",
            m.networks
                .iter()
                .map(|n| as_i64(n.stations.start))
                .collect(),
        )?
        .put(
            "station_end",
            m.networks.iter().map(|n| as_i64(n.stations.end)).collect(),
        )?;
        let net = net.into_dict();
        net.set_item("start", times(py, m.networks.iter().map(|n| &n.start))?)?;
        net.set_item("end", times(py, m.networks.iter().map(|n| &n.end))?)?;
        let sta = Columns::new(py);
        sta.put_text("code", codes.station.clone())?;
        sta.put("latitude", m.stations.iter().map(|s| s.latitude).collect())?
            .put(
                "longitude",
                m.stations.iter().map(|s| s.longitude).collect(),
            )?
            .put(
                "elevation",
                m.stations.iter().map(|s| s.elevation).collect(),
            )?
            .put(
                "network",
                m.stations.iter().map(|s| as_i64(s.network)).collect(),
            )?
            .put(
                "channel_start",
                m.stations
                    .iter()
                    .map(|s| as_i64(s.channels.start))
                    .collect(),
            )?
            .put(
                "channel_end",
                m.stations.iter().map(|s| as_i64(s.channels.end)).collect(),
            )?;
        let sta = sta.into_dict();
        sta.set_item(
            "site_name",
            PyList::new(py, m.stations.iter().map(|s| s.site_name.as_deref()))?,
        )?;
        sta.set_item("start", times(py, m.stations.iter().map(|s| &s.start))?)?;
        sta.set_item("end", times(py, m.stations.iter().map(|s| &s.end))?)?;
        let cha = Columns::new(py);
        let resp = |c: &seis_stationxml::model::Channel| c.response.map(|r| &m.responses[r]);
        cha.put_text("code", codes.channel.clone())?
            .put_text("location", codes.location.clone())?;
        cha.put("latitude", m.channels.iter().map(|c| c.latitude).collect())?
            .put(
                "longitude",
                m.channels.iter().map(|c| c.longitude).collect(),
            )?
            .put(
                "elevation",
                m.channels.iter().map(|c| c.elevation).collect(),
            )?
            .put("depth", m.channels.iter().map(|c| c.depth).collect())?
            .put("azimuth", m.channels.iter().map(|c| c.azimuth).collect())?
            .put("dip", m.channels.iter().map(|c| c.dip).collect())?
            .put(
                "sample_rate",
                m.channels.iter().map(|c| c.sample_rate).collect(),
            )?
            .put(
                "station",
                m.channels.iter().map(|c| as_i64(c.station)).collect(),
            )?
            .put(
                "has_response",
                m.channels.iter().map(|c| c.response.is_some()).collect(),
            )?
            .put(
                "compilable",
                m.channels
                    .iter()
                    .map(|c| resp(c).is_some_and(compilable))
                    .collect(),
            )?;
        let cha = cha.into_dict();
        cha.set_item("start", times(py, m.channels.iter().map(|c| &c.start))?)?;
        cha.set_item("end", times(py, m.channels.iter().map(|c| &c.end))?)?;
        let out = PyDict::new(py);
        out.set_item("networks", net)?;
        out.set_item("stations", sta)?;
        out.set_item("channels", cha)?;
        Ok(out)
    }

    /// A document holding one part, to be read by ObsPy: ``kind`` is
    /// ``"root"`` (the root without networks; ``index`` is ignored),
    /// ``"network"`` (without stations), ``"station"`` (without channels)
    /// or ``"channel"``.
    fn fragment<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        index: i64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let m = &self.model;
        let part = match kind {
            "root" => Part::Root,
            "network" => Part::Network(index_of(index, m.networks.len(), kind)?),
            "station" => Part::Station(index_of(index, m.stations.len(), kind)?),
            "channel" => Part::Channel(index_of(index, m.channels.len(), kind)?),
            _ => return Err(PyValueError::new_err(format!("unknown part {kind:?}"))),
        };
        Ok(PyBytes::new(py, &fragment(self.text(py), m, part)))
    }

    /// The StationXML file of the networks, stations and channels with
    /// these (ascending) indices, or of all of them: the document's own
    /// text, with elements out of the schema's order put into it.
    #[pyo3(signature = (networks=None, stations=None, channels=None))]
    fn write<'py>(
        &self,
        py: Python<'py>,
        networks: Option<PyReadonlyArray1<'_, i64>>,
        stations: Option<PyReadonlyArray1<'_, i64>>,
        channels: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let m = &self.model;
        let indices = |given: Option<PyReadonlyArray1<'_, i64>>, len: usize, what: &str| {
            given.map_or_else(|| Ok((0..len).collect()), |g| kept(&g, len, what))
        };
        let networks = indices(networks, m.networks.len(), "network")?;
        let stations = indices(stations, m.stations.len(), "station")?;
        let channels = indices(channels, m.channels.len(), "channel")?;
        let text = std::str::from_utf8(self.text(py)).expect("the text that was read");
        let out = py.detach(|| {
            let kept = Kept {
                networks: &networks,
                stations: &stations,
                channels: &channels,
            };
            write(text, m, Some(kept))
        });
        Ok(PyBytes::new(py, out.as_bytes()))
    }

    /// The channels with each SEED id (``ns`` is ``None``) or, with
    /// ``ns``, those with a response whose epoch contains the time given
    /// for the id (nanoseconds; ObsPy's comparison at microsecond
    /// precision), in document order: a flat array of channel indices
    /// (``"channels"``) and ``"offsets"``.
    #[pyo3(signature = (ids, ns=None))]
    fn lookup<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<String>,
        ns: Option<Vec<i128>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if let Some(ns) = &ns
            && ids.len() != ns.len()
        {
            return Err(PyValueError::new_err(format!(
                "{} ids for {} times",
                ids.len(),
                ns.len()
            )));
        }
        let index = self.index()?;
        let mut flat: Vec<i64> = Vec::new();
        let mut offsets = vec![0i64];
        for (k, id) in ids.iter().enumerate() {
            match &ns {
                Some(ns) => flat.extend(index.matches(&self.model, id, ns[k]).map(|i| i as i64)),
                None => flat.extend(index.channels(id).iter().map(|&i| i as i64)),
            }
            offsets.push(flat.len() as i64);
        }
        let out = Columns::new(py);
        out.put("channels", flat)?.put("offsets", offsets)?;
        Ok(out.into_dict())
    }

    /// The overall sensitivity value of the responses of ``channels``
    /// (``None`` without one).
    fn sensitivities(&self, channels: PyReadonlyArray1<'_, i64>) -> PyResult<Vec<Option<f64>>> {
        let m = &self.model;
        channels
            .as_array()
            .iter()
            .map(|&i| {
                let c = &m.channels[index_of(i, m.channels.len(), "channel")?];
                Ok(c.response
                    .and_then(|r| m.responses[r].sensitivity.as_ref())
                    .and_then(|s| s.value))
            })
            .collect()
    }

    /// The responses of ``channels`` (each compilable) with the stages
    /// from ``start_stage`` to ``end_stage`` as the columns of
    /// ``seis._seis.response``.
    #[pyo3(signature = (channels, start_stage=None, end_stage=None))]
    fn response_columns<'py>(
        &self,
        py: Python<'py>,
        channels: PyReadonlyArray1<'_, i64>,
        start_stage: Option<i64>,
        end_stage: Option<i64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let compiled = self.compiled(channels.as_array(), start_stage, end_stage)?;
        columns(py, &compiled)
    }
}

/// The columns of ``seis._seis.response`` for `responses`.
fn columns<'py>(py: Python<'py>, responses: &[CompiledResponse]) -> PyResult<Bound<'py, PyDict>> {
    let mut sensitivity = Vec::new();
    let mut sensitivity_frequency = Vec::new();
    let mut response_offsets = vec![0i64];
    let (mut kind, mut sequence, mut gain, mut gain_frequency) = (vec![], vec![], vec![], vec![]);
    let (mut a0, mut nf, mut rate, mut correction) = (vec![], vec![], vec![], vec![]);
    let mut units: Vec<Option<String>> = Vec::new();
    let (mut coefficients, mut denominators) = (Vec::<f64>::new(), Vec::<f64>::new());
    let (mut zeros, mut poles) = (Vec::<C>::new(), Vec::<C>::new());
    let (mut lf, mut la, mut lp) = (Vec::<f64>::new(), Vec::<f64>::new(), Vec::<f64>::new());
    let mut offs: [Vec<i64>; 5] = std::array::from_fn(|_| vec![0]);
    for r in responses {
        sensitivity.push(r.sensitivity);
        sensitivity_frequency.push(r.sensitivity_frequency);
        for s in &r.stages {
            kind.push(s.kind);
            sequence.push(s.sequence);
            gain.push(s.gain);
            gain_frequency.push(s.gain_frequency);
            a0.push(s.a0);
            nf.push(s.normalization_frequency);
            rate.push(s.input_rate);
            correction.push(s.correction);
            units.push(s.input_units.clone());
            coefficients.extend(&s.coefficients);
            denominators.extend(&s.denominators);
            zeros.extend(&s.zeros);
            poles.extend(&s.poles);
            lf.extend(&s.list_frequency);
            la.extend(&s.list_amplitude);
            lp.extend(&s.list_phase);
            for (o, len) in offs.iter_mut().zip([
                coefficients.len(),
                denominators.len(),
                zeros.len(),
                poles.len(),
                lf.len(),
            ]) {
                o.push(len as i64);
            }
        }
        response_offsets.push(kind.len() as i64);
    }
    let out = Columns::new(py);
    let [co, de, zo, po, lo] = offs;
    out.put("sensitivity", sensitivity)?
        .put("sensitivity_frequency", sensitivity_frequency)?
        .put("kind", kind)?
        .put("sequence", sequence)?
        .put("gain", gain)?
        .put("gain_frequency", gain_frequency)?
        .put("a0", a0)?
        .put("normalization_frequency", nf)?
        .put("input_rate", rate)?
        .put("correction", correction)?
        .put("coefficients", coefficients)?
        .put("denominators", denominators)?
        .put("zeros", zeros)?
        .put("poles", poles)?
        .put("list_frequency", lf)?
        .put("list_amplitude", la)?
        .put("list_phase", lp)?
        .put("response_offsets", response_offsets)?
        .put("coefficient_offsets", co)?
        .put("denominator_offsets", de)?
        .put("zero_offsets", zo)?
        .put("pole_offsets", po)?
        .put("list_offsets", lo)?;
    let out = out.into_dict();
    out.set_item("input_units", PyList::new(py, units)?)?;
    Ok(out)
}

/// Read the StationXML document ``data`` (``ValueError`` names what the
/// reader does not read, or does not read as ObsPy would). Documents of
/// 4 MiB or more are read in parallel when seis's pool has more than one
/// thread (``parallel`` forces either), with the same result.
#[pyfunction]
#[pyo3(signature = (data, parallel=None))]
fn parse(py: Python<'_>, data: Bound<'_, PyBytes>, parallel: Option<bool>) -> PyResult<Document> {
    let bytes = data.as_bytes();
    let parallel = match parallel {
        Some(p) => p,
        None => bytes.len() >= PARALLEL_BYTES && pool_threads(py)? > 1,
    };
    let (text, model, codes) = common::detach_if_with(py, parallel, |u| {
        read(bytes, parallel).map(|(text, model)| {
            let text = match text {
                std::borrow::Cow::Borrowed(s) => {
                    Text::Input(s.as_ptr() as usize - bytes.as_ptr() as usize)
                }
                std::borrow::Cow::Owned(s) => Text::Owned(s),
            };
            let codes = Codes::new(u, &model);
            (text, model, codes)
        })
    })?
    .map_err(value_error)?;
    Ok(Document {
        data: data.unbind(),
        text,
        model,
        index: None,
        codes,
    })
}

/// A channel: its code, location code, position (latitude, longitude,
/// elevation, depth) and epoch.
type ChannelRow = (String, String, [f64; 4], Epoch);
/// A station: its code, position (latitude, longitude, elevation), epoch
/// and channels.
type StationRow = (String, [f64; 3], Epoch, Vec<ChannelRow>);

/// A StationXML 1.2 file of ``networks``: ``(code, stations)`` each, a
/// station ``(code, (latitude, longitude, elevation), (start, end),
/// channels)`` and a channel ``(code, location code, (latitude, longitude,
/// elevation, depth), (start, end))``, dates in nanoseconds since 1970
/// (``None``: open), as ``created``.
#[pyfunction]
fn write_new<'py>(
    py: Python<'py>,
    networks: Vec<(String, Vec<StationRow>)>,
    source: &str,
    module: &str,
    module_uri: &str,
    created: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let channel = |(code, location, position, epoch): ChannelRow| NewChannel {
        code,
        location,
        position,
        epoch,
    };
    let station = |(code, position, epoch, channels): StationRow| NewStation {
        code,
        position,
        epoch,
        channels: channels.into_iter().map(channel).collect(),
    };
    let header = Header {
        source,
        module,
        module_uri,
        created,
    };
    let out = py.detach(|| {
        let networks: Vec<NewNetwork> = networks
            .into_iter()
            .map(|(code, stations)| NewNetwork {
                code,
                stations: stations.into_iter().map(station).collect(),
            })
            .collect();
        new_document(&networks, header)
    });
    Ok(PyBytes::new(
        py,
        out.map_err(PyValueError::new_err)?.as_bytes(),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Document>()?;
    m.add_function(wrap_pyfunction!(write_new, m)?)?;
    m.add_function(wrap_pyfunction!(parse, m)?)?;
    Ok(())
}
