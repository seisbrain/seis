//! Bindings of the QuakeML reader and writer (``seis._seis.quakeml``).
//!
//! A catalog crosses the boundary as a *store* (`seis_quakeml::Store`): a
//! dict with one table per class of ObsPy's event objects (``tables``, in
//! the order of ``SCHEMA``), each a dict of columns and ``__extra__``
//! (each object's range of ``extras``, or None), the ``extras`` items, the
//! root's ``nsmap`` and the reader's ``warnings``.
//!
//! The reader's columns: text, enumerations and resource ids as lists of
//! ``str`` or None, booleans as lists; numbers and times (integer
//! nanoseconds) as ``(values, missing, deferred)``: a numpy array, a
//! boolean array of the missing rows, and None or a dict of rows whose
//! text Python converts (forms the reader does not convert exactly as
//! Python would; times outside ``int64`` as integers); a child as an
//! ``int64`` array of rows in the child class's table (-1: none); a list
//! as arrays of first rows and counts. The writer takes lists: values or
//! None, times as ``(ns, precision)``, lists as ``(first row, count)``.

use std::collections::HashMap;
use std::sync::Arc;

use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};
use seis_quakeml::schema::{Cls, Kind};
use seis_quakeml::store::{
    Cell, ColKind, Column, ExtraItem, ExtraValue, Store, Table, Time, Warning, columns,
};

use crate::waveform::{detach_if, pool_threads};

/// Documents at least this large are read in parallel.
const PARALLEL_BYTES: usize = 1 << 22;

fn error(e: &seis_quakeml::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// How Python converts a column: ``rid`` (resource ids), ``text``,
/// ``float``, ``setter_float`` (``Amplitude.snr``), ``int``, ``plane``
/// (``preferredPlane``), ``time``, ``bool``, ``child`` or ``list``.
fn convert(kind: Kind, col: ColKind) -> &'static str {
    match (kind, col) {
        (_, ColKind::Child(_)) => "child",
        (_, ColKind::List(_)) => "list",
        (Kind::Rid | Kind::RidOrEmpty | Kind::PublicId | Kind::CommentId | Kind::OwnText, _) => {
            "rid"
        }
        (Kind::SetterFloat, _) => "setter_float",
        (Kind::PreferredPlane, _) => "plane",
        (_, ColKind::Float) => "float",
        (_, ColKind::Int) => "int",
        (_, ColKind::Time) => "time",
        (_, ColKind::Bool) => "bool",
        (_, ColKind::Text) => "text",
    }
}

/// The schema: per class (in build order), ``(key, ObsPy class name,
/// has extra, columns)``, each column ``(attribute, conversion, child
/// class index or None, element or attribute name)``.
fn schema(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    let classes = Cls::ALL
        .iter()
        .map(|&c| {
            let def = c.def();
            let cols = columns(c)
                .into_iter()
                .map(|s| {
                    let field = &def.fields[s.field];
                    let child = match s.kind {
                        ColKind::Child(x) | ColKind::List(x) => Some(x.index()),
                        _ => None,
                    };
                    (s.name, convert(field.kind, s.kind), child, field.tag)
                })
                .collect::<Vec<_>>();
            (format!("{c:?}"), def.name, def.extra, cols)
        })
        .collect::<Vec<_>>();
    PyList::new(py, classes)
}

/// The values of each enumeration of the schema, by ObsPy's name of it.
fn enumerations(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for field in Cls::ALL.iter().flat_map(|c| c.def().fields) {
        if let Kind::Enum(e) = field.kind {
            d.set_item(e.name, e.values)?;
        }
    }
    Ok(d)
}

/// A numeric column as ``(values, missing, deferred)``: a numpy array
/// (`fill` where a value is missing or deferred), a boolean array of the
/// missing rows, and None or a dict of the deferred rows (text for Python
/// to convert; for times also integer nanoseconds outside ``int64``).
fn numeric<'py, T, U>(
    py: Python<'py>,
    cells: &[Cell<T>],
    fill: U,
    value: impl Fn(&T) -> Option<U>,
    deferred_value: impl Fn(&T) -> Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>>
where
    U: numpy::Element + Copy,
{
    let mut values = Vec::with_capacity(cells.len());
    let mut missing = Vec::with_capacity(cells.len());
    let deferred = PyDict::new(py);
    for (i, c) in cells.iter().enumerate() {
        match c {
            Cell::None => {
                values.push(fill);
                missing.push(true);
            }
            Cell::Val(v) => {
                missing.push(false);
                match value(v) {
                    Some(x) => values.push(x),
                    None => {
                        values.push(fill);
                        deferred.set_item(i, deferred_value(v))?;
                    }
                }
            }
            Cell::Text(t) => {
                values.push(fill);
                missing.push(false);
                deferred.set_item(i, t)?;
            }
        }
    }
    let deferred = if deferred.is_empty() {
        py.None().into_bound(py)
    } else {
        deferred.into_any()
    };
    PyTuple::new(
        py,
        [
            values.into_pyarray(py).into_any(),
            missing.into_pyarray(py).into_any(),
            deferred,
        ],
    )
}

fn column<'py>(py: Python<'py>, c: &Column) -> PyResult<Bound<'py, PyAny>> {
    Ok(match c {
        Column::Text(v) => PyList::new(py, v)?.into_any(),
        Column::Bool(v) => PyList::new(py, v)?.into_any(),
        Column::Float(v) => numeric(
            py,
            v,
            f64::NAN,
            |x| Some(*x),
            |_| unreachable!("every float fits"),
        )?
        .into_any(),
        Column::Int(v) => numeric(
            py,
            v,
            0i64,
            |x| Some(*x),
            |_| unreachable!("every int fits"),
        )?
        .into_any(),
        Column::Time(v) => numeric(
            py,
            v,
            0i64,
            |t| i64::try_from(t.ns).ok(),
            |t| t.ns.into_pyobject(py).expect("an int converts").into_any(),
        )?
        .into_any(),
        Column::Child(v) => v
            .iter()
            .map(|x| x.map_or(-1, i64::from))
            .collect::<Vec<i64>>()
            .into_pyarray(py)
            .into_any(),
        Column::List(v) => {
            let starts: Vec<i64> = v.iter().map(|x| i64::from(x.0)).collect();
            let lens: Vec<i64> = v.iter().map(|x| i64::from(x.1)).collect();
            PyTuple::new(
                py,
                [
                    starts.into_pyarray(py).into_any(),
                    lens.into_pyarray(py).into_any(),
                ],
            )?
            .into_any()
        }
    })
}

fn table<'py>(py: Python<'py>, cls: Cls, t: &Table) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (spec, col) in columns(cls).iter().zip(&t.columns) {
        d.set_item(&spec.name, column(py, col)?)?;
    }
    d.set_item("__extra__", PyList::new(py, &t.extra)?)?;
    d.set_item("__rows__", t.rows)?;
    Ok(d)
}

fn extras<'py>(py: Python<'py>, items: &[ExtraItem]) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", PyList::new(py, items.iter().map(|i| &i.name))?)?;
    // (One Python string per namespace, shared by its items.)
    let mut shared: HashMap<*const u8, Bound<'py, PyString>> = HashMap::new();
    let namespaces: Vec<Bound<'py, PyString>> = items
        .iter()
        .map(|i| {
            shared
                .entry(i.namespace.as_ptr())
                .or_insert_with(|| PyString::new(py, &i.namespace))
                .clone()
        })
        .collect();
    d.set_item("namespace", PyList::new(py, namespaces)?)?;
    d.set_item(
        "attribute",
        PyList::new(py, items.iter().map(|i| i.attribute))?,
    )?;
    let mut text = Vec::with_capacity(items.len());
    let mut nested = Vec::with_capacity(items.len());
    for i in items {
        match &i.value {
            ExtraValue::Text(t) => {
                text.push(t.clone());
                nested.push(None);
            }
            ExtraValue::Nested(s, l) => {
                text.push(None);
                nested.push(Some((*s, *l)));
            }
        }
    }
    d.set_item("text", PyList::new(py, text)?)?;
    d.set_item("nested", PyList::new(py, nested)?)?;
    d.set_item(
        "attrib",
        PyList::new(py, items.iter().map(|i| i.attrib.clone()))?,
    )?;
    Ok(d)
}

fn warnings<'py>(py: Python<'py>, ws: &[Warning]) -> PyResult<Bound<'py, PyList>> {
    let items = ws
        .iter()
        .map(|w| match w {
            Warning::Enum {
                attr,
                value,
                enumeration,
            } => PyTuple::new(py, ["enum", attr, value.as_str(), enumeration]),
            Warning::EventType { value } => PyTuple::new(py, ["event_type", value.as_str()]),
            Warning::Deferred { cls, column, row } => PyTuple::new(
                py,
                [
                    "deferred".into_pyobject(py)?.into_any(),
                    cls.index().into_pyobject(py)?.into_any(),
                    columns(*cls)[*column]
                        .name
                        .as_str()
                        .into_pyobject(py)?
                        .into_any(),
                    row.into_pyobject(py)?.into_any(),
                ],
            ),
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

fn to_py<'py>(py: Python<'py>, store: &Store) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let tables = Cls::ALL
        .iter()
        .map(|&c| table(py, c, store.table(c)))
        .collect::<PyResult<Vec<_>>>()?;
    d.set_item("tables", PyList::new(py, tables)?)?;
    d.set_item("extras", extras(py, &store.extras)?)?;
    d.set_item("nsmap", PyList::new(py, &store.nsmap)?)?;
    d.set_item("warnings", warnings(py, &store.warnings)?)?;
    Ok(d)
}

/// Read the QuakeML document `data` into a store (see the module
/// documentation). Events are read in parallel on seis's pool for large
/// documents (`parallel` None) or as told; the result is the same.
#[pyfunction]
#[pyo3(signature = (data, parallel=None))]
fn read<'py>(
    py: Python<'py>,
    data: Bound<'py, PyBytes>,
    parallel: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let bytes = data.as_bytes();
    let parallel = match parallel {
        Some(p) => p,
        None => bytes.len() >= PARALLEL_BYTES && pool_threads(py)? > 1,
    };
    let store =
        detach_if(py, parallel, || seis_quakeml::read(bytes, parallel))?.map_err(|e| error(&e))?;
    to_py(py, &store)
}

fn get<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("store: missing {key:?}")))
}

fn time_cell(x: &Bound<'_, PyAny>) -> PyResult<Cell<Time>> {
    if x.is_none() {
        return Ok(Cell::None);
    }
    if let Ok(text) = x.cast::<PyString>() {
        return Ok(Cell::Text(text.to_str()?.to_owned()));
    }
    let (ns, precision): (i128, u8) = x.extract()?;
    if precision > 9 {
        return Err(PyValueError::new_err("store: a time precision beyond 9"));
    }
    Ok(Cell::Val(Time { ns, precision }))
}

fn num_cells<T>(list: &Bound<'_, PyAny>) -> PyResult<Vec<Cell<T>>>
where
    T: for<'a, 'py> FromPyObject<'a, 'py>,
{
    let mut out = Vec::new();
    for x in list.try_iter()? {
        let x = x?;
        out.push(if x.is_none() {
            Cell::None
        } else if let Ok(text) = x.cast::<PyString>() {
            Cell::Text(text.to_str()?.to_owned()) // (written as it is)
        } else {
            Cell::Val(x.extract().map_err(Into::into)?)
        });
    }
    Ok(out)
}

fn from_column(kind: ColKind, list: &Bound<'_, PyAny>) -> PyResult<Column> {
    Ok(match kind {
        ColKind::Text => Column::Text(list.extract()?),
        ColKind::Float => Column::Float(num_cells::<f64>(list)?),
        ColKind::Int => Column::Int(num_cells::<i64>(list)?),
        ColKind::Time => Column::Time(
            list.try_iter()?
                .map(|x| time_cell(&x?))
                .collect::<PyResult<_>>()?,
        ),
        ColKind::Bool => Column::Bool(list.extract()?),
        ColKind::Child(_) => Column::Child(list.extract()?),
        ColKind::List(_) => Column::List(list.extract()?),
    })
}

fn from_py(d: &Bound<'_, PyDict>) -> PyResult<Store> {
    let mut store = Store::new();
    let tables = get(d, "tables")?;
    for (&cls, t) in Cls::ALL.iter().zip(tables.try_iter()?) {
        let t = t?;
        let t = t.cast::<PyDict>()?;
        let specs = columns(cls);
        let mut cols = Vec::with_capacity(specs.len());
        for spec in &specs {
            cols.push(from_column(spec.kind, &get(t, &spec.name)?)?);
        }
        let extra: Vec<Option<(u32, u32)>> = get(t, "__extra__")?.extract()?;
        let table = store.table_mut(cls);
        table.rows = extra.len();
        table.columns = cols;
        table.extra = extra;
    }
    let e = get(d, "extras")?;
    let e = e.cast::<PyDict>()?;
    let names: Vec<String> = get(e, "name")?.extract()?;
    let namespaces: Vec<String> = get(e, "namespace")?.extract()?;
    let attribute: Vec<bool> = get(e, "attribute")?.extract()?;
    let text: Vec<Option<String>> = get(e, "text")?.extract()?;
    let nested: Vec<Option<(u32, u32)>> = get(e, "nested")?.extract()?;
    let attrib: Vec<Option<Vec<(String, String)>>> = get(e, "attrib")?.extract()?;
    let n = names.len();
    if [
        namespaces.len(),
        attribute.len(),
        text.len(),
        nested.len(),
        attrib.len(),
    ]
    .iter()
    .any(|&m| m != n)
    {
        return Err(PyValueError::new_err("store: extras of different lengths"));
    }
    for (((((name, namespace), attribute), text), nested), attrib) in names
        .into_iter()
        .zip(namespaces)
        .zip(attribute)
        .zip(text)
        .zip(nested)
        .zip(attrib)
    {
        let value = match nested {
            Some((s, l)) => ExtraValue::Nested(s, l),
            None => ExtraValue::Text(text),
        };
        store.extras.push(ExtraItem {
            name,
            namespace: Arc::from(namespace),
            attribute,
            value,
            attrib,
        });
    }
    store.nsmap = get(d, "nsmap")?.extract()?;
    Ok(store)
}

/// QuakeML text (UTF-8 bytes) of a store holding one catalog.
#[pyfunction]
fn write<'py>(py: Python<'py>, store: Bound<'py, PyDict>) -> PyResult<Bound<'py, PyBytes>> {
    let store = from_py(&store)?;
    let text = py
        .detach(|| seis_quakeml::write(&store))
        .map_err(|e| error(&e))?;
    Ok(PyBytes::new(py, text.as_bytes()))
}

/// ObsPy's event type of the text of a ``<type>`` element: the value, None,
/// or ``ValueError`` for one that drops the event.
#[pyfunction]
fn event_type(text: Option<&str>) -> PyResult<Option<&'static str>> {
    seis_quakeml::read::event_type(text).map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("SCHEMA", schema(m.py())?)?;
    m.add("ENUMERATIONS", enumerations(m.py())?)?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(write, m)?)?;
    m.add_function(wrap_pyfunction!(event_type, m)?)?;
    Ok(())
}
