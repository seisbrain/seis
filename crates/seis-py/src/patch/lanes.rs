//! The lanes of a spool, read in one call: each channel of each patch, as
//! `seis.core._lanes` gives it to the functions on waveforms.

use dasrust::{Coordinate, Label, LabelKind, Labels, Patch, Value};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::PyPatch;
use super::engine::{self, ExactGrid};
use super::spool::PySpool;
use crate::common::{Columns, detach_serial, value_error};

/// The dimension of the lags of `Patch.correlate`.
const LAG: &str = "lag_time";

/// The columns of codes, and the coordinates that hold them.
const CODES: [&str; 4] = ["network", "station", "location", "channel"];

/// Whether a coordinate numbers the channels, which says where they are and
/// not what they are called.
fn counts(c: &Coordinate<'_>) -> bool {
    c.name() == "channel" && c.kind() != LabelKind::Text
}

/// The codes of each channel of a patch, in the order of `CODES`. A code is
/// text or an integer: labels along the channels (but for the numbers of
/// `channel`), one label along no dimension, or an attr, for every channel;
/// in a patch without any code, a part of `seed_id`. "" without one.
pub(super) fn codes(patch: &Patch) -> Result<[Vec<String>; 4], String> {
    let others = patch.dims().iter().filter(|dim| *dim != "time");
    codes_along(patch, &others.cloned().collect::<Vec<_>>())
}

/// The dimensions the codes of a patch lie along: of spectra, the channels
/// and not the frequencies beside them. All but time, where each code is
/// one for the patch.
pub(super) fn coded(patch: &Patch) -> Vec<String> {
    let named = |c: &Coordinate<'_>| {
        let along = !c.dims().is_empty() && !c.dims().iter().any(|dim| dim == "time");
        along && (CODES.contains(&c.name()) || c.name() == "seed_id") && !counts(c)
    };
    let others = || patch.dims().iter().filter(|dim| *dim != "time");
    let found = patch.coordinates().find(named);
    found.map_or_else(|| others().cloned().collect(), |c| c.dims().to_vec())
}

/// `codes`, one of each for each label of these dimensions.
pub(super) fn codes_along(patch: &Patch, on: &[String]) -> Result<[Vec<String>; 4], String> {
    let sizes = patch.dims().iter().zip(patch.shape());
    let rows = sizes.filter(|(dim, _)| on.contains(dim)).map(|(_, n)| *n);
    let rows = rows.product::<usize>();
    let mut out: [Vec<String>; 4] = Default::default();
    for (held, name) in out.iter_mut().zip(CODES) {
        let neither = || format!("its {name} is neither text nor an integer");
        let mut named = patch.coordinates().filter(|c| !counts(c));
        let labels = match named.find(|c| c.name() == name) {
            None => Vec::new(),
            // (several along no dimension, as a mean over the channels may
            // leave them, name none)
            Some(c) if c.dims().is_empty() && c.len() != 1 => Vec::new(),
            Some(c) if c.dims().is_empty() || c.dims() == on => {
                match c.labels().map_err(|_| neither())? {
                    Some(Labels::Text(text)) => text,
                    Some(Labels::Int(numbers)) => numbers.iter().map(i64::to_string).collect(),
                    None => Vec::new(), // (labels not known)
                    Some(_) => return Err(neither()),
                }
            }
            Some(c) => return Err(format!("its {name} lies along {}", c.dims().join(", "))),
        };
        *held = match labels.as_slice() {
            [code] => vec![code.clone(); rows],
            [] => {
                let code = match patch.attrs().get(name) {
                    Some(Value::Str(code)) => code.to_string(),
                    Some(Value::Int(code)) => code.to_string(),
                    Some(Value::Null) | None => String::new(),
                    Some(_) => return Err(neither()),
                };
                vec![code; rows]
            }
            _ => labels,
        };
    }
    if out.iter().flatten().all(String::is_empty) {
        out = codes_of_ids(patch, on, rows).unwrap_or(out);
    }
    Ok(out)
}

/// The codes in the labels `NET.STA.LOC.CHA` of `seed_id`; None where one is
/// something else.
fn codes_of_ids(patch: &Patch, on: &[String], rows: usize) -> Option<[Vec<String>; 4]> {
    let ids = patch.coordinates().find(|c| c.name() == "seed_id")?;
    let one = ids.dims().is_empty() && ids.len() == 1;
    let Ok(Some(Labels::Text(text))) = ids.labels() else {
        return None;
    };
    if !one && (ids.dims() != on || text.len() != rows) {
        return None;
    }
    let mut out: [Vec<String>; 4] = Default::default();
    for id in text.iter().cycle().take(rows) {
        let codes: [&str; 4] = id.split('.').collect::<Vec<_>>().try_into().ok()?;
        out.iter_mut()
            .zip(codes)
            .for_each(|(held, code)| held.push(code.into()));
    }
    Some(out)
}

/// What an error calls patch `k` of a spool: its place, and the id of its
/// first channel, if it has codes.
fn called(k: usize, patch: &Patch) -> String {
    let first = |codes: [Vec<String>; 4]| {
        let of = codes.iter().map(|c| c.first().map_or("", String::as_str));
        of.collect::<Vec<_>>().join(".")
    };
    match codes(patch).map(first) {
        Ok(id) if id != "..." => format!("patch {k} ({id})"),
        _ => format!("patch {k}"),
    }
}

/// The codes of each channel of a patch, by name, as lists of ``str``.
#[pyfunction]
pub(super) fn read_codes<'py>(py: Python<'py>, patch: &PyPatch) -> PyResult<Bound<'py, PyDict>> {
    let found = codes(&patch.patch).map_err(value_error)?;
    let out = PyDict::new(py);
    for (name, text) in CODES.into_iter().zip(found) {
        out.set_item(name, text)?;
    }
    Ok(out)
}

/// The exact times of each patch of a spool; None for one without samples
/// or times, which has no lanes.
#[pyclass(frozen, module = "seis._seis.patch")]
pub(super) struct Grids(Vec<Option<ExactGrid>>);

#[pymethods]
impl Grids {
    /// The time (ns) of sample ``index[i]`` of patch ``patch[i]``, NaT for
    /// an index below 0.
    fn times<'py>(
        &self,
        py: Python<'py>,
        patch: PyReadonlyArray1<'py, i64>,
        index: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let (patch, index) = (patch.as_array(), index.as_array());
        if patch.len() != index.len() {
            return Err(value_error("patch and index differ in length"));
        }
        let time = |(&p, &k): (&i64, &i64)| {
            let grid = usize::try_from(p)
                .ok()
                .and_then(|p| self.0.get(p)?.as_ref());
            match grid {
                _ if k < 0 => Ok(i64::MIN),
                Some(grid) => label(grid, k).map_err(|what| format!("patch {p}: {what}")),
                None => Err(format!("patch {p} has no times")),
            }
        };
        let times = py.detach(|| {
            patch
                .iter()
                .zip(index)
                .map(time)
                .collect::<Result<Vec<_>, _>>()
        });
        Ok(times.map_err(value_error)?.into_pyarray(py))
    }
}

/// The time of sample `k` (ns).
fn label(grid: &ExactGrid, k: i64) -> Result<i64, String> {
    i64::try_from(grid.tick(k.into())).map_err(|_| "its times are out of range".into())
}

/// The grid (ns) of lags: of time differences, or of numbers (s). None where
/// they are not evenly spaced.
fn lag_grid(lags: &Coordinate<'_>) -> Result<Option<ExactGrid>, String> {
    if lags.kind() == LabelKind::Duration {
        return Ok(engine::exact_grid(lags.coord()));
    }
    if let Some(units) = lags
        .units()
        .filter(|u| !engine::same_units(Some(u), Some("s")))
    {
        return Err(format!("its {} is in {units}, not in s", lags.name()));
    }
    let number = |label: dasrust::Result<Option<Label>>| match label {
        Ok(Some(Label::Float(x))) => Ok(Some(x)),
        Ok(Some(Label::Int(k))) => Ok(Some(k as f64)),
        Ok(_) => Ok(None),
        Err(e) => Err(e.to_string()),
    };
    let terms = number(lags.start())?.zip(number(lags.step())?);
    let grid = terms.map(|(start, step)| {
        let grid = engine::lag_grid(start, step, lags.len());
        grid.ok_or_else(|| format!("its {} is out of range", lags.name()))
    });
    grid.transpose()
}

/// One entry per lane, and the grid of each patch's time.
#[derive(Default)]
struct Lanes {
    patch: Vec<i64>,
    row: Vec<i64>,
    start: Vec<i64>,
    end: Vec<i64>,
    npts: Vec<i64>,
    rate: Vec<f64>,
    speed: Vec<f64>,
    lag: Vec<bool>,
    codes: [Vec<String>; 4],
    grids: Vec<Option<ExactGrid>>,
}

impl Lanes {
    /// Add those of the next patch, with `lags` also one whose samples are at
    /// lags; the error says what is wrong with it.
    fn add(&mut self, patch: &Patch, lags: bool) -> Result<(), String> {
        let sizes = || patch.dims().iter().zip(patch.shape());
        let has = |name: &str| patch.dims().iter().any(|dim| dim == name);
        let correlated = lags && has(LAG) && !has("time");
        let name = if correlated { LAG } else { "time" };
        // (what `Patch.correlate` gives has the sources as a dimension too)
        let source = |dim: &str, n| correlated && n == 1 && dim.starts_with("source_");
        let others = sizes().filter(|(dim, n)| *dim != name && !source(dim, **n));
        let others: Vec<String> = others.map(|(dim, _)| dim.clone()).collect();
        let npts = sizes().find(|(dim, _)| *dim == name).map(|(_, n)| *n);
        let (Some(npts), true) = (npts, others.len() < 2) else {
            let dims = patch.dims().join(", ");
            return Err(if correlated {
                format!(
                    "its correlations are of several sources and channels, got ({dims}): select one source"
                )
            } else {
                format!("waveforms have time and at most one other dimension, got ({dims})")
            });
        };
        if patch.dtype().name().starts_with("complex") {
            return Err("its samples are complex".into());
        }
        let time = patch.coordinate(name).map_err(|e| e.to_string())?;
        let (what, grid) = match time.kind() {
            LabelKind::Time => ("times", engine::exact_grid(time.coord())),
            LabelKind::Duration | LabelKind::Float | LabelKind::Int if lags => {
                ("lags", lag_grid(&time)?)
            }
            _ => ("", None),
        };
        self.grids.push(grid);
        let Some(grid) = grid else {
            return match what {
                _ if npts == 0 => Ok(()), // nothing to place
                _ if time.is_blank() => Err(format!("its {name} has no labels")),
                "" if lags => Err(format!("its {name} holds neither times nor lags")),
                "" => Err("its time holds numbers, not times".into()),
                _ if npts == 1 => Err("one sample gives no sampling rate".into()),
                // (seconds made of whole nanoseconds are uneven at high rates)
                "lags" if time.kind() != LabelKind::Duration => {
                    Err("its lags are not evenly spaced: give them as time differences".into())
                }
                _ => Err(format!("its {what} are not evenly spaced")),
            };
        };
        if grid.num <= 0 {
            return Err(format!("its {what} do not increase"));
        }
        let last = npts.saturating_sub(1) as i64;
        let (start, end) = (label(&grid, 0)?, label(&grid, last)?);
        let codes = codes_along(patch, &others)?;
        let rows = codes[0].len();
        let (patches, count) = (self.grids.len(), self.patch.len() + rows);
        self.row.extend(0..rows as i64);
        self.patch.resize(count, patches as i64 - 1);
        self.start.resize(count, start);
        self.end.resize(count, end);
        self.npts.resize(count, npts as i64);
        let (rate, speed) = engine::clock(patch, &grid);
        self.rate.resize(count, rate);
        self.speed.resize(count, speed);
        self.lag.resize(count, what == "lags");
        for (held, codes) in self.codes.iter_mut().zip(codes) {
            held.extend(codes);
        }
        Ok(())
    }
}

/// These rates (Hz), those that are the same to ``SAME_RATE`` of them as the
/// one that most of them have.
#[pyfunction]
pub(super) fn equal_rates<'py>(py: Python<'py>, rates: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
    engine::equal_rates(rates).into_pyarray(py)
}

/// The lanes of a spool in order. Columns with one entry per lane:
/// ``patch`` and ``row`` (where it is), ``start`` and ``end`` (its first
/// and last time, ns), ``npts``, ``rate`` and ``speed`` (`engine::clock`),
/// ``lag`` (whether its times are lags, which only ``lags`` allows) and the
/// codes ``network``, ``station``, ``location`` and ``channel``. And
/// ``grids`` (`Grids`), the exact times of each patch.
#[pyfunction]
#[pyo3(signature = (spool, lags=false))]
pub(super) fn read_lanes<'py>(
    py: Python<'py>,
    spool: &PySpool,
    lags: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (found, codes) = detach_serial(py, |unlocked| {
        let mut found = Lanes::default();
        for (k, patch) in spool.patches()?.iter().enumerate() {
            let added = found.add(patch, lags);
            added.map_err(|what| value_error(format!("{}: {what}", called(k, patch))))?;
        }
        let codes = std::mem::take(&mut found.codes).map(|codes| unlocked.text(codes));
        Ok::<_, PyErr>((found, codes))
    })?;
    let out = Columns::new(py);
    out.put("patch", found.patch)?
        .put("row", found.row)?
        .put("start", found.start)?
        .put("end", found.end)?
        .put("npts", found.npts)?
        .put("rate", found.rate)?
        .put("speed", found.speed)?
        .put("lag", found.lag)?
        .put_value("grids", Grids(found.grids))?;
    for (name, text) in CODES.into_iter().zip(codes) {
        out.put_text(name, text)?;
    }
    Ok(out.into_dict())
}
