//! The lanes of a spool, read in one call: each channel of each patch, as
//! `seis.core._lanes` gives it to the functions on waveforms.

use dasrust::{Coordinate, LabelKind, Labels, Patch, Value};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::PyPatch;
use super::engine::{self, ExactGrid};
use super::spool::PySpool;
use super::values::raised;
use crate::common::{Columns, detach_serial, value_error};

/// Each column of codes, and the coordinate that holds them.
const CODES: [(&str, &str); 4] = [
    ("network", "network"),
    ("station", "station"),
    ("location", "location"),
    ("channel", "seed_channel"),
];

/// The codes of each channel of a patch, in the order of `CODES`. A code is
/// text or an integer: labels along the channels (a coordinate of the name,
/// or `channel` where it holds text: its numbers are positions), one label
/// along no dimension, or an attr, for every channel. "" without one.
pub(super) fn codes(patch: &Patch) -> Result<[Vec<String>; 4], String> {
    let others = patch.dims().iter().filter(|dim| *dim != "time");
    codes_along(patch, &others.cloned().collect::<Vec<_>>())
}

/// The dimensions the codes of a patch lie along: of spectra, the channels
/// and not the frequencies beside them. All but time, where each code is
/// one for the patch.
pub(super) fn coded(patch: &Patch) -> Vec<String> {
    let named = |c: &Coordinate<'_>| {
        let text = c.kind() == LabelKind::Text;
        let mut names = CODES
            .iter()
            .flat_map(|(column, name)| [(column, text), (name, true)]);
        let along = !c.dims().is_empty() && !c.dims().iter().any(|dim| dim == "time");
        along && names.any(|(name, counts)| counts && *name == c.name())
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
    for (held, (column, name)) in out.iter_mut().zip(CODES) {
        let neither = || format!("its {name} is neither text nor an integer");
        let found = patch.coordinates().find(|c| c.name() == name);
        let named = || {
            patch
                .coordinates()
                .find(|c| c.name() == column && c.kind() == LabelKind::Text)
        };
        let labels = match found.or_else(named) {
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
                let attr = |name: &str| match patch.attrs().get(name) {
                    Some(Value::Str(code)) if code.is_empty() => Ok(None),
                    Some(Value::Str(code)) => Ok(Some(code.to_string())),
                    Some(Value::Int(code)) => Ok(Some(code.to_string())),
                    Some(Value::Null) | None => Ok(None),
                    Some(_) => Err(neither()),
                };
                let code = attr(name)?.map_or_else(|| attr(column), |code| Ok(Some(code)))?;
                vec![code.unwrap_or_default(); rows]
            }
            _ => labels,
        };
    }
    Ok(out)
}

/// The codes of each channel of a patch, by name, as lists of ``str``.
#[pyfunction]
pub(super) fn read_codes<'py>(py: Python<'py>, patch: &PyPatch) -> PyResult<Bound<'py, PyDict>> {
    let found = codes(&patch.patch).map_err(value_error)?;
    let out = PyDict::new(py);
    for ((column, _), text) in CODES.into_iter().zip(found) {
        out.set_item(column, text)?;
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

/// One entry per lane, and the grid of each patch's time.
#[derive(Default)]
struct Lanes {
    patch: Vec<i64>,
    row: Vec<i64>,
    start: Vec<i64>,
    end: Vec<i64>,
    npts: Vec<i64>,
    rate: Vec<f64>,
    codes: [Vec<String>; 4],
    grids: Vec<Option<ExactGrid>>,
}

impl Lanes {
    /// Add those of the next patch; the error says what is wrong with it.
    fn add(&mut self, patch: &Patch) -> Result<(), String> {
        let sizes = || patch.dims().iter().zip(patch.shape());
        let others: Vec<_> = sizes().filter(|(dim, _)| *dim != "time").collect();
        let npts = sizes().find(|(dim, _)| *dim == "time").map(|(_, n)| *n);
        let (Some(npts), true) = (npts, others.len() < 2) else {
            let dims = patch.dims().join(", ");
            return Err(format!(
                "waveforms have time and at most one other dimension, got ({dims})"
            ));
        };
        if patch.dtype().name().starts_with("complex") {
            return Err("its samples are complex".into());
        }
        let time = patch.coordinate("time").map_err(|e| e.to_string())?;
        let grid = engine::exact_grid(time.coord()).filter(|_| time.kind() == LabelKind::Time);
        self.grids.push(grid);
        let Some(grid) = grid else {
            return match time.kind() {
                _ if npts == 0 => Ok(()), // nothing to place
                _ if time.is_blank() => Err("its time has no labels".into()),
                LabelKind::Time if npts == 1 => Err("one sample gives no sampling rate".into()),
                LabelKind::Time => Err("its times are not evenly spaced".into()),
                _ => Err("its time holds numbers, not times".into()),
            };
        };
        if grid.num <= 0 {
            return Err("its times do not increase".into());
        }
        let last = npts.saturating_sub(1) as i64;
        let (start, end) = (label(&grid, 0)?, label(&grid, last)?);
        let codes = codes(patch)?;
        let rows = codes[0].len();
        let (patches, count) = (self.grids.len(), self.patch.len() + rows);
        self.row.extend(0..rows as i64);
        self.patch.resize(count, patches as i64 - 1);
        self.start.resize(count, start);
        self.end.resize(count, end);
        self.npts.resize(count, npts as i64);
        self.rate.resize(count, engine::rate(&grid));
        for (held, codes) in self.codes.iter_mut().zip(codes) {
            held.extend(codes);
        }
        Ok(())
    }
}

/// The lanes of a spool in order. Columns with one entry per lane:
/// ``patch`` and ``row`` (where it is), ``start`` and ``end`` (its first
/// and last time, ns), ``npts``, ``rate`` (Hz) and the codes ``network``,
/// ``station``, ``location`` and ``channel``. And ``grids`` (`Grids`), the
/// exact times of each patch.
#[pyfunction]
pub(super) fn read_lanes<'py>(py: Python<'py>, spool: &PySpool) -> PyResult<Bound<'py, PyDict>> {
    let (found, codes) = detach_serial(py, |unlocked| {
        let mut found = Lanes::default();
        for (k, patch) in spool.0.iter().enumerate() {
            let added = found.add(&patch.map_err(raised)?);
            added.map_err(|what| value_error(format!("patch {k}: {what}")))?;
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
        .put_value("grids", Grids(found.grids))?;
    for ((column, _), text) in CODES.into_iter().zip(codes) {
        out.put_text(column, text)?;
    }
    Ok(out.into_dict())
}
