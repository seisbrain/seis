//! The lanes of a spool, read in one call: each channel of each patch, as
//! `seis.core._lanes` gives it to the functions on waveforms.

use dasrust::{Coord, Coordinate, LabelKind, Patch, Value};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::engine;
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
    grids: Vec<Option<engine::Grid>>,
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
        let time = patch.coordinate("time").map_err(|e| e.to_string())?;
        let grid = engine::grid(time.coord()).filter(|_| time.kind() == LabelKind::Time);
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
        if grid.1 <= 0 {
            return Err("its times do not increase".into());
        }
        let label = |k: usize| {
            let ns = i64::try_from(engine::tick(grid, k as i64));
            ns.map_err(|_| "its times are out of range".to_string())
        };
        let (start, end) = (label(0)?, label(npts.saturating_sub(1))?);
        let rows = others.iter().map(|(_, n)| **n).product::<usize>();
        let (patches, count) = (self.grids.len(), self.patch.len() + rows);
        self.row.extend(0..rows as i64);
        self.patch.resize(count, patches as i64 - 1);
        self.start.resize(count, start);
        self.end.resize(count, end);
        self.npts.resize(count, npts as i64);
        self.rate.resize(count, engine::rate(grid));
        let along = |c: &Coordinate| c.dims().iter().eq(others.iter().map(|(dim, _)| *dim));
        for (held, (column, name)) in self.codes.iter_mut().zip(CODES) {
            let coord = patch.coordinates().find(|c| c.name() == name && along(c));
            match coord.map(|c| c.coord()) {
                // (one along no dimension can be of any length)
                Some(Coord::Text(text)) if text.values().len() == rows => {
                    held.extend((0..rows).map(|k| text.text(k)));
                }
                // (a patch of one channel may name it in its attrs, either way)
                _ => {
                    let code = attr(patch, name).or_else(|| attr(patch, column));
                    held.resize(count, code.unwrap_or_default());
                }
            }
        }
        Ok(())
    }
}

/// The code an attr of this name holds, as `to_obspy` reads it.
fn attr(patch: &Patch, name: &str) -> Option<String> {
    match patch.attrs().get(name)? {
        Value::Str(code) if !code.is_empty() => Some(code.to_string()),
        Value::Int(code) if *code != 0 => Some(code.to_string()),
        _ => None,
    }
}

/// The lanes of a spool in order. Columns with one entry per lane:
/// ``patch`` and ``row`` (where it is), ``start`` and ``end`` (its first
/// and last time, ns), ``npts``, ``rate`` (Hz) and the codes ``network``,
/// ``station``, ``location`` and ``channel``. And ``grids``, one per patch:
/// the exact terms of its time, as ``Coord.grid`` gives them, None for a
/// patch without samples or times, which has no lanes.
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
        .put_value("grids", found.grids)?;
    for ((column, _), text) in CODES.into_iter().zip(codes) {
        out.put_text(column, text)?;
    }
    Ok(out.into_dict())
}
