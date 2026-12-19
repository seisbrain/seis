//! What seis needs of patches that dasrust's facade does not offer yet,
//! taken from its engine, `dasrust-core`: coordinates from arrays and from
//! any two of start, stop and step, a manager whose coordinates ride
//! several dimensions, their labels in place and their equality, and the
//! number of the engine's threads (DASDAE/dasrust#35). The engine's API is
//! not stable, so nothing outside this file names it, and both crates are
//! pinned to one release.

use std::ffi::c_void;
use std::sync::Arc;

use dasrust::{Coord, CoordManager, MAX_INDEX_RUNS, Num, Ratio, Result};
use dasrust_core::coords::build;
use dasrust_core::coords::exact_grid::ExactGrid;
use dasrust_core::coords::request::{self, Data, Held, Request};
use dasrust_core::coords::run::Run;
use dasrust_core::error::Error;
use dasrust_core::manager::build::{Form, Input, get_coord_manager};
use dasrust_core::manager::reshape;
use dasrust_core::units;
use dasrust_core::values::dtype::CoordDType;
use dasrust_core::values::exact::{shortest_decimal, simplest_between};
use dasrust_core::values::{Column, DType, Frac, Store};

pub(super) use dasrust_core::coords::build::Step;

/// What `coord` makes a coordinate of.
#[derive(Default)]
pub(super) struct Spec {
    /// The dtype (numpy's `descr`, native order), shape and C-ordered
    /// bytes of the labels.
    pub labels: Option<(String, Vec<usize>, Vec<u8>)>,
    pub start: Option<Num>,
    pub stop: Option<Num>,
    pub step: Option<Step>,
    pub shape: Option<Vec<usize>>,
    pub units: Option<String>,
}

/// The dtype of numpy's `descr`, and whether it is big-endian.
fn parsed(descr: &str) -> Result<(DType, bool)> {
    let refuse = || Error::coord(format!("Labels of dtype {descr} are not read."));
    Ok(DType::parse(descr).ok_or_else(refuse)?)
}

/// The coordinate dascore's `get_coord` makes of these arguments: evenly
/// spaced labels are found and held as their exact grid.
pub(super) fn coord(spec: Spec) -> Result<Coord> {
    let data = match spec.labels {
        None => None,
        Some((descr, shape, bytes)) => {
            let (dtype, big_endian) = parsed(&descr)?;
            let store = Arc::new(Store::new(dtype, big_endian, shape, bytes));
            Some(Data {
                held: Held::Labels(store),
                units: None,
            })
        }
    };
    Ok(request::get_coord(&Request {
        data: Some(data),
        start: Some(spec.start),
        stop: Some(spec.stop),
        step: Some(spec.step),
        shape: Some(spec.shape),
        units: Some(spec.units.map(Arc::from)),
        limit: MAX_INDEX_RUNS,
        ..Request::default()
    })?)
}

/// A time (or with `delta`, a duration) of `ns` nanoseconds.
pub(super) fn time(ns: i64, delta: bool) -> Num {
    Num::ns(ns, delta)
}

/// The step of `num / den` (seconds, for times).
pub(super) fn fraction(num: i128, den: i128) -> Step {
    Step::Frac(Frac::new(num, den))
}

/// The fraction a float is, None where it is not finite, or out of reach.
fn exact(x: f64) -> Option<Frac> {
    let (mut num, mut den) = (x, 1i128);
    while num.is_finite() && num.fract() != 0.0 {
        (num, den) = (num * 2.0, den.checked_mul(2)?);
    }
    (num.abs() < 2f64.powi(100)).then(|| Frac::new(num as i128, den))
}

/// The simplest fraction within `halves` half-spacings of floats of `x`:
/// with 1, one that `x` is the nearest float to. So a step or a rate given
/// as a float is the number it was written as, and labels made with it do
/// not drift.
pub(super) fn simplest(x: f64, halves: usize) -> Option<Frac> {
    let at = exact(x)?;
    let halfway = |next: fn(f64) -> f64| {
        let other = (0..halves).fold(x, |y, _| next(y));
        at.checked_add(exact(other)?)?.checked_mul(Frac::new(1, 2))
    };
    simplest_between(halfway(f64::next_down)?, halfway(f64::next_up)?)
}

/// Seconds as whole nanoseconds, read as the decimal Python writes them
/// as; None past an int64 of them.
pub(super) fn nanoseconds(seconds: f64) -> Option<i64> {
    let ns = shortest_decimal(seconds)?.checked_mul(Frac::int(1_000_000_000))?;
    i64::try_from(ns.round()).ok()
}

/// The terms of a grid in ticks (nanoseconds, for times): label k is
/// `origin + (phase + k * num) // den`.
pub(super) type Grid = (i128, i128, i128, i64, i128);

/// The exact grid of evenly spaced times or integers: origin, numerator
/// and denominator of the step, count and phase.
pub(super) fn grid(coord: &Coord) -> Option<Grid> {
    match coord.numeric()?.runs() {
        [Run::Exact(g)] => Some((g.origin, g.num, g.den, g.count, g.phase)),
        _ => None,
    }
}

/// Label k of a grid, which may lie outside it.
pub(super) fn tick((origin, num, den, _, phase): Grid, k: i64) -> i128 {
    origin + (phase + i128::from(k) * num).div_euclid(den)
}

/// The labels per second of a grid of times, as the nearest float.
pub(super) fn rate((_, num, den, _, _): Grid) -> f64 {
    Frac::new(den * 1_000_000_000, num).to_f64()
}

/// The coordinate of a grid, its labels of numpy's `descr`.
pub(super) fn of_grid(grid: Grid, descr: &str, units: Option<String>) -> Result<Coord> {
    let (origin, num, den, count, phase) = grid;
    if den < 1 {
        return Err(Error::coord("A grid's denominator is positive.").into());
    }
    let run = Run::Exact(ExactGrid::new(origin, num, den, count, 0, phase)?);
    let dtype = CoordDType::native(parsed(descr)?.0);
    let coord = build::from_runs(vec![run], Some(dtype), units.map(Arc::from), None)?;
    Ok(Coord::Numeric(Arc::new(coord)))
}

/// What turns a number of `units` into metres; None for units of no
/// length. A number without units is one of metres.
pub(super) fn metres(units: Option<&str>) -> Option<f64> {
    match units::factors(units, Some("m"), &mut Default::default())? {
        None => Some(1.0),
        Some([first, add, second]) => (add.float() == 0.0).then(|| first.float() * second.float()),
    }
}

/// The manager of these coordinates, each on the dimensions named, or a
/// dimension itself.
pub(super) fn manager(
    dims: Vec<String>,
    coords: Vec<(String, Option<Vec<String>>, Coord)>,
) -> Result<CoordManager> {
    let inputs: Vec<Input> = coords
        .into_iter()
        .map(|(name, on, coord)| Input {
            name,
            form: match on {
                None => Form::Simple,
                Some(dims) => Form::Nested {
                    dims,
                    shape: coord.shape().to_vec(),
                },
            },
            coord: Some(coord),
        })
        .collect();
    // (no dimensions: the manager of one number, not of no data)
    let shape = dims.is_empty().then(Vec::new);
    Ok(get_coord_manager(
        &inputs,
        Some(dims),
        shape,
        &[],
        MAX_INDEX_RUNS,
    )?)
}

/// Whether two managers are equal as dascore compares them.
pub(super) fn same_coords(a: &CoordManager, b: &CoordManager) -> Result<bool> {
    Ok(reshape::equals(a, b)?)
}

/// Whether two coordinates are equal as dascore compares a manager's.
pub(super) fn same_coord(a: &Coord, b: &Coord) -> Result<bool> {
    // each the one coordinate, on no dimension, of a manager
    let lone = |c: &Coord| manager(vec![], vec![("x".into(), Some(vec![]), c.clone())]);
    same_coords(&lone(a)?, &lone(b)?)
}

/// Whether two texts name the same units, as dascore compares them (`m/s`
/// and `m / s`); None or empty for no units.
pub(super) fn same_units(a: Option<&str>, b: Option<&str>) -> bool {
    a == b || units::matched(a, b, &mut Default::default()).unwrap_or(false)
}

/// The exact step of evenly spaced labels: seconds, for times. A
/// coordinate of no labels may state one too.
pub(super) fn step_exact(coord: &Coord) -> Option<Ratio<i128>> {
    let coord = coord.numeric()?;
    let stated = match coord.fraction_step {
        Some(Step::Frac(f)) => Some(f),
        _ => None,
    };
    let f = coord.step_exact().or(stated)?;
    Some(Ratio::new(f.num, f.den))
}

/// Whether labels are evenly spaced.
pub(super) fn evenly_sampled(coord: &Coord) -> bool {
    coord.numeric().is_some_and(|c| c.evenly_sampled())
}

/// The least and the greatest label of a numeric coordinate; None for
/// text, or where they are unknown.
pub(super) fn extremes(coord: &Coord) -> Result<Option<(Num, Num)>> {
    match coord.numeric() {
        Some(c) if !coord.partial() => Ok(Some((c.min()?, c.max()?))),
        _ => Ok(None),
    }
}

/// The labels of a numeric coordinate, times in nanoseconds: a column that
/// keeps its memory for as long as it lives. With it, whether it holds
/// durations, None where it holds no times.
pub(super) fn column(coord: &Coord) -> Result<(Column, Option<bool>)> {
    let column = coord.labels()?;
    if let Column::Time(_, unit) = column {
        let ns = DType::ns(unit.delta);
        let cast = column.try_cast(&ns).map_err(Error::from)?;
        let cast = cast.expect("a time column casts to another unit");
        return Ok((cast, Some(unit.delta)));
    }
    Ok((column.clone(), None))
}

/// Where a column's labels lie: the address of the first, the bytes
/// between one and the next, and the numpy dtype (its `str`) of their
/// bytes.
pub(super) fn memory(column: &Column) -> (*const c_void, isize, String) {
    let dtype = column.dtype();
    let item = dtype.itemsize();
    let (buffer, start, stride) = column.layout();
    let first = buffer.bytes().as_ptr().wrapping_add(start * item);
    (first.cast(), stride * item as isize, dtype.descr(false))
}

/// Give the engine's pool this many threads, where it has not started.
/// `DASRUST_NUM_THREADS` still comes first.
pub(super) fn set_threads(threads: usize) {
    dasrust_core::pool::set_threads(Some(threads));
}
