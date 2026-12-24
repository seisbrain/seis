//! What seis needs of patches that dasrust's facade does not offer yet,
//! taken from its engine, `dasrust-core`: coordinates from labels of any
//! dtype and from any two of start, stop and step, or from the terms of
//! their grid, a manager whose coordinates ride several dimensions, their
//! labels in place, and units compared. The engine's API is not stable, so
//! nothing outside this file names it, and both crates are pinned to one
//! revision.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::Arc;

use dasrust::{
    Coord, CoordManager, Coordinate, EngineError, LabelKind, MAX_INDEX_RUNS, Num, Patch, Ratio,
    Result, Value, same_coords,
};
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::coords::request::{self, Data, Held, Request};
use dasrust_core::coords::run::Run;
use dasrust_core::coords::{build, change};
use dasrust_core::error::{Arg, Error, Given};
use dasrust_core::io::kernels::mseed;
use dasrust_core::io::write::Codes;
use dasrust_core::manager::Entry;
use dasrust_core::values::dtype::CoordDType;
use dasrust_core::values::exact::{shortest_decimal, simplest_between};
use dasrust_core::values::{Column, DType, Frac, Store};
use dasrust_core::{pool, units};
use pyo3::prelude::*;

pub(super) use dasrust_core::coords::build::Step;
pub(super) use dasrust_core::coords::exact_grid::ExactGrid;

/// The dtype (numpy's `descr`, native order), shape and C-ordered bytes of
/// labels.
pub(super) type Labels = (String, Vec<usize>, Vec<u8>);

/// What `coord` makes a coordinate of.
#[derive(Default)]
pub(super) struct Spec {
    pub labels: Option<Labels>,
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
        Some(labels) => Some(Data {
            held: Held::Labels(store(labels)?),
            units: None,
        }),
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

/// The coordinate of these labels as they are, evenly spaced or not.
pub(super) fn as_given(labels: Labels) -> Result<Coord> {
    Ok(NumericCoord::from_labels(store(labels)?, None)?.into())
}

fn store((descr, shape, bytes): Labels) -> Result<Arc<Store>> {
    let (dtype, big_endian) = parsed(&descr)?;
    Ok(Arc::new(Store::new(dtype, big_endian, shape, bytes)))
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

/// An exception of Python's as an error that dasrust hands through.
pub(super) fn carrying(why: PyErr) -> dasrust::Error {
    Error::host(Given(Arc::new(why))).into()
}

/// The exception that an error carries through dasrust.
pub(super) fn carried(error: &EngineError) -> Option<PyErr> {
    error.engine().args.iter().find_map(|arg| match arg {
        Arg::Given(Given(held)) => {
            let why = held.downcast_ref::<PyErr>()?;
            Some(Python::attach(|py| why.clone_ref(py)))
        }
        _ => None,
    })
}

/// The dtype of numpy's `name`, such as `"float64"`.
pub(super) fn native(name: &str) -> Option<CoordDType> {
    DType::named(name).map(CoordDType::native)
}

/// `count` lags from `start` on, `step` apart (s), as a grid of nanoseconds,
/// read as the times of `coord` are.
pub(super) fn lag_grid(start: f64, step: f64, count: usize) -> Option<ExactGrid> {
    let step = simplest(step, 4)?.checked_mul(Frac::int(1_000_000_000))?;
    let count = i64::try_from(count).ok()?;
    ExactGrid::new(nanoseconds(start)?.into(), step.num, step.den, count, 0, 0).ok()
}

/// What labels or a coordinate are refused for.
pub(super) fn refused(why: String) -> dasrust::Error {
    Error::coord(why).into()
}

/// The terms of a grid in ticks (nanoseconds, for times): label k is
/// `origin + (phase + k * num) // den`.
pub(super) type Grid = (i128, i128, i128, i64, i128);

/// The exact grid of evenly spaced times or integers.
pub(super) fn exact_grid(coord: &Coord) -> Option<ExactGrid> {
    match coord.numeric()?.runs() {
        [Run::Exact(grid)] => Some(*grid),
        _ => None,
    }
}

/// Its terms: origin, numerator and denominator of the step, count and
/// phase.
pub(super) fn grid(coord: &Coord) -> Option<Grid> {
    exact_grid(coord).map(|g| (g.origin, g.num, g.den, g.count, g.phase))
}

/// The labels per second of a grid of times, as the nearest float.
pub(super) fn rate(grid: &ExactGrid) -> f64 {
    Frac::new(grid.den * 1_000_000_000, grid.num).to_f64()
}

/// The attr with the rate that a patch's file states (Hz).
const STATED: &str = "sample_rate";

/// How far, as a fraction, the clock of a digitizer may run from its stated
/// rate. An attr farther off the labels is of other samples, as that of a
/// patch made of new samples and old attrs.
const CLOCK: f64 = 1e-2;

/// Rates (Hz) this near, as a fraction, are one: a digitizer that measures
/// its rate states it record by record, up to 2e-6 apart within a channel in
/// the files that were looked at, and formats round it, as SAC does the
/// sample spacing.
pub(super) const SAME_RATE: f64 = 1e-5;

/// The rate that the attrs of a patch state.
fn stated(patch: &Patch) -> Option<f64> {
    match patch.attrs().get(STATED) {
        Some(Value::Float(rate)) => Some(*rate),
        Some(Value::Int(rate)) => Some(*rate as f64),
        _ => None,
    }
}

/// The rate of a patch whose time is this grid (Hz), and how fast its clock
/// ran (`rate` of the grid, as a fraction of it). The rate is what its file
/// states, where that is the rate of its labels but for a clock that
/// drifts; else that of the labels, with a speed of 1.
pub(super) fn clock(patch: &Patch, grid: &ExactGrid) -> (f64, f64) {
    let counted = rate(grid);
    let Some(stated) = stated(patch) else {
        return (counted, 1.0);
    };
    let speed = counted / stated;
    match (speed - 1.0).abs() {
        // (the last digits are no drift)
        off if off > 1e-12 && off <= CLOCK => (stated, speed),
        _ => (counted, 1.0),
    }
}

/// These rates, those that are one (`SAME_RATE` from the lowest of them) as
/// the one that most of them have.
pub(super) fn equal_rates(mut rates: Vec<f64>) -> Vec<f64> {
    let mut sorted = rates.clone();
    sorted.sort_by(f64::total_cmp);
    let mut kept: Vec<(f64, f64, usize)> = vec![];
    for equal in sorted.chunk_by(|a, b| a == b) {
        let (rate, count) = (equal[0], equal.len());
        match kept.last_mut() {
            Some((low, most, n)) if rate - *low <= SAME_RATE * *low => {
                if count > *n {
                    (*most, *n) = (rate, count);
                }
            }
            _ => kept.push((rate, rate, count)),
        }
    }
    for rate in &mut rates {
        let at = kept.partition_point(|(low, ..)| low <= rate);
        *rate = kept.get(at.wrapping_sub(1)).map_or(*rate, |of| of.1);
    }
    rates
}

/// What a step made of `from`, stating the rate of its own samples: where
/// it kept each k-th time, that of `from` over k, whatever the clock did.
pub(super) fn restated(made: Patch, from: &Patch) -> Result<Patch> {
    let grid = |patch: &Patch| {
        let time = patch.coordinate("time").ok()?;
        exact_grid(time.coord()).filter(|_| time.kind() == LabelKind::Time)
    };
    let (Some(stated), Some(old), Some(new)) = (from.attrs().get(STATED), grid(from), grid(&made))
    else {
        return Ok(made);
    };
    let times = Frac::new(new.num, new.den).checked_mul(Frac::new(old.den, old.num));
    let rate = match (times.filter(|times| times.den == 1), stated) {
        (Some(times), _) if times.num == 1 => return Ok(made),
        (Some(times), Value::Float(rate)) => rate / times.num as f64,
        _ => rate(&new),
    };
    made.update_attrs([(STATED, rate)])
}

/// These patches, those that state one rate (`equal_rates`) with that of the
/// first of them.
pub(super) fn of_one_rate(patches: Vec<Patch>) -> Result<Vec<Patch>> {
    let rates = patches
        .iter()
        .map(|patch| stated(patch).unwrap_or(f64::NAN));
    let rates = equal_rates(rates.collect());
    let mut firsts: HashMap<u64, Value> = HashMap::new();
    let restate = |(patch, rate): (Patch, f64)| {
        let Some(own) = patch.attrs().get(STATED).filter(|_| !rate.is_nan()) else {
            return Ok(patch);
        };
        let first = firsts.entry(rate.to_bits()).or_insert_with(|| own.clone());
        match own == &*first {
            true => Ok(patch),
            false => patch.update_attrs([(STATED, first.clone())]),
        }
    };
    patches.into_iter().zip(rates).map(restate).collect()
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

/// Whether the engine reads `text` as units.
pub(super) fn reads(text: &str) -> bool {
    units::encoded(text).is_some()
}

/// What turns a number of some units into one of others; None where they
/// measure different things. A number without units is one of the others.
pub(super) fn scale(from: Option<&str>, to: Option<&str>) -> Option<f64> {
    match units::factors(from, to)? {
        None => Some(1.0),
        Some([first, add, second]) => (add.float() == 0.0).then(|| first.float() * second.float()),
    }
}

/// The FDSN source id of a network, station, location and channel code, as
/// miniSEED 3 is written under; None for a channel of other than three
/// letters, or where the codes would not be read back from it.
pub(super) fn source_id(codes: [String; 4]) -> Option<String> {
    let seed = codes[3].chars().count() == 3;
    let codes = Codes {
        source_id: None,
        codes: codes.map(Some),
    };
    seed.then(|| mseed::write::source_id(&codes, 3).ok())?
}

/// The label of a channel by its network, station, location and channel code,
/// as the readers of miniSEED and SAC give it: `NET.STA.LOC.CHA`.
pub(super) fn seed_id(codes: &[String; 4]) -> String {
    mseed::seed_id(codes.each_ref().map(String::as_str))
}

/// A coordinate by its name, and the dimensions it lies on, None for one
/// that is a dimension.
type Named = (String, Option<Vec<String>>, Coord);

/// What `of` gives for each coordinate of a patch, in its place.
fn each_named(patch: &Patch, of: impl Fn(&Coordinate<'_>) -> Result<Coord>) -> Result<Vec<Named>> {
    let named = |c: Coordinate<'_>| {
        let on = (!patch.dims().iter().any(|dim| dim == c.name())).then(|| c.dims().to_vec());
        Ok((c.name().to_string(), on, of(&c)?))
    };
    patch.coordinates().map(named).collect()
}

fn with_coords(patch: &Patch, coords: Vec<Named>) -> Result<Patch> {
    let coords = manager(patch.dims().to_vec(), coords)?;
    Patch::new(patch.data().clone(), coords, patch.attrs().clone())
}

/// The patch with the coordinate that `of` gives for each of its own.
pub(super) fn relabelled(
    patch: &Patch,
    of: impl Fn(&Coordinate<'_>) -> Result<Coord>,
) -> Result<Patch> {
    with_coords(patch, each_named(patch, of)?)
}

/// How far apart, in sampling intervals, the samples of two records may lie
/// and still count as taken together. It turns the phase by 0.03 rad near
/// the highest frequency.
pub(super) const SAME_TIME: f64 = 0.01;

/// The same as a time (ns).
fn same_time(grid: &ExactGrid) -> i128 {
    (grid.step_ticks().to_f64().abs() * SAME_TIME) as i128
}

/// The grid of a patch's times, and its first and last label.
fn times(patch: &Patch) -> Option<(ExactGrid, (i128, i128))> {
    let grid = exact_grid(patch.coordinate("time").ok()?.coord())?;
    Some((grid, grid.end_ticks()?))
}

/// `SAME_TIME` of the records of one channel (ns), 0 where their samples are
/// at no dates or not evenly spaced.
pub(super) fn early(patches: &[Patch]) -> i64 {
    let of = |patch: &Patch| {
        let dates = patch.coordinate("time").ok()?.kind() == LabelKind::Time;
        times(patch)
            .filter(|_| dates)
            .map(|(grid, _)| same_time(&grid))
    };
    let all: Option<Vec<_>> = patches.iter().map(of).collect();
    let least = all.and_then(|all| all.into_iter().min());
    least.and_then(|ns| ns.try_into().ok()).unwrap_or(0)
}

/// The patch with its times later by so many nanoseconds.
pub(super) fn later(patch: Patch, by: i64) -> Result<Patch> {
    if by == 0 {
        return Ok(patch);
    }
    relabelled(&patch, |c| match c.coord().numeric() {
        Some(held) if c.name() == "time" => {
            Ok(Coord::Numeric(change::shifted(held, Num::ns(by, true))?))
        }
        _ => Ok(c.coord().clone()),
    })
}

/// These patches, each at the times of the first one with as many samples
/// whose first and last lie within `SAME_TIME` of its own.
pub(super) fn at_shared_times(patches: Vec<Patch>) -> Result<Vec<Patch>> {
    let mut firsts: BTreeMap<(i64, i128, i128), usize> = BTreeMap::new();
    let mut out: Vec<Patch> = Vec::with_capacity(patches.len());
    for patch in patches {
        let Some((grid, (start, end))) = times(&patch) else {
            out.push(patch);
            continue;
        };
        let (n, within) = (grid.count, same_time(&grid));
        let near = firsts
            .range((n, start - within, i128::MIN)..=(n, start + within, i128::MAX))
            .filter(|((.., other), _)| (other - end).abs() <= within)
            .map(|(_, &first)| first)
            .min();
        let Some(first) = near else {
            firsts.insert((n, start, end), out.len());
            out.push(patch);
            continue;
        };
        out.push(at_times_of(patch, &out[first])?);
    }
    Ok(out)
}

/// The patch at the times of another with as many samples.
fn at_times_of(patch: Patch, other: &Patch) -> Result<Patch> {
    let time = other.coordinate("time")?.coord();
    if grid(time) == grid(patch.coordinate("time")?.coord()) {
        return Ok(patch);
    }
    relabelled(&patch, |c| match c.name() {
        "time" => Ok(time.clone()),
        _ => Ok(c.coord().clone()),
    })
}

/// The patch with these times, each a coordinate of one label on no
/// dimension, in place of its own of the same name.
pub(super) fn dated<const N: usize>(patch: &Patch, times: [(&str, Num); N]) -> Result<Patch> {
    let mut coords = each_named(patch, |c| Ok(c.coord().clone()))?;
    coords.retain(|(name, ..)| !times.iter().any(|(new, _)| new == name));
    for (name, time) in times {
        let past = || refused(format!("{name}: {time:?} is past what nanoseconds hold"));
        let ns = time.ns_ticks().ok_or_else(past)?;
        coords.push((name.into(), Some(vec![]), dasrust::times(&[ns], &[])?));
    }
    with_coords(patch, coords)
}

/// The manager of these coordinates, each on the dimensions named, or a
/// dimension itself. They are kept as they are: the engine's own builder
/// would infer again whether the labels of `as_given` are evenly spaced.
pub(super) fn manager(dims: Vec<String>, coords: Vec<Named>) -> Result<CoordManager> {
    let entries = (coords.into_iter())
        .map(|(name, on, coord)| Entry {
            dims: on.unwrap_or_else(|| vec![name.clone()]),
            name,
            coord,
        })
        .collect();
    // (no dimensions: the manager of one number, not of no data)
    let scalar = dims.is_empty();
    Ok(CoordManager::new(dims, entries, scalar)?)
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
    a == b || units::matched(a, b).unwrap_or(false)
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

/// What keeps the labels of a coordinate in memory for as long as it lives.
pub(super) enum Kept {
    Numbers(Column),
    Text(Arc<Store>),
}

/// The labels of a coordinate, times in nanoseconds. With them, whether they
/// are durations, None where they are no times.
pub(super) fn kept(coord: &Coord) -> Result<(Kept, Option<bool>)> {
    if let Coord::Text(text) = coord {
        return Ok((Kept::Text(text.store().clone()), None));
    }
    let column = coord.labels()?;
    if let Column::Time(_, unit) = column {
        let ns = DType::ns(unit.delta);
        let cast = column.try_cast(&ns).map_err(Error::from)?;
        let cast = cast.expect("a time column casts to another unit");
        return Ok((Kept::Numbers(cast), Some(unit.delta)));
    }
    Ok((Kept::Numbers(column.clone()), None))
}

/// The dtype of the labels that `kept` gives of a coordinate, as numpy
/// spells it: `<U{n}` for text.
pub(super) fn descr(coord: &Coord) -> String {
    match coord {
        Coord::Text(text) => text.store().descr(),
        Coord::Numeric(numbers) => match numbers.dtype.dtype {
            DType::Time(unit) => DType::ns(unit.delta).descr(false),
            ref dtype => dtype.descr(false),
        },
    }
}

/// Where labels lie: the address of the first, the bytes between one and
/// the next, and the numpy dtype (its `str`) of their bytes.
pub(super) fn memory(labels: &Kept) -> (*const c_void, isize, String) {
    let column = match labels {
        Kept::Numbers(column) => column,
        Kept::Text(store) => {
            let first = store.bytes().as_ptr();
            return (first.cast(), store.dtype.itemsize() as isize, store.descr());
        }
    };
    let dtype = column.dtype();
    let item = dtype.itemsize();
    let (buffer, start, stride) = column.layout();
    let first = buffer.bytes().as_ptr().wrapping_add(start * item);
    (first.cast(), stride * item as isize, dtype.descr(false))
}

/// `f` of each item, in order, one item a task on the engine's threads:
/// where they are enough to keep every thread busy, each on its thread
/// alone, which would start others while it waits on parts of its own, and
/// hold the samples of all of them.
pub(super) fn each<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    let alone = items.len() >= pool::threads();
    pool::each(items.len(), |k| match alone {
        true => pool::alone(|| f(&items[k])),
        false => f(&items[k]),
    })
}
