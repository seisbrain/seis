//! What joins in one patch of the patches of a spool, along time channel by
//! channel.

use std::collections::{HashMap, HashSet};

use dasrust::{
    Conflict, Coordinate, Error, LabelKind, Labels, Merge, Num, Patch, Result, Samples, Spool,
};

use super::engine;
use super::lanes::{coded, codes_along};

/// One channel over one patch: the patch, and its row along the channels.
type Part = (usize, usize);

/// The runs of channels that go through the same patches side by side as one
/// block each: the parts of its first channel, and how many channels.
fn blocks(mut runs: Vec<Vec<Part>>) -> Vec<(Vec<Part>, usize)> {
    runs.sort();
    let mut blocks: Vec<(Vec<Part>, usize)> = vec![];
    for parts in runs {
        let beside = |(first, rows): &(Vec<Part>, usize)| {
            let next = first.iter().map(|&(k, row)| (k, row + rows));
            next.eq(parts.iter().copied())
        };
        match blocks.last_mut() {
            Some(block) if beside(block) => block.1 += 1,
            _ => blocks.push((parts, 1)),
        }
    }
    blocks
}

/// The part of each of these patches that holds a block of `rows` channels,
/// which lie along the dimension `on` gives of a patch.
fn cut<'a>(
    patches: &[Patch],
    on: impl Fn(usize) -> &'a str,
    parts: &[Part],
    rows: usize,
) -> Result<Vec<Patch>> {
    let cut = |&(k, row): &Part| {
        let (patch, dim) = (&patches[k], on(k));
        let mut sizes = patch.dims().iter().zip(patch.shape());
        if sizes.any(|(name, n)| name == dim && *n != rows) {
            let span = Samples::Range(Some(row as i64), Some((row + rows) as i64));
            return patch.iselect(&[(dim, span)]);
        }
        Ok(patch.clone())
    };
    parts.iter().map(cut).collect()
}

/// What patches agree in that join along time: their dtype, and where they
/// have codes the dimensions and who they are, a channel or all of a patch's.
type Same<C> = (String, Option<(Vec<String>, C)>);

/// The records of one channel, apart by their rates (`engine::equal_rates`).
fn of_rates<T>(records: Vec<T>, rate: impl Fn(&T) -> f64) -> Vec<Vec<T>> {
    let rates = engine::equal_rates(records.iter().map(rate).collect());
    let mut out: HashMap<u64, Vec<T>> = HashMap::new();
    for (record, rate) in records.into_iter().zip(rates) {
        out.entry(rate.to_bits()).or_default().push(record);
    }
    out.into_values().collect()
}

/// The patches of a spool in the groups to join along time, each in the
/// order given. Where a patch has codes, and no two channels of it the same,
/// the codes say what a channel is: those that go through the same patches
/// side by side are a group, cut from patches that hold others too, so that
/// each channel joins with its own next piece however the files group them.
/// Other patches are groups by all their codes. The records of a channel join
/// where their files state one rate (`engine::clock`), whatever the steps that
/// a clock which drifts gave them. Patches without samples are left out.
pub(super) fn by_channel(patches: Vec<Patch>) -> Result<Vec<Vec<Patch>>> {
    let mut whole: HashMap<Same<_>, Vec<usize>> = HashMap::new();
    let mut each: HashMap<Same<_>, Vec<Part>> = HashMap::new();
    let on: Vec<Vec<String>> = patches.iter().map(coded).collect();
    let rate = |patch: &Patch| {
        let grid = engine::exact_grid(patch.coordinate("time").ok()?.coord())?;
        Some(engine::clock(patch, &grid).0)
    };
    // (one without samples, or evenly spaced times, has none)
    let rates = patches.iter().map(|patch| rate(patch).unwrap_or(f64::NAN));
    let rates: Vec<f64> = rates.collect();
    for (k, patch) in patches.iter().enumerate() {
        if patch.shape().contains(&0) {
            continue;
        }
        let dtype = patch.dtype().name();
        let codes = codes_along(patch, &on[k]);
        let codes = codes.map_err(|why| engine::refused(format!("patch {k}: {why}")))?;
        if codes.iter().flatten().all(String::is_empty) {
            whole.entry((dtype, None)).or_default().push(k);
            continue;
        }
        let dims = patch.dims().to_vec();
        let id = |row: usize| codes.each_ref().map(|code| code[row].clone());
        let ids: Vec<_> = (0..codes[0].len()).map(id).collect();
        let apart = ids.iter().collect::<HashSet<_>>().len() == ids.len();
        if !apart || on[k].len() > 1 {
            let same = (dtype, Some((dims, (on[k].clone(), codes))));
            whole.entry(same).or_default().push(k);
            continue;
        }
        for (row, id) in ids.into_iter().enumerate() {
            let same = (dtype.clone(), Some((dims.clone(), id)));
            each.entry(same).or_default().push((k, row));
        }
    }
    let spans: Vec<_> = patches.iter().map(span).collect::<Result<_>>()?;
    let each = each.into_values();
    let each = each.flat_map(|parts| of_rates(parts, |&(k, _)| rates[k]));
    let runs = each.flat_map(|parts| near(parts, &spans));
    let dim = |k: usize| on[k].first().map_or("", |dim| &dim[..]);
    let mut out: Vec<(Part, Vec<Patch>)> = vec![];
    for (parts, rows) in blocks(runs.collect()) {
        let members = cut(&patches, dim, &parts, rows)?;
        out.push((parts[0], onto_first(&members)?));
    }
    let whole = whole.into_iter().flat_map(|((_, who), of)| match who {
        Some(_) => of_rates(of, |&k| rates[k]),
        None => vec![of],
    });
    for of in whole {
        out.push(((of[0], 0), of.iter().map(|&k| patches[k].clone()).collect()));
    }
    out.sort_by_key(|(part, _)| *part);
    let groups = out.into_iter().map(|(_, patches)| patches);
    groups.map(engine::of_one_rate).collect()
}

/// The patches of one dtype together, as the engine converts none, and none
/// without samples.
pub(super) fn by_dtype(patches: Vec<Patch>) -> Vec<Vec<Patch>> {
    let mut out: Vec<Vec<Patch>> = vec![];
    for patch in patches {
        if patch.shape().contains(&0) {
            continue;
        }
        match out.iter_mut().find(|of| of[0].dtype() == patch.dtype()) {
            Some(of) => of.push(patch),
            None => out.push(vec![patch]),
        }
    }
    out
}

/// Refuses patches that overlap along `dim`, where the engine keeps the samples
/// of one and drops those of the others.
pub(super) fn no_overlap(patches: &[Patch], dim: &str, conflict: Conflict) -> Result<()> {
    let how = Merge::default().conflict(conflict);
    let size = |patch: &Patch| patch.shape().iter().product::<usize>();
    let drops = |patches: &[Patch]| -> Result<bool> {
        let joined = Spool::new(patches.iter().cloned())?.merge_with(dim, &how)?;
        let kept: Result<usize> = joined.iter().map(|patch| Ok(size(&patch?))).sum();
        Ok(kept? < patches.iter().map(size).sum())
    };
    if !drops(patches)? {
        return Ok(());
    }
    // the first patch that overlaps one before it
    let counts: Vec<usize> = (1..=patches.len()).collect();
    let k = counts.partition_point(|&n| !drops(&patches[..n]).unwrap_or(false));
    let ends = engine::extremes(patches[k].coordinate(dim)?.coord())?;
    let label = |x: Num| match x.is_time() {
        true => x.ns_ticks().map_or(f64::NAN, |ns| ns as f64 / 1e9),
        false => x.as_f64(),
    };
    let (first, last) = ends.map_or((f64::NAN, f64::NAN), |(a, b)| (label(a), label(b)));
    Err(engine::refused(format!(
        "{dim}: the patch from {first} to {last} overlaps one before it; \
         concatenate({dim}=None) puts them in one patch"
    )))
}

/// The first and the last time of a patch and the time between two samples,
/// as ticks or numbers; endless where its times are unknown.
fn span(patch: &Patch) -> Result<(f64, f64, f64)> {
    let time = patch.coordinate("time").ok();
    let ends = time.map_or(Ok(None), |time| engine::extremes(time.coord()))?;
    let (first, last) = ends.map_or((f64::NEG_INFINITY, f64::INFINITY), |(first, last)| {
        (first.as_f64(), last.as_f64())
    });
    // (a patch of one sample states the step to the next one)
    let step = match time.as_ref().and_then(|time| engine::grid(time.coord())) {
        Some((_, num, den, ..)) => num as f64 / den as f64,
        None => {
            let steps = time.map_or(0, |time| time.len()).saturating_sub(1).max(1);
            (last - first) / steps as f64
        }
    };
    Ok((first, last, step))
}

/// The parts of one channel in runs of those that may join: where the next
/// one starts within two steps of the end of those before it, which is more
/// than the engine closes. What is a gap away does not join, so it need not
/// be cut out of its patch either.
fn near(mut parts: Vec<Part>, spans: &[(f64, f64, f64)]) -> Vec<Vec<Part>> {
    parts.sort_by(|a, b| spans[a.0].0.total_cmp(&spans[b.0].0).then(a.cmp(b)));
    let mut runs: Vec<Vec<Part>> = vec![];
    let mut reach = f64::NEG_INFINITY;
    for part in parts {
        let (first, last, step) = spans[part.0];
        match runs.last_mut() {
            Some(run) if first - 2.0 * step <= reach => run.push(part),
            _ => runs.push(vec![part]),
        }
        reach = reach.max(last);
    }
    runs
}

/// The members with the first one's coordinates where the labels are the
/// same, and its numbers of the channels, which only count those of a patch.
/// (A channel cut from a patch of several keeps the step between the numbers
/// and the width of the longest text, and dasrust joins only patches that
/// have these alike.)
fn onto_first(members: &[Patch]) -> Result<Vec<Patch>> {
    let first: HashMap<_, _> = (members[0].coordinates())
        .filter(|c| c.name() != "time")
        .map(|c| Ok((c.name(), (c, c.labels()?))))
        .collect::<Result<_>>()?;
    let onto = |c: &Coordinate<'_>| {
        let counts = c.name() == "channel" && c.kind() == LabelKind::Int;
        let alike = |labels: &Option<Labels>| Ok::<_, Error>(counts || *labels == c.labels()?);
        Ok(match first.get(c.name()) {
            Some((like, labels)) if like.kind() == c.kind() && alike(labels)? => like.coord(),
            _ => c.coord(),
        }
        .clone())
    };
    let onto = |member| engine::relabelled(member, onto);
    members.iter().map(onto).collect()
}
