//! What joins in one patch: the records of a file, and the patches of a spool
//! channel by channel.
//!
//! One patch for one continuous recording. A miniSEED 2 record states its
//! start to the microsecond, and clocks jitter, so dasrust starts a patch
//! wherever a record is off the grid of those before it (DASDAE/dasrust#45),
//! and one recording is many patches. Here the patches of a file that go on where
//! another ends are joined, by the rule of ObsPy's reader.

use std::collections::{HashMap, HashSet};

use dasrust::{
    Conflict, Error, LabelKind, Labels, Merge, Patch, Ratio, Result, Samples, Spool, Value,
};

use super::engine::{self, Grid};
use super::lanes::{coded, codes_along};

/// The attrs that name a patch or say how it was made.
const OWN: [&str; 3] = ["data_id", "origin_id", "history"];
/// How a record is written, which says nothing of its samples: where these
/// change within a recording, the joined patch has none.
const WRITTEN: [&str; 2] = ["mseed_encoding", "mseed_record_length"];

/// One channel over one patch: the patch, and its row along the channels.
type Part = (usize, usize);

/// Parts of one channel, each going on where the last one ends.
struct Chain {
    parts: Vec<Part>,
    /// The grid of the last part.
    grid: Grid,
}

/// The time of sample `k`, in fractions of a tick as fine as the step's.
fn due((origin, num, den, _, phase): Grid, k: i64) -> i128 {
    origin * den + phase + i128::from(k) * num
}

/// The label of sample `k` in ticks, rounded down.
fn label(grid: Grid, k: i64) -> i128 {
    due(grid, k).div_euclid(grid.2)
}

/// How far `next` starts from where `grid` goes on, in fractions of a tick;
/// None where their steps differ.
fn off(grid: Grid, next: Grid) -> Option<i128> {
    let alike = (grid.1, grid.2) == (next.1, next.2);
    alike.then(|| due(next, 0) - due(grid, grid.3))
}

/// The channels of a miniSEED patch, the dimension they lie along, and its
/// times; None for any other patch, and for times on no one grid.
fn channels(patch: &Patch) -> Option<(Vec<String>, &str, Grid)> {
    let ids = patch.coordinate("source_id").ok()?;
    let [dim] = ids.dims() else { return None };
    let Ok(Some(Labels::Text(ids))) = ids.labels() else {
        return None;
    };
    let grid = engine::grid(patch.coordinate("time").ok()?.coord())?;
    (grid.1 > 0 && grid.3 > 0).then_some((ids, dim, grid))
}

/// Whether two patches agree in all but their times, their names and how
/// their records are written.
fn alike(a: &Patch, b: &Patch) -> bool {
    fn stated(patch: &Patch) -> impl Iterator<Item = (&str, &Value)> {
        let attrs = patch.attrs().iter();
        attrs.filter(|(name, _)| !OWN.contains(name) && !WRITTEN.contains(name))
    }
    a.dtype() == b.dtype() && stated(a).eq(stated(b))
}

/// The chains of one channel's parts, which are given in order of time. A
/// part as near to the ends of two chains, as where windows of one recording
/// overlap and their records start together, starts a chain of its own: the
/// file does not say which of the two it goes on.
fn chains(parts: Vec<(Grid, Part)>, patches: &[Patch]) -> Vec<Chain> {
    let mut ended: Vec<Chain> = vec![];
    let mut open: Vec<Chain> = vec![];
    for (grid, part) in parts {
        // (what was due a step or more before this part ends for good)
        let late = |c: &mut Chain| label(c.grid, c.grid.3 + 1) <= label(grid, 0);
        ended.extend(open.extract_if(.., late));
        let near = |c: &Chain| {
            let off = off(c.grid, grid)?.abs();
            let (last, _) = c.parts[c.parts.len() - 1];
            (off * 2 <= grid.1 && alike(&patches[last], &patches[part.0])).then_some(off)
        };
        let mut due: Vec<_> = (open.iter_mut())
            .filter_map(|c| Some((near(c)?, c)))
            .collect();
        due.sort_by_key(|(off, _)| *off);
        match &mut due[..] {
            [(off, chain), rest @ ..] if rest.iter().all(|(other, _)| other != off) => {
                chain.parts.push(part);
                chain.grid = grid;
            }
            _ => open.push(Chain {
                parts: vec![part],
                grid,
            }),
        }
    }
    ended.extend(open);
    ended
}

/// The chains of channels that go through the same patches side by side as
/// one block each: the parts of its first channel, and how many channels.
fn blocks(mut chains: Vec<Vec<Part>>) -> Vec<(Vec<Part>, usize)> {
    chains.sort();
    let mut blocks: Vec<(Vec<Part>, usize)> = vec![];
    for parts in chains {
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

/// The patches of one file, those joined that hold one recording of the
/// same channels: a gap stays a gap, an overlap of more than half a sample
/// leaves two patches with every sample, and patches that differ in an attr
/// other than those of `WRITTEN` stay apart. No samples are read.
pub(super) fn joined(patches: Vec<Patch>) -> Result<Vec<Patch>> {
    if patches.len() < 2 {
        return Ok(patches);
    }
    let held: Vec<_> = patches.iter().map(channels).collect();
    let mut by_channel: HashMap<&str, Vec<(Grid, Part)>> = HashMap::new();
    let mut out = vec![];
    for (k, held) in held.iter().enumerate() {
        let Some((ids, _, grid)) = held else {
            out.push(((k, 0), vec![patches[k].clone()]));
            continue;
        };
        for (row, id) in ids.iter().enumerate() {
            by_channel.entry(id).or_default().push((*grid, (k, row)));
        }
    }
    let mut found = vec![];
    for mut parts in by_channel.into_values() {
        parts.sort_by_key(|&(grid, part)| (label(grid, 0), part));
        found.extend(chains(parts, &patches).into_iter().map(|c| c.parts));
    }
    if found.iter().all(|parts| parts.len() == 1) {
        return Ok(patches);
    }
    let dim = |k: usize| held[k].as_ref().map_or("", |(_, dim, _)| *dim);
    for (parts, rows) in blocks(found) {
        out.push((parts[0], one(cut(&patches, dim, &parts, rows)?)));
    }
    out.sort_by_key(|(part, _)| *part);
    Ok(out.into_iter().flat_map(|(_, patches)| patches).collect())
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
/// have codes the dimensions, the step and who they are, a channel or all
/// of a patch's.
type Same<C> = (String, Option<(Vec<String>, Option<Ratio<i128>>, C)>);

/// The patches of a spool in the groups to join along time, each in the
/// order given. Where a patch has codes, and no two channels of it the same,
/// the codes say what a channel is: those that go through the same patches
/// side by side are a group, cut from patches that hold others too, so that
/// each channel joins with its own next piece however the files group them.
/// Other patches are groups by all their codes. The engine would join steps
/// up to 5 % apart on one grid, seconds from where the samples were
/// recorded, which codes do not ask for: it is left the patches without.
/// Patches without samples are left out.
pub(super) fn by_channel(patches: Vec<Patch>) -> Result<Vec<Vec<Patch>>> {
    let mut whole: HashMap<Same<_>, Vec<usize>> = HashMap::new();
    let mut each: HashMap<Same<_>, Vec<Part>> = HashMap::new();
    let on: Vec<Vec<String>> = patches.iter().map(coded).collect();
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
        let step = engine::step_exact(patch.coordinate("time")?.coord());
        let dims = patch.dims().to_vec();
        let id = |row: usize| codes.each_ref().map(|code| code[row].clone());
        let ids: Vec<_> = (0..codes[0].len()).map(id).collect();
        let apart = ids.iter().collect::<HashSet<_>>().len() == ids.len();
        if !apart || on[k].len() > 1 {
            let same = (dtype, Some((dims, step, (on[k].clone(), codes))));
            whole.entry(same).or_default().push(k);
            continue;
        }
        for (row, id) in ids.into_iter().enumerate() {
            let same = (dtype.clone(), Some((dims.clone(), step, id)));
            each.entry(same).or_default().push((k, row));
        }
    }
    let spans: Vec<_> = patches.iter().map(span).collect::<Result<_>>()?;
    let runs = each.into_values().flat_map(|parts| near(parts, &spans));
    let dim = |k: usize| on[k].first().map_or("", |dim| &dim[..]);
    let mut out: Vec<(Part, Vec<Patch>)> = vec![];
    for (parts, rows) in blocks(runs.collect()) {
        let members = cut(&patches, dim, &parts, rows)?;
        out.push((parts[0], onto_first(&members, None)?));
    }
    for of in whole.into_values() {
        out.push(((of[0], 0), of.iter().map(|&k| patches[k].clone()).collect()));
    }
    out.sort_by_key(|(part, _)| *part);
    Ok(out.into_iter().map(|(_, patches)| patches).collect())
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
/// same, and its numbers of the channels, which only count those of a file.
/// (A channel cut from a patch of several keeps the step between the numbers
/// and the width of the longest text, and dasrust joins only patches that
/// have these alike.) With `due`, the first one's grid, the times go on from
/// one member to the next on it.
fn onto_first(members: &[Patch], due: Option<Grid>) -> Result<Vec<Patch>> {
    let first: HashMap<_, _> = (members[0].coordinates())
        .filter(|c| c.name() != "time")
        .map(|c| Ok((c.name(), (c, c.labels()?))))
        .collect::<Result<_>>()?;
    let mut due = due;
    let onto = |member: &Patch| {
        let mut coords = vec![];
        for c in member.coordinates() {
            let counts = c.name() == "channel" && c.kind() == LabelKind::Int;
            let alike = |labels: &Option<Labels>| Ok::<_, Error>(counts || *labels == c.labels()?);
            let coord = match (first.get(c.name()), &mut due) {
                (Some((like, labels)), _) if like.kind() == c.kind() && alike(labels)? => {
                    like.coord().clone()
                }
                (_, Some((origin, num, den, _, phase))) if c.name() == "time" => {
                    let count = c.len() as i64;
                    let start = *origin + phase.div_euclid(*den);
                    let grid = (start, *num, *den, count, phase.rem_euclid(*den));
                    *phase += i128::from(count) * *num;
                    engine::of_grid(grid, "<M8[ns]", c.units().map(String::from))?
                }
                _ => c.coord().clone(),
            };
            let on = (!member.dims().iter().any(|dim| dim == c.name())).then(|| c.dims().to_vec());
            coords.push((c.name().to_string(), on, coord));
        }
        let coords = engine::manager(member.dims().to_vec(), coords)?;
        Patch::new(member.data().clone(), coords, member.attrs().clone())
    };
    members.iter().map(onto).collect()
}

/// The members as one patch, or as they are where dasrust does not make one
/// of them, or one of uneven times (where the step is under 100 ns).
fn one(members: Vec<Patch>) -> Vec<Patch> {
    if members.len() == 1 {
        return members;
    }
    let written = |p: &Patch| WRITTEN.map(|name| p.attrs().get(name).cloned());
    let first = written(&members[0]);
    let conflict = if members.iter().all(|p| written(p) == first) {
        Conflict::Raise
    } else {
        Conflict::Drop
    };
    let options = Merge::default().conflict(conflict);
    // (the times leave dasrust's merge nothing to fit: the joined patch has
    // the start of the first record and the step of the file, as in ObsPy,
    // also where the clock drifts)
    let time = members[0].coordinate("time").expect("parts have times");
    let merged = onto_first(&members, engine::grid(time.coord()))
        .and_then(Spool::new)
        .and_then(|spool| spool.merge_with("time", &options))
        .and_then(|spool| spool.iter().collect::<Result<Vec<_>>>());
    match merged {
        Ok(merged) if merged.len() == 1 && channels(&merged[0]).is_some() => merged,
        _ => members,
    }
}
