//! One patch for one continuous recording. A miniSEED 2 record states its
//! start to the microsecond, and clocks jitter, so dasrust starts a patch
//! wherever a record is off the grid of those before it (DASDAE/dasrust#45),
//! and one recording is many patches. Here the patches of a file that go on where
//! another ends are joined, by the rule of ObsPy's reader.

use std::collections::HashMap;

use dasrust::{Conflict, Labels, Merge, Patch, Result, Samples, Spool, Value};

use super::engine::{self, Grid};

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
    for (parts, rows) in blocks(found) {
        let mut members = vec![];
        for &(k, row) in &parts {
            let (ids, dim, _) = held[k].as_ref().expect("a part is of channels");
            let span = Samples::Range(Some(row as i64), Some((row + rows) as i64));
            members.push(if rows == ids.len() {
                patches[k].clone()
            } else {
                patches[k].iselect(&[(dim, span)])?
            });
        }
        out.push((parts[0], one(members)));
    }
    out.sort_by_key(|(part, _)| *part);
    Ok(out.into_iter().flat_map(|(_, patches)| patches).collect())
}

/// The members with the first one's coordinates and its times going on from
/// one to the next, which leaves dasrust's merge nothing to fit: the joined
/// patch has the start of the first record and the step of the file, as in
/// ObsPy, also where the clock drifts. (A channel cut from a patch of
/// several keeps the step between the channels' numbers and the width of
/// their longest text, and dasrust joins only patches that have these alike.)
fn aligned(members: &[Patch]) -> Result<Vec<Patch>> {
    let first: HashMap<_, _> = (members[0].coordinates())
        .filter(|c| c.name() != "time")
        .map(|c| Ok((c.name(), (c, c.labels()?))))
        .collect::<Result<_>>()?;
    let time = members[0].coordinate("time")?;
    let (origin, num, den, _, phase) = engine::grid(time.coord()).expect("parts have a grid");
    let mut due = phase;
    let onto = |member: &Patch| {
        let mut coords = vec![];
        for c in member.coordinates() {
            let coord = match first.get(c.name()) {
                Some((like, labels)) if *labels == c.labels()? => like.coord().clone(),
                _ if c.name() == "time" => {
                    let count = c.len() as i64;
                    let start = origin + due.div_euclid(den);
                    let grid = (start, num, den, count, due.rem_euclid(den));
                    due += i128::from(count) * num;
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
    let merged = aligned(&members)
        .and_then(Spool::new)
        .and_then(|spool| spool.merge_with("time", &options))
        .and_then(|spool| spool.iter().collect::<Result<Vec<_>>>());
    match merged {
        Ok(merged) if merged.len() == 1 && channels(&merged[0]).is_some() => merged,
        _ => members,
    }
}
