//! What joins in one patch of the patches of a spool, along time channel by
//! channel.

use std::collections::{HashMap, HashSet};

use dasrust::{
    Attrs, Error, KINDS, LabelKind, Labels, Merge, Patch, Ratio, Result, Samples, Spool, Value,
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
        out.push((parts[0], onto_first(&members)?));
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
/// have these alike.)
fn onto_first(members: &[Patch]) -> Result<Vec<Patch>> {
    let first: HashMap<_, _> = (members[0].coordinates())
        .filter(|c| c.name() != "time")
        .map(|c| Ok((c.name(), (c, c.labels()?))))
        .collect::<Result<_>>()?;
    let onto = |member: &Patch| {
        let mut coords = vec![];
        for c in member.coordinates() {
            let counts = c.name() == "channel" && c.kind() == LabelKind::Int;
            let alike = |labels: &Option<Labels>| Ok::<_, Error>(counts || *labels == c.labels()?);
            let coord = match first.get(c.name()) {
                Some((like, labels)) if like.kind() == c.kind() && alike(labels)? => like.coord(),
                _ => c.coord(),
            };
            let on = (!member.dims().iter().any(|dim| dim == c.name())).then(|| c.dims().to_vec());
            coords.push((c.name().to_string(), on, coord.clone()));
        }
        let coords = engine::manager(member.dims().to_vec(), coords)?;
        Patch::new(member.data().clone(), coords, member.attrs().clone())
    };
    members.iter().map(onto).collect()
}

/// These groups of patches joined along `dim`, each by itself, in their
/// order. It is one merge, where an attr that no patch has tells the groups
/// apart, which the joined patches do not have.
pub(super) fn merged(groups: Vec<Vec<Patch>>, dim: &str) -> Result<Vec<Patch>> {
    if groups.is_empty() {
        return Ok(vec![]);
    }
    let patches = || groups.iter().flatten();
    let mut tag = String::from("group");
    while patches().any(|patch| patch.attrs().get(&tag).is_some()) {
        tag.push('_');
    }
    // (an attr that is empty everywhere is none to dasrust)
    let stated = |name: &&str| {
        let empty = |value: &Value| matches!(value, Value::Null) || *value == Value::from("");
        patches().any(|patch| patch.attrs().get(name).is_some_and(|value| !empty(value)))
    };
    let kinds = KINDS.into_iter().filter(stated);
    let options = Merge::default().group(kinds.chain([&tag[..]]));
    let with =
        |patch: &Patch, attrs| Patch::new(patch.data().clone(), patch.coords().clone(), attrs);
    let mut members = vec![];
    for (k, group) in groups.iter().enumerate() {
        for patch in group {
            let mut attrs = patch.attrs().clone();
            attrs.insert(&tag, k as i64);
            members.push(with(patch, attrs)?);
        }
    }
    let mut joined = vec![];
    for patch in Spool::new(members)?.merge_with(dim, &options)?.iter() {
        let (patch, mut attrs, mut of) = (patch?, Attrs::new(), 0);
        for (name, value) in patch.attrs().iter() {
            match (name == tag, value) {
                (true, Value::Int(k)) => of = *k,
                (true, _) => {}
                (false, value) => attrs.insert(name, value.clone()),
            }
        }
        joined.push((of, with(&patch, attrs)?));
    }
    joined.sort_by_key(|(of, _)| *of);
    Ok(joined.into_iter().map(|(_, patch)| patch).collect())
}
