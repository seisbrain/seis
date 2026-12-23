//! HDBSCAN, the clusters of points by density of Campello, Moulavi and
//! Sander (2013, doi:10.1007/978-3-642-37456-2_14), written from the paper.
//!
//! Two points are as far apart as the largest of their distance and the
//! distances of each to its `min_points`-th neighbour. As a limit on this
//! distance falls, the points fall apart into groups, and those of at least
//! `min_points` are the clusters of a hierarchy. Of these, the ones with the
//! greatest excess of mass are taken.
//!
//! In the paper a cluster has every point that is in its group when it splits
//! from others. Where groups are far apart that is at a low density, and noise
//! from between them is in it. Here its points are those of at least a part,
//! `least_density`, of the density that half of them have.
//!
//! The group of all points is not a cluster in the paper, as it is there at
//! any density, so it holds all noise, and nothing tells its excess of mass.
//! Here its points are those of at least half the density that half of the
//! points have, and its excess of mass is what they have above that.

use seis_core::groups::root;

/// Distances are not taken as smaller than this, so that points at one place
/// have a density.
const MIN_DISTANCE: f64 = 1e-9;
/// The most distances that are held for each point at a time.
const MAX_HELD: usize = 32;
/// The least density of a point of the group of all points.
const LEAST_OF_ALL: f64 = 0.5;

/// The clusters of `n` points, each a list of points, for a `min_points` of
/// at least 2. `least_density` is that of the clusters within the group of all
/// points; with 0 each has all points of its group, as in the paper. `square` is
/// the square of the distance of two points. The group of all points is a
/// cluster only if `is_one` holds for it.
pub(crate) fn clusters(
    n: usize,
    min_points: usize,
    least_density: f64,
    square: impl Fn(usize, usize) -> f64,
    is_one: impl Fn(&[usize]) -> bool,
) -> Vec<Vec<usize>> {
    if n < min_points {
        return Vec::new();
    }
    // `min_points` points alone are a group, though each has one neighbour less.
    let core = core_distances(n, min_points.min(n - 1), &square);
    let reach = |i: usize, j: usize| square(i, j).max(core[i]).max(core[j]);
    let mut links = spanning_tree(n, reach);
    links.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut hierarchy = Hierarchy::new(n, min_points);
    for (square, i, j) in links {
        hierarchy.join(i, j, square.sqrt());
    }
    hierarchy.chosen(least_density, is_one)
}

/// The distance of each point to the `k`-th nearest of the others, squared as
/// `distance` is.
fn core_distances(n: usize, k: usize, distance: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    if k > MAX_HELD {
        // One point after the other: every pair twice, but nothing is kept.
        let mut row = Vec::with_capacity(n);
        let of = |i: usize| {
            row.clear();
            row.extend((0..n).filter(|&j| j != i).map(|j| distance(i, j)));
            *row.select_nth_unstable_by(k - 1, f64::total_cmp).1
        };
        return (0..n).map(of).collect();
    }
    // The k smallest distances of each point so far, in order, and the last.
    let mut nearest = vec![f64::INFINITY; n * k];
    let mut last = vec![f64::INFINITY; n];
    let mut add = |i: usize, d: f64, last: &mut f64| {
        let row = &mut nearest[i * k..(i + 1) * k];
        let at = row.partition_point(|x| *x <= d);
        row[at..].rotate_right(1);
        row[at] = d;
        *last = row[k - 1];
    };
    for i in 0..n {
        for j in i + 1..n {
            let d = distance(i, j);
            for of in [i, j] {
                if d < last[of] {
                    add(of, d, &mut last[of]);
                }
            }
        }
    }
    last
}

/// The links of a minimum spanning tree and their lengths, by Prim's method:
/// every pair is looked at once, and none is kept.
fn spanning_tree(n: usize, distance: impl Fn(usize, usize) -> f64) -> Vec<(f64, usize, usize)> {
    // Points outside the tree, and the link of each to its nearest inside.
    let mut outside: Vec<(f64, usize, usize)> = (1..n).map(|j| (f64::INFINITY, 0, j)).collect();
    let mut links = Vec::with_capacity(n.saturating_sub(1));
    let mut last = 0;
    while !outside.is_empty() {
        let mut nearest = 0;
        for k in 0..outside.len() {
            let link = &mut outside[k];
            let d = distance(last, link.2);
            if d < link.0 {
                (link.0, link.1) = (d, last);
            }
            if outside[k].0 < outside[nearest].0 {
                nearest = k;
            }
        }
        links.push(outside.swap_remove(nearest));
        last = links[links.len() - 1].2;
    }
    links
}

/// A cluster of the hierarchy. Its points are a run of the list that
/// [`Hierarchy::next`] makes.
struct Cluster {
    first: usize,
    size: usize,
    /// The sum over its points of the density (the inverse of the distance)
    /// at which each leaves it.
    density: f64,
    /// Its size above each density at which it loses points, the highest
    /// first. Its first points are the last to leave.
    sizes: Vec<(f64, usize)>,
    /// The clusters chosen among those within it, and their excess of mass.
    within: Vec<usize>,
    excess_within: f64,
}

impl Cluster {
    /// The least density of its points, `part` of that which half of them
    /// have, and its size at each density from the highest down to that.
    fn dense(&self, part: f64) -> (f64, &[(f64, usize)]) {
        let half = self.sizes.partition_point(|x| 2 * x.1 < self.size);
        let least = part * self.sizes[half].0;
        let n = self.sizes.partition_point(|x| x.0 >= least);
        (least, &self.sizes[..n])
    }
}

/// Points that are joined so far, at the end of a list of their own.
struct Group {
    first: usize,
    last: usize,
    size: usize,
    /// The length of the last links, and the clusters these have joined.
    length: f64,
    clusters: Vec<usize>,
}

/// The hierarchy from the bottom up, by links of increasing length.
struct Hierarchy {
    min_points: usize,
    /// The union-find of the points. The group of a root is the one it has.
    parent: Vec<usize>,
    groups: Vec<Group>,
    /// The point after each one in the list of its group.
    next: Vec<usize>,
    clusters: Vec<Cluster>,
}

impl Hierarchy {
    fn new(n: usize, min_points: usize) -> Self {
        let group = |i| Group {
            first: i,
            last: i,
            size: 1,
            length: 0.0,
            clusters: Vec::new(),
        };
        Self {
            min_points,
            parent: (0..n).collect(),
            groups: (0..n).map(group).collect(),
            next: vec![usize::MAX; n],
            clusters: Vec::new(),
        }
    }

    /// Join the groups of two points. Links of one length count as one step:
    /// what they join piece by piece is no cluster on the way.
    fn join(&mut self, i: usize, j: usize, length: f64) {
        let (i, j) = (root(&mut self.parent, i), root(&mut self.parent, j));
        for root in [i, j] {
            if self.groups[root].length < length {
                self.settle(root);
            }
        }
        // (The points of a cluster stay in front of those that join it.)
        let rank = |k: usize| (!self.groups[k].clusters.is_empty(), self.groups[k].size);
        let (large, small) = if rank(i) < rank(j) { (j, i) } else { (i, j) };
        self.parent[small] = large;
        let clusters = std::mem::take(&mut self.groups[small].clusters);
        let (first, last, size) = {
            let small = &self.groups[small];
            (small.first, small.last, small.size)
        };
        let group = &mut self.groups[large];
        self.next[group.last] = first;
        group.last = last;
        group.size += size;
        group.length = length;
        group.clusters.extend(clusters);
    }

    /// The group of `root` gets no more links of the length it has: make it
    /// one cluster, if it is large enough.
    fn settle(&mut self, root: usize) {
        let group = &mut self.groups[root];
        if group.size < self.min_points {
            return;
        }
        let density = 1.0 / group.length.max(MIN_DISTANCE);
        if let [one] = group.clusters[..] {
            // The points around a cluster have joined it.
            let cluster = &mut self.clusters[one];
            cluster.density += density * (group.size - cluster.size) as f64;
            (cluster.first, cluster.size) = (group.first, group.size);
            cluster.sizes.push((density, group.size));
            return;
        }
        let mut new = Cluster {
            first: group.first,
            size: group.size,
            density: density * group.size as f64,
            sizes: vec![(density, group.size)],
            within: Vec::new(),
            excess_within: 0.0,
        };
        for k in group.clusters.drain(..) {
            let cluster = &mut self.clusters[k];
            let excess = cluster.density - density * cluster.size as f64;
            if excess >= cluster.excess_within {
                new.within.push(k);
                new.excess_within += excess;
            } else {
                new.within.append(&mut cluster.within);
                new.excess_within += cluster.excess_within;
            }
        }
        group.clusters.push(self.clusters.len());
        self.clusters.push(new);
    }

    /// The points of the clusters chosen, once all points are one group.
    fn chosen(mut self, least_density: f64, is_one: impl Fn(&[usize]) -> bool) -> Vec<Vec<usize>> {
        let root = root(&mut self.parent, 0);
        self.settle(root);
        let all = &self.clusters[self.groups[root].clusters[0]];
        let points = |cluster: &Cluster, least: f64| -> Vec<usize> {
            let (_, dense) = cluster.dense(least);
            std::iter::successors(Some(cluster.first), |&i| Some(self.next[i]))
                .take(dense[dense.len() - 1].1)
                .collect()
        };
        let (least, dense) = all.dense(LEAST_OF_ALL);
        let (mut size, mut excess) = (0, 0.0);
        for &(density, with) in dense {
            excess += (density - least) * (with - size) as f64;
            size = with;
        }
        if excess >= all.excess_within {
            let one = points(all, LEAST_OF_ALL);
            if is_one(&one) {
                return vec![one];
            }
        }
        let within = all.within.iter();
        within
            .map(|&k| points(&self.clusters[k], least_density))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::{BTreeMap, BTreeSet};

    type Clusters = BTreeSet<BTreeSet<usize>>;
    /// The least density of the points of a cluster.
    const LEAST: f64 = 1.0 / 3.0;

    fn sets(clusters: Vec<Vec<usize>>) -> Clusters {
        let set = |points: Vec<usize>| {
            let n = points.len();
            let set: BTreeSet<usize> = points.into_iter().collect();
            assert_eq!(set.len(), n);
            set
        };
        clusters.into_iter().map(set).collect()
    }

    /// The groups of `points` that links shorter than `limit` (or as long, if
    /// `closed`) make, of at least `min_points`.
    fn groups(
        points: &BTreeSet<usize>,
        reach: &[Vec<f64>],
        limit: f64,
        closed: bool,
        min_points: usize,
    ) -> Vec<BTreeSet<usize>> {
        let mut left = points.clone();
        let mut out = Vec::new();
        while let Some(i) = left.pop_first() {
            let (mut group, mut new) = (BTreeSet::from([i]), vec![i]);
            while let Some(i) = new.pop() {
                let near = |&j: &usize| reach[i][j] < limit || closed && reach[i][j] == limit;
                let found: Vec<usize> = left.iter().copied().filter(near).collect();
                for j in found {
                    left.remove(&j);
                    group.insert(j);
                    new.push(j);
                }
            }
            if group.len() >= min_points {
                out.push(group);
            }
        }
        out
    }

    /// The points that a cluster keeps, by the definition at the head of this
    /// file, from the density at which each leaves it, and the least density.
    fn kept(density: &BTreeMap<usize, f64>, part: f64) -> (BTreeSet<usize>, f64) {
        let mut order: Vec<f64> = density.values().copied().collect();
        order.sort_by(|a, b| b.total_cmp(a));
        let least = part * order[order.len().div_ceil(2) - 1];
        let dense = density.iter().filter(|x| *x.1 >= least);
        (dense.map(|x| *x.0).collect(), least)
    }

    /// The paper's definition from the top down, with every pair and every
    /// length: the best clusters within `points`, which are a cluster below
    /// the density `born`, and their excess of mass.
    fn best(
        points: &BTreeSet<usize>,
        reach: &[Vec<f64>],
        born: Option<f64>,
        min_points: usize,
    ) -> (f64, Clusters) {
        let (mut cluster, mut mass) = (points.clone(), 0.0);
        let mut leaves = BTreeMap::new();
        let mut lengths: Vec<f64> = points
            .iter()
            .flat_map(|&i| {
                points
                    .iter()
                    .filter(move |j| **j != i)
                    .map(move |&j| (i, j))
            })
            .map(|(i, j)| reach[i][j])
            .collect();
        lengths.sort_by(|a, b| b.total_cmp(a));
        lengths.dedup();
        let excess = |mass: f64, inside: f64, density: f64, cluster: &BTreeSet<usize>| {
            mass + (density - inside) * cluster.len() as f64
        };
        for length in lengths {
            let density = 1.0 / length;
            let parts = groups(&cluster, reach, length, false, min_points);
            if parts.len() == 1 {
                let lost = (cluster.len() - parts[0].len()) as f64;
                mass += lost * (density - born.unwrap_or(0.0));
                leaves.extend(cluster.difference(&parts[0]).map(|&i| (i, density)));
                cluster = parts.into_iter().next().unwrap();
                continue;
            }
            leaves.extend(cluster.iter().map(|&i| (i, density)));
            let own = excess(mass, born.unwrap_or(0.0), density, &cluster);
            let (mut within, mut chosen) = (0.0, Clusters::new());
            for part in &parts {
                let (excess, best) = best(part, reach, Some(density), min_points);
                within += excess;
                chosen.extend(best);
            }
            return if born.is_some() && own >= within {
                (own, Clusters::from([kept(&leaves, LEAST).0]))
            } else {
                (within, chosen)
            };
        }
        unreachable!("a cluster ends at its shortest link")
    }

    /// All points as one cluster: its excess of mass and its points.
    fn all_as_one(n: usize, reach: &[Vec<f64>], min_points: usize) -> (f64, BTreeSet<usize>) {
        let mut lengths: Vec<f64> = reach.iter().flatten().copied().collect();
        lengths.sort_by(|a, b| b.total_cmp(a));
        lengths.dedup();
        let mut left: BTreeSet<usize> = (0..n).collect();
        let mut density = BTreeMap::new();
        for length in lengths {
            let parts = groups(&left, reach, length, false, min_points);
            let stay = match &parts[..] {
                [one] => one.clone(),
                _ => BTreeSet::new(),
            };
            density.extend(left.difference(&stay).map(|&i| (i, 1.0 / length)));
            left = stay;
        }
        let (points, least) = kept(&density, 0.5);
        (points.iter().map(|i| density[i] - least).sum(), points)
    }

    fn by_definition(points: &[[f64; 2]], min_points: usize, one: bool) -> Clusters {
        let d = |i: usize, j: usize| {
            ((points[i][0] - points[j][0]).powi(2) + (points[i][1] - points[j][1]).powi(2)).sqrt()
        };
        let n = points.len();
        let core: Vec<f64> = (0..n)
            .map(|i| {
                let mut row: Vec<f64> = (0..n).filter(|&j| j != i).map(|j| d(i, j)).collect();
                row.sort_by(f64::total_cmp);
                row[min_points.min(n - 1) - 1]
            })
            .collect();
        let reach: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| d(i, j).max(core[i]).max(core[j])).collect())
            .collect();
        let (within, clusters) = best(&(0..n).collect(), &reach, None, min_points);
        let (excess, all) = all_as_one(n, &reach, min_points);
        if one && excess >= within {
            return Clusters::from([all]);
        }
        clusters
    }

    fn found(points: &[[f64; 2]], min_points: usize, one: bool) -> Clusters {
        let square = |i: usize, j: usize| {
            (points[i][0] - points[j][0]).powi(2) + (points[i][1] - points[j][1]).powi(2)
        };
        sets(clusters(points.len(), min_points, LEAST, square, |_| one))
    }

    proptest! {
        /// Also on a grid of whole numbers, where many links are equally long.
        #[test]
        fn as_defined(
            points in proptest::collection::vec(proptest::array::uniform2(0.0..12.0f64), 5..45),
            whole in proptest::bool::ANY,
            min_points in 2usize..5,
            one in proptest::bool::ANY,
        ) {
            let mut points = points;
            if whole {
                for x in points.as_flattened_mut() {
                    *x = x.round();
                }
                points.sort_by(|a, b| a.partial_cmp(b).unwrap());
                points.dedup();
            }
            prop_assume!(points.len() >= min_points);
            let clusters = found(&points, min_points, one);
            prop_assert_eq!(&clusters, &by_definition(&points, min_points, one));
            // The order of the points doesn't matter.
            let n = points.len();
            points.reverse();
            let turned = found(&points, min_points, one)
                .iter()
                .map(|set| set.iter().map(|i| n - 1 - i).collect())
                .collect();
            prop_assert_eq!(clusters, turned);
        }
    }

    #[test]
    fn two_groups_and_a_lone_point() {
        let mut points: Vec<[f64; 2]> = (0..8).map(|i| [i as f64 * 0.1, 0.0]).collect();
        points.extend((0..8).map(|i| [i as f64 * 0.1, 9.0]));
        points.push([20.0, 4.0]);
        let expected = Clusters::from([(0..8).collect(), (8..16).collect()]);
        assert_eq!(found(&points, 3, false), expected);
        // Two groups are the better answer than all points.
        assert_eq!(found(&points, 3, true), expected);
        assert!(found(&points[..2], 3, true).is_empty());
    }

    #[test]
    fn the_smallest_group() {
        let points = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]];
        assert_eq!(found(&points, 3, true), Clusters::from([(0..3).collect()]));
        assert!(found(&points, 4, true).is_empty());
    }

    /// Both ways to find the core distances are those of the definition.
    #[test]
    fn core_distances_of_few_and_many() {
        let mut rng = seis_core::rng::Rng::new(2);
        let points: Vec<f64> = (0..90).map(|_| (rng.uniform() * 50.0).round()).collect();
        let distance = |i: usize, j: usize| (points[i] - points[j]).powi(2);
        for k in [1, 4, MAX_HELD, MAX_HELD + 1, 89] {
            for (i, core) in core_distances(90, k, distance).into_iter().enumerate() {
                let mut row: Vec<f64> = (0..90).map(|j| distance(i, j)).collect();
                row.sort_by(f64::total_cmp);
                // (The first is the point itself.)
                assert_eq!(core, row[k]);
            }
        }
    }

    /// A group with scattered points around it: these are far below half of
    /// its density, and too few and too far apart for a cluster of their own.
    #[test]
    fn one_group() {
        let mut points: Vec<[f64; 2]> = (0..20).map(|i| [i as f64 * 0.1, 0.0]).collect();
        points.extend([[5.0, 5.0], [-4.0, 1.0], [2.0, -7.0], [9.0, 0.0]]);
        assert!(found(&points, 3, false).is_empty());
        let expected = Clusters::from([(0..20).collect()]);
        assert_eq!(found(&points, 3, true), expected);
        assert_eq!(found(&points[..20], 3, true), expected);
    }

    /// Two groups far apart: the points around each are in its group when the
    /// two split, but only the one that is as close as the others is of it.
    #[test]
    fn scattered_points_near_a_group() {
        let line = |y: f64| (0..20).map(move |i| [i as f64 * 0.1, y]);
        let mut points: Vec<[f64; 2]> = line(0.0).chain(line(50.0)).collect();
        points.extend([[2.1, 0.0], [5.0, 5.0], [-4.0, 1.0], [2.0, 57.0]]);
        let expected = Clusters::from([(0..20).chain([40]).collect(), (20..40).collect()]);
        assert_eq!(found(&points, 3, false), expected);
        // Without a least density each has all that are nearer to it.
        let square = |i: usize, j: usize| {
            let (a, b) = (points[i], points[j]);
            (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
        };
        let whole = [
            (0..20).chain(40..43).collect(),
            (20..40).chain([43]).collect(),
        ];
        let all = clusters(points.len(), 3, 0.0, square, |_| false);
        assert_eq!(sets(all), Clusters::from(whole));
    }

    #[test]
    fn points_at_one_place() {
        let mut points = vec![[1.0, 1.0]; 6];
        points.extend([[5.0, 5.0]; 6]);
        let expected = Clusters::from([(0..6).collect(), (6..12).collect()]);
        assert_eq!(found(&points, 3, false), expected);
        assert!(found(&points[..6], 3, false).is_empty());
    }
}
