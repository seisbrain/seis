//! Oct-tree importance sampling (`LocOctree`, `octtree.c`).

use std::collections::BTreeMap;

use aseis_core::rng::Rng;

use super::OctTreeParams;
use crate::geometry::GridGeometry;

/// A cell of the oct-tree.
#[derive(Clone, Debug)]
pub struct Node {
    /// Cell centre.
    pub center: [f64; 3],
    /// Cell side lengths.
    pub ds: [f64; 3],
    /// ln(pdf) of the cell including the weight normalization.
    pub value: f64,
    /// Index of the first of 8 children (`[x][y][z]` order), if divided.
    pub children: Option<usize>,
}

impl Node {
    /// Cell volume.
    pub fn volume(&self) -> f64 {
        self.ds[0] * self.ds[1] * self.ds[2]
    }
}

/// Total order key: value, then insertion sequence (later wins ties as in
/// the original binary result tree, where equal values go right).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Key(f64, u64);

impl Eq for Key {}

impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Key {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
    }
}

/// The tree of cells and the result list of leaves ordered by
/// ln(pdf * volume).
pub struct OctTree {
    /// All cells; the first `nx*ny*nz` are the roots.
    pub nodes: Vec<Node>,
    num: [usize; 3],
    orig: [f64; 3],
    ds: [f64; 3],
    results: BTreeMap<Key, usize>,
    keys: Vec<Option<Key>>,
    seq: u64,
}

impl OctTree {
    /// Initial cells covering the search grid (`InitializeOcttree`).
    pub fn new(grid: &GridGeometry, p: &OctTreeParams) -> Self {
        let num = p.init_num_cells;
        let ds: [f64; 3] =
            std::array::from_fn(|a| grid.spacing[a] * (grid.shape[a] - 1) as f64 / num[a] as f64);
        let mut nodes = Vec::with_capacity(num[0] * num[1] * num[2]);
        for ix in 0..num[0] {
            for iy in 0..num[1] {
                for iz in 0..num[2] {
                    let i = [ix, iy, iz];
                    nodes.push(Node {
                        center: std::array::from_fn(|a| {
                            grid.origin[a] + i[a] as f64 * ds[a] + ds[a] / 2.0
                        }),
                        ds,
                        value: -1.0e-30,
                        children: None,
                    });
                }
            }
        }
        Self {
            nodes,
            num,
            orig: grid.origin,
            ds,
            results: BTreeMap::new(),
            keys: Vec::new(),
            seq: 0,
        }
    }

    /// Number of root cells.
    pub fn num_roots(&self) -> usize {
        self.num.iter().product()
    }

    /// Record the evaluated value of leaf `i` (`addResult`). NaN values are
    /// ordered below all others.
    pub fn add_result(&mut self, i: usize, value: f64) {
        let n = &mut self.nodes[i];
        n.value = if value.is_nan() {
            f64::NEG_INFINITY
        } else {
            value
        };
        let key = Key(n.value + n.volume().ln(), self.seq);
        self.seq += 1;
        if self.keys.len() <= i {
            self.keys.resize(i + 1, None);
        }
        if let Some(old) = self.keys[i].replace(key) {
            self.results.remove(&old);
        }
        self.results.insert(key, i);
    }

    /// Leaf with the highest ln(pdf * volume), optionally not smaller than
    /// `min_size` (`getHighestLeafValue`, `getHighestLeafValueMinSize`).
    pub fn best_leaf(&self, min_size: Option<f64>) -> Option<usize> {
        self.results.values().rev().copied().find(|&i| {
            let n = &self.nodes[i];
            n.children.is_none() && min_size.is_none_or(|m| n.ds.iter().all(|&d| d >= m))
        })
    }

    /// Divide leaf `i` into 8 children (`subdivide`); returns the index of
    /// the first child.
    pub fn subdivide(&mut self, i: usize) -> usize {
        let parent = self.nodes[i].clone();
        let ds = parent.ds.map(|d| d / 2.0);
        let first = self.nodes.len();
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..2 {
                    let o = [ix, iy, iz];
                    self.nodes.push(Node {
                        center: std::array::from_fn(|a| {
                            parent.center[a] + (2 * o[a] - 1) as f64 * ds[a] / 2.0
                        }),
                        ds,
                        value: -1.0e-30,
                        children: None,
                    });
                }
            }
        }
        self.nodes[i].children = Some(first);
        // The parent is no longer a leaf; drop it from the result list.
        if let Some(k) = self.keys.get_mut(i).and_then(Option::take) {
            self.results.remove(&k);
        }
        first
    }

    /// Leaf containing `p` (`getLeafNodeContaining`), with the original's
    /// truncating root index and boundary tolerance.
    pub fn leaf_containing(&self, p: [f64; 3]) -> Option<usize> {
        let mut idx = [0usize; 3];
        for a in [2, 1, 0] {
            let d = (p[a] - self.orig[a]) / self.ds[a];
            if a == 0 && d < 0.0 {
                return None;
            }
            // C `(int)` truncation toward zero.
            let i = d as i64;
            let n = self.num[a] as i64;
            if i < 0 || i > n || d.is_nan() {
                return None;
            }
            let i = if i == n {
                if (d - n as f64).abs() < self.ds[a] / 10000.0 {
                    n - 1
                } else {
                    return None;
                }
            } else {
                i
            };
            idx[a] = i as usize;
        }
        let mut node = (idx[0] * self.num[1] + idx[1]) * self.num[2] + idx[2];
        while let Some(first) = self.nodes[node].children {
            let c = &self.nodes[node].center;
            let o: [usize; 3] = std::array::from_fn(|a| usize::from(p[a] >= c[a]));
            node = first + o[0] * 4 + o[1] * 2 + o[2];
        }
        Some(node)
    }

    /// Leaves in increasing order of ln(pdf * volume).
    pub fn leaves(&self) -> impl DoubleEndedIterator<Item = usize> + '_ {
        self.results.values().copied()
    }

    /// Integral of exp(value - vmax) over the leaves (`integrateResultTree`).
    pub fn integral(&self, vmax: f64) -> f64 {
        self.leaves()
            .map(|i| {
                let n = &self.nodes[i];
                (n.value - vmax).exp() * n.volume()
            })
            .sum()
    }

    /// Mean and covariance of the pdf integrated over the leaves (each
    /// leaf a uniform cell), with `integral` from [`OctTree::integral`].
    pub fn moments(&self, vmax: f64, integral: f64) -> ([f64; 3], [[f64; 3]; 3]) {
        let mut mean = [0.0; 3];
        let mut second = [[0.0; 3]; 3];
        for i in self.leaves() {
            let n = &self.nodes[i];
            let w = (n.value - vmax).exp() * n.volume() / integral;
            for a in 0..3 {
                mean[a] += w * n.center[a];
                for b in 0..3 {
                    // second moment of a uniform cell: centre product
                    // plus ds^2/12 on the diagonal
                    let cell = if a == b {
                        n.ds[a] * n.ds[a] / 12.0
                    } else {
                        0.0
                    };
                    second[a][b] += w * (n.center[a] * n.center[b] + cell);
                }
            }
        }
        let cov =
            std::array::from_fn(|a| std::array::from_fn(|b| second[a][b] - mean[a] * mean[b]));
        (mean, cov)
    }

    /// Draw up to `num` samples, visiting leaves from the most probable
    /// (`getScatterSampleResultTree`). Returns samples `[x, y, z, value]`
    /// and the weighted volume of the visited leaves.
    pub fn scatter(
        &self,
        num: usize,
        vmax: f64,
        integral: f64,
        rng: &mut Rng,
    ) -> (Vec<[f64; 4]>, f64) {
        let mut out = Vec::with_capacity(num);
        let mut volume = 0.0;
        for i in self.leaves().rev() {
            if out.len() >= num {
                break;
            }
            let n = &self.nodes[i];
            let vol = n.volume();
            let mut xn = num as f64 * ((n.value - vmax).exp() * vol) / integral;
            let h = n.ds.map(|d| d / 2.0);
            while xn > 0.0 && out.len() < num {
                if xn > 1.0 || xn - xn.trunc() > rng.uniform() {
                    out.push([
                        n.center[0] + (2.0 * rng.uniform() - 1.0) * h[0],
                        n.center[1] + (2.0 * rng.uniform() - 1.0) * h[1],
                        n.center[2] + (2.0 * rng.uniform() - 1.0) * h[2],
                        n.value,
                    ]);
                }
                xn -= 1.0;
            }
            volume += vol * (n.value - vmax).exp();
        }
        (out, volume)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> OctTreeParams {
        OctTreeParams {
            init_num_cells: [2, 2, 1],
            min_node_size: 0.1,
            max_num_nodes: 100,
            num_scatter: 10,
            stop_on_min_node_size: true,
        }
    }

    #[test]
    fn tree_operations() {
        let g = GridGeometry::new([5, 5, 3], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]).unwrap();
        let mut t = OctTree::new(&g, &params());
        assert_eq!(t.num_roots(), 4);
        assert_eq!(t.nodes[0].center, [1.0, 1.0, 1.0]);
        assert_eq!(t.nodes[3].center, [3.0, 3.0, 1.0]);
        for i in 0..3 {
            t.add_result(i, -(i as f64));
        }
        t.add_result(3, f64::NAN);
        assert_eq!(t.best_leaf(None), Some(0));
        let c = t.subdivide(0);
        assert_eq!(t.nodes[c].ds, [1.0, 1.0, 1.0]);
        assert_eq!(t.nodes[c].center, [0.5, 0.5, 0.5]);
        assert_eq!(t.best_leaf(None), Some(1));
        assert_eq!(t.best_leaf(Some(5.0)), None);
        // equal values: the later one wins
        t.add_result(c, -1.0 + 8f64.ln());
        assert_eq!(t.best_leaf(None), Some(c));
        assert_eq!(t.leaf_containing([0.2, 0.7, 0.9]), Some(c));
        assert_eq!(t.leaf_containing([0.2, 1.7, 1.9]), Some(c + 3));
        assert_eq!(t.leaf_containing([3.5, 0.5, 0.5]), Some(2));
        assert_eq!(t.leaf_containing([4.0, 4.0, 2.0]), Some(3));
        assert_eq!(t.leaf_containing([-0.1, 1.0, 1.0]), None);
        // y and z slightly below the origin truncate to the first root
        assert_eq!(t.leaf_containing([3.0, -0.5, 1.0]), Some(2));
        assert_eq!(t.leaf_containing([1.0, 1.0, 9.0]), None);
        assert_eq!(t.leaf_containing([1.0, 1.0, 2.1]), None);
        assert_eq!(t.leaf_containing([f64::NAN, 1.0, 1.0]), None);
        let integ = t.integral(0.0);
        assert!(integ > 0.0);
        let mut rng = Rng::for_stream(1, 0);
        let (s, vol) = t.scatter(10, 0.0, integ, &mut rng);
        assert_eq!(s.len(), 10);
        assert!(vol > 0.0);
        let (s0, _) = t.scatter(0, 0.0, integ, &mut rng);
        assert!(s0.is_empty());
    }
}
