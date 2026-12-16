//! Space-time boxes and their splits (`types.h`/`types.cpp`: `Volume`;
//! `OctoAssociator.cpp`: `Node::split2`).

/// A box in space (km) and time (s), given by its centre and its widths:
/// it spans `x - wx / 2` to `x + wx / 2`, and so on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Volume {
    /// Centre x (km).
    pub x: f64,
    /// Centre y (km).
    pub y: f64,
    /// Centre depth (km, positive down).
    pub z: f64,
    /// Centre time (s).
    pub t: f64,
    /// Width in x (km).
    pub wx: f64,
    /// Width in y (km).
    pub wy: f64,
    /// Width in depth (km).
    pub wz: f64,
    /// Width in time (s).
    pub wt: f64,
}

/// `std::max` of an initializer list: the first of the largest values
/// (NaN never replaces an earlier value).
#[inline]
fn max_of(values: &[f64]) -> f64 {
    let mut m = values[0];
    for &v in &values[1..] {
        if m < v {
            m = v;
        }
    }
    m
}

impl Volume {
    /// A box from its centre and widths.
    #[allow(clippy::too_many_arguments)]
    pub const fn new(x: f64, y: f64, z: f64, t: f64, wx: f64, wy: f64, wz: f64, wt: f64) -> Self {
        Self {
            x,
            y,
            z,
            t,
            wx,
            wy,
            wz,
            wt,
        }
    }

    /// Largest width, a second of time counting as 5 km (`maxw`).
    #[inline]
    pub fn maxw(&self) -> f64 {
        max_of(&[self.wx, self.wy, self.wz, self.wt * 5.0])
    }

    /// Largest spatial width (`maxw_wo_time`).
    #[inline]
    pub fn maxw_wo_time(&self) -> f64 {
        max_of(&[self.wx, self.wy, self.wz])
    }

    /// Lower depth bound.
    #[inline]
    pub fn z_min(&self) -> f64 {
        self.z - self.wz / 2.0
    }

    /// Upper depth bound.
    #[inline]
    pub fn z_max(&self) -> f64 {
        self.z + self.wz / 2.0
    }

    /// Lower time bound.
    #[inline]
    pub fn t_min(&self) -> f64 {
        self.t - self.wt / 2.0
    }

    /// Upper time bound.
    #[inline]
    pub fn t_max(&self) -> f64 {
        self.t + self.wt / 2.0
    }

    /// The two halves across the longest spatial axis (x, then y, then
    /// depth on ties) (`Volume::split2`).
    pub fn split_space(&self) -> [Volume; 2] {
        let m = self.maxw_wo_time();
        let mut a = *self;
        let mut b = *self;
        if m == self.wx {
            a.x = self.x - self.wx / 4.0;
            b.x = self.x + self.wx / 4.0;
            a.wx = self.wx / 2.0;
            b.wx = a.wx;
        } else if m == self.wy {
            a.y = self.y - self.wy / 4.0;
            b.y = self.y + self.wy / 4.0;
            a.wy = self.wy / 2.0;
            b.wy = a.wy;
        } else {
            a.z = self.z - self.wz / 4.0;
            b.z = self.z + self.wz / 4.0;
            a.wz = self.wz / 2.0;
            b.wz = a.wz;
        }
        [a, b]
    }

    /// The two halves across the longest axis of [`Volume::maxw`] (x, y,
    /// depth, then time on ties) (`Node::split2`).
    pub fn split_space_time(&self) -> [Volume; 2] {
        let m = self.maxw();
        let mut a = *self;
        let mut b = *self;
        if m == self.wx {
            a.x = self.x - self.wx / 4.0;
            b.x = self.x + self.wx / 4.0;
            a.wx = self.wx / 2.0;
            b.wx = a.wx;
        } else if m == self.wy {
            a.y = self.y - self.wy / 4.0;
            b.y = self.y + self.wy / 4.0;
            a.wy = self.wy / 2.0;
            b.wy = a.wy;
        } else if m == self.wz {
            a.z = self.z - self.wz / 4.0;
            b.z = self.z + self.wz / 4.0;
            a.wz = self.wz / 2.0;
            b.wz = a.wz;
        } else {
            a.t = self.t - self.wt / 4.0;
            b.t = self.t + self.wt / 4.0;
            a.wt = self.wt / 2.0;
            b.wt = a.wt;
        }
        [a, b]
    }

    /// The boxes of `splits` levels of [`Volume::split_space`], in order,
    /// appended to `out`; a box narrower than `min_size` is not split
    /// further (`Volume::multisplit`). `splits >= 1`.
    pub fn multisplit(&self, splits: u32, min_size: f64, out: &mut Vec<Volume>) {
        debug_assert!(splits >= 1);
        if self.maxw_wo_time() < min_size {
            out.push(*self);
            return;
        }
        let [a, b] = self.split_space();
        if splits == 1 {
            out.push(a);
            out.push(b);
        } else {
            a.multisplit(splits - 1, min_size, out);
            b.multisplit(splits - 1, min_size, out);
        }
    }

    /// Groups of boxes for the location search
    /// (`Volume::grouped_multisplit`): the boxes `splits - grouping_depth`
    /// levels down (the groups, appended to `groups`), each with the boxes
    /// `grouping_depth` levels further down (appended to `children`;
    /// `bounds` gets the end of each group's children). A box narrower
    /// than `min_size` is its own group and only child.
    /// `splits > grouping_depth >= 1`.
    pub fn grouped_multisplit(
        &self,
        splits: u32,
        grouping_depth: u32,
        min_size: f64,
        groups: &mut Vec<Volume>,
        children: &mut Vec<Volume>,
        bounds: &mut Vec<usize>,
    ) {
        debug_assert!(splits >= grouping_depth && grouping_depth >= 1);
        if splits == grouping_depth {
            groups.push(*self);
            self.multisplit(splits, min_size, children);
            bounds.push(children.len());
        } else if self.maxw_wo_time() < min_size {
            groups.push(*self);
            children.push(*self);
            bounds.push(children.len());
        } else {
            let [a, b] = self.split_space();
            a.grouped_multisplit(
                splits - 1,
                grouping_depth,
                min_size,
                groups,
                children,
                bounds,
            );
            b.grouped_multisplit(
                splits - 1,
                grouping_depth,
                min_size,
                groups,
                children,
                bounds,
            );
        }
    }
}

/// Distances from `px` to the nearest and farthest point of the interval
/// `[x - wx / 2, x + wx / 2]` (`VelocityModel::min_max_dist`).
#[inline]
pub(crate) fn min_max_dist(x: f64, wx: f64, px: f64) -> (f64, f64) {
    let lo = x - wx / 2.0;
    let hi = x + wx / 2.0;
    let a = (lo - px).abs();
    let b = (hi - px).abs();
    // std::min(a, b) returns a unless b < a
    let min = if lo <= px && px <= hi {
        0.0
    } else if b < a {
        b
    } else {
        a
    };
    // std::max(a, b) returns a unless a < b
    let max = if a < b { b } else { a };
    (min, max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit() -> Volume {
        Volume::new(0.0, 0.0, 0.0, 0.0, 4.0, 2.0, 1.0, 0.0)
    }

    #[test]
    fn widths_and_bounds() {
        let v = Volume::new(1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 2.0);
        assert_eq!(v.maxw(), 10.0);
        assert_eq!(v.maxw_wo_time(), 6.0);
        assert_eq!((v.z_min(), v.z_max()), (0.0, 6.0));
        assert_eq!((v.t_min(), v.t_max()), (3.0, 5.0));
    }

    #[test]
    fn splits_the_longest_axis_first() {
        let [a, b] = unit().split_space();
        assert_eq!((a.x, b.x, a.wx), (-1.0, 1.0, 2.0));
        // ties go to x, then y
        let v = Volume::new(0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0);
        assert_eq!(v.split_space()[0].wx, 1.0);
        let v = Volume::new(0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 0.0);
        assert_eq!(v.split_space()[0].wy, 1.0);
        let v = Volume::new(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 0.0);
        let [a, b] = v.split_space();
        assert_eq!((a.z, b.z, a.wz), (-0.5, 0.5, 1.0));
    }

    #[test]
    fn space_time_split_counts_a_second_as_5_km() {
        let v = Volume::new(0.0, 0.0, 0.0, 10.0, 4.0, 3.0, 2.0, 1.0);
        let [a, b] = v.split_space_time();
        assert_eq!((a.t, b.t, a.wt), (9.75, 10.25, 0.5));
        let v = Volume::new(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 3.0, 0.5);
        assert_eq!(v.split_space_time()[1].z, 0.75);
        let v = Volume::new(0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 1.0, 0.5);
        assert_eq!(v.split_space_time()[1].y, 0.75);
        let v = Volume::new(0.0, 0.0, 0.0, 0.0, 3.0, 1.0, 1.0, 0.5);
        assert_eq!(v.split_space_time()[1].x, 0.75);
    }

    #[test]
    fn multisplit_stops_at_the_minimum_size() {
        let mut out = Vec::new();
        unit().multisplit(3, 0.1, &mut out);
        assert_eq!(out.len(), 8);
        out.clear();
        unit().multisplit(5, 1.5, &mut out);
        // 4x2x1 -> widths below 1.5 after 3 splits: 2x2x1 (2), 2x1x1 (4), 1x1x1 (8)
        assert_eq!(out.len(), 8);
        assert!(out.iter().all(|v| v.maxw_wo_time() < 1.5));
        out.clear();
        unit().multisplit(2, 10.0, &mut out);
        assert_eq!(out, vec![unit()]);
    }

    #[test]
    fn grouped_multisplit_groups_children() {
        let (mut g, mut c, mut b) = (Vec::new(), Vec::new(), Vec::new());
        let v = Volume::new(0.0, 0.0, 0.0, 0.0, 64.0, 64.0, 64.0, 0.0);
        v.grouped_multisplit(6, 4, 1.0, &mut g, &mut c, &mut b);
        assert_eq!((g.len(), c.len()), (4, 64));
        assert_eq!(b, vec![16, 32, 48, 64]);
        // the children of each group lie inside it
        for (i, grp) in g.iter().enumerate() {
            let lo = if i == 0 { 0 } else { b[i - 1] };
            for ch in &c[lo..b[i]] {
                assert!((ch.x - grp.x).abs() <= grp.wx / 2.0);
            }
        }
        let (mut g, mut c, mut b) = (Vec::new(), Vec::new(), Vec::new());
        let small = Volume::new(0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0);
        small.grouped_multisplit(6, 4, 1.5, &mut g, &mut c, &mut b);
        // x and y splits make the groups (1 x 1 x 2 km), one depth split
        // their children, which are below the minimum size
        assert_eq!(g.len(), 4);
        assert_eq!(c.len(), 8);
    }

    #[test]
    fn interval_distances() {
        assert_eq!(min_max_dist(0.0, 2.0, 0.5), (0.0, 1.5));
        assert_eq!(min_max_dist(0.0, 2.0, 3.0), (2.0, 4.0));
        assert_eq!(min_max_dist(0.0, 2.0, -3.0), (2.0, 4.0));
        assert_eq!(min_max_dist(0.0, 2.0, 1.0), (0.0, 2.0));
    }
}
