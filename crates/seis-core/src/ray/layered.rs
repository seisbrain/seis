//! First arrivals in a model of constant-velocity layers: the direct ray,
//! found by solving for the ray parameter, and the head waves along the
//! layers faster than every layer the ray crosses to reach them (the
//! textbook layered-earth solutions, e.g. Lay & Wallace 1995, ch. 3).
//!
//! Layer `k` lies between the depths `top[k]` and `top[k + 1]`; the first
//! extends upward without limit and the last downward. Lengths and times
//! are in any consistent units.
//!
//! The solver is seis's own, written for its clean-room HypoDD from the
//! published method; nothing of HypoDD's code is in it.

/// Largest tangent of the ray angle in the fastest layer that the direct
/// ray search tries.
const MAX_TAN: f64 = 1e150;

/// The head waves considered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadWaves {
    /// Along the tops of the layers below both ends only.
    Below,
    /// Also along the bottoms of the layers above both ends, as under a
    /// fast lid.
    Both,
}

/// The first arrival between a source and a receiver, as its ray leaves
/// the source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arrival {
    /// Travel time.
    pub time: f64,
    /// Ray parameter (horizontal slowness).
    pub p: f64,
    /// Velocity of the layer in which the ray leaves the source.
    pub velocity: f64,
    /// Cosine of the ray's angle from the vertical there (not negative).
    pub cos: f64,
    /// Whether the ray leaves the source upward.
    pub up: bool,
    /// Whether the arrival is a head wave.
    pub refracted: bool,
    /// The layer in which a head wave runs, or in which a direct ray
    /// leaves the source.
    pub layer: usize,
}

impl Arrival {
    /// The derivatives of the travel time to the source's position (east,
    /// north and down), for a receiver `east` and `north` of the source, at
    /// `distance`.
    pub fn gradient(&self, east: f64, north: f64, distance: f64) -> [f64; 3] {
        let (dtdx, dtdy) = if distance > 0.0 {
            (-self.p * east / distance, -self.p * north / distance)
        } else {
            (0.0, 0.0)
        };
        let eta = self.cos / self.velocity;
        [dtdx, dtdy, if self.up { eta } else { -eta }]
    }

    /// The takeoff angle at the source, in degrees from the downward
    /// vertical.
    pub fn takeoff(&self) -> f64 {
        let ang = (self.p * self.velocity).atan2(self.cos).to_degrees();
        if self.up { 180.0 - ang } else { ang }
    }
}

/// Reusable buffers of [`first_arrival`].
#[derive(Clone, Debug, Default)]
pub struct Scratch {
    segs: Vec<(f64, f64)>,
    leg: Vec<(f64, f64)>,
}

/// Index of the layer containing depth `z` (a depth on a boundary belongs
/// to the layer above it).
fn layer_of(top: &[f64], z: f64) -> usize {
    top.partition_point(|&t| t < z).saturating_sub(1)
}

/// Calls `piece` with the layer and the thickness of each layer piece
/// between depths `a` < `b`.
fn for_each_piece(top: &[f64], a: f64, b: f64, mut piece: impl FnMut(usize, f64)) {
    if b <= a {
        return;
    }
    for k in layer_of(top, a)..=layer_of(top, b) {
        let lo = if k == 0 { a } else { top[k].max(a) };
        let hi = top.get(k + 1).copied().unwrap_or(f64::INFINITY).min(b);
        if hi > lo {
            piece(k, hi - lo);
        }
    }
}

/// (thickness, velocity) of the layer pieces between depths `a` < `b`.
fn segments(top: &[f64], v: &[f64], a: f64, b: f64, out: &mut Vec<(f64, f64)>) {
    out.clear();
    for_each_piece(top, a, b, |k, h| out.push((h, v[k])));
}

/// The first arrival between the depths `source` and `receiver` at
/// horizontal `distance`, in the layers of tops `top` (increasing; equal
/// ones hold a layer of no thickness) and velocities `v` (positive), which
/// the caller checks.
///
/// A point on a boundary lies in the layer above it, and a head wave may
/// run along that boundary. A ray that only touches a layer does not cross
/// it: a head wave along a deeper layer may be slower than the layer above
/// an end on a boundary, and then leaves that end in the layer below.
pub fn first_arrival(
    top: &[f64],
    v: &[f64],
    source: f64,
    receiver: f64,
    distance: f64,
    head_waves: HeadWaves,
    scratch: &mut Scratch,
) -> Arrival {
    assert!(
        !top.is_empty() && top.len() == v.len(),
        "first_arrival: a model with matching tops and velocities"
    );
    let source_below = source >= receiver;
    let (upper, lower) = if source_below {
        (receiver, source)
    } else {
        (source, receiver)
    };
    let Scratch { segs, leg } = scratch;
    segments(top, v, upper, lower, segs);
    let layer_source = layer_of(top, source);
    let v_source = v[layer_source];
    let mut best = if segs.is_empty() {
        // Both ends at the same depth: a horizontal ray.
        Arrival {
            time: distance / v_source,
            p: 1.0 / v_source,
            velocity: v_source,
            cos: 0.0,
            up: false,
            refracted: false,
            layer: layer_source,
        }
    } else {
        let d = direct(segs, distance);
        let (velocity, cos) = if source_below {
            (segs[segs.len() - 1].1, d.cos_last)
        } else {
            (segs[0].1, d.cos_first)
        };
        Arrival {
            time: d.time,
            p: d.p,
            velocity,
            cos,
            up: source_below,
            refracted: false,
            layer: layer_source,
        }
    };

    // The head wave at velocity `vm` along the boundary at depth `z`, if it
    // is the first arrival so far.
    let mut head = |m: usize, z: f64, up: bool| {
        let vm = v[m];
        // t = distance pm + vert >= distance pm: no faster than `time` then.
        if distance * (1.0 / vm) >= best.time {
            return;
        }
        let pm = 1.0 / vm;
        let mut crit = 0.0;
        let mut vert = 0.0;
        let mut velocity = v_source;
        for end in [upper, lower] {
            let (a, b) = if up { (z, end) } else { (end, z) };
            segments(top, v, a, b, leg);
            for &(h, vk) in leg.iter() {
                let s = vk * pm;
                let c = (1.0 - s * s).sqrt();
                crit += h * s / c;
                vert += h * c / vk;
            }
            if end == source && velocity >= vm {
                // The layer above the source is too fast for this ray.
                let next = if up { leg.last() } else { leg.first() };
                velocity = next.map_or(vm, |s| s.1);
            }
        }
        let t = distance * pm + vert;
        if distance >= crit && t < best.time {
            let s = velocity * pm;
            best = Arrival {
                time: t,
                p: pm,
                velocity,
                cos: (1.0 - s * s).max(0.0).sqrt(),
                up,
                refracted: true,
                layer: m,
            };
        }
    };
    // The layers between the ends: none when both are on one boundary.
    let below = top.partition_point(|&t| t <= upper);
    let (shallow, deep) = (below.saturating_sub(1), layer_of(top, lower));
    let between = v[shallow..(deep + 1).max(shallow)].iter().copied();
    let between = between.fold(0.0, f64::max);
    // Along the top of each layer below the deeper end that is faster than
    // every layer between it and the shallower end.
    let mut vmax = between;
    for m in deep + 1..top.len() {
        if v[m] > vmax {
            head(m, top[m], false);
        }
        vmax = vmax.max(v[m]);
    }
    if head_waves == HeadWaves::Both {
        // Along the bottom of each layer above the shallower end that is
        // faster than every layer between it and the deeper end.
        let mut vmax = between;
        for m in (0..shallow).rev() {
            if v[m] > vmax {
                head(m, top[m + 1], true);
            }
            vmax = vmax.max(v[m]);
        }
    }
    best
}

/// The lengths of the ray of `arrival`, which [`first_arrival`] gave for the
/// same model, ends and `distance`, in the layers it crosses: calls `add`
/// with a layer and the length of a piece in it, for each piece.
///
/// By Fermat's principle a layer's sum is the derivative of the travel time
/// to its slowness.
pub fn ray_lengths(
    top: &[f64],
    v: &[f64],
    source: f64,
    receiver: f64,
    distance: f64,
    arrival: &Arrival,
    mut add: impl FnMut(usize, f64),
) {
    let (upper, lower) = (source.min(receiver), source.max(receiver));
    // The rest of the distance, which is along the layer of the ray where it
    // is horizontal.
    let mut along = distance;
    let mut leg = |a: f64, b: f64| {
        for_each_piece(top, a, b, |k, h| {
            let s = v[k] * arrival.p;
            // (No longer than the distance and the thickness allow, where a
            // nearly horizontal ray leaves no digits of the cosine.)
            let length = (h / ((1.0 - s) * (1.0 + s)).max(0.0).sqrt()).min(h.hypot(distance));
            along -= length * s;
            add(k, length);
        });
    };
    if !arrival.refracted {
        leg(upper, lower);
        if upper == lower {
            add(arrival.layer, distance);
        }
        return;
    }
    for end in [upper, lower] {
        if arrival.up {
            leg(top[arrival.layer + 1], end);
        } else {
            leg(end, top[arrival.layer]);
        }
    }
    add(arrival.layer, along.max(0.0));
}

/// Direct ray: travel time, ray parameter and the cosines of the ray
/// angle in the first (shallowest) and last (deepest) layer piece.
struct Direct {
    time: f64,
    p: f64,
    cos_first: f64,
    cos_last: f64,
}

/// Direct ray through the (non-empty) stack `segs` of (thickness,
/// velocity) over horizontal distance `delta`.
///
/// The unknown is t = tan(theta) of the ray angle in the fastest layer, in
/// which the horizontal distance is X(t) = sum h r t / sqrt(1 + (1 - r^2)
/// t^2) with r = v / vmax: increasing, concave and at least h_fast * t. The
/// root is bracketed and found by Newton steps with geometric bisection as
/// the fallback, which also handles near-horizontal rays in thin fast
/// layers.
fn direct(segs: &[(f64, f64)], delta: f64) -> Direct {
    if delta == 0.0 {
        return Direct {
            time: segs.iter().map(|(h, v)| h / v).sum(),
            p: 0.0,
            cos_first: 1.0,
            cos_last: 1.0,
        };
    }
    let vmax = segs.iter().map(|s| s.1).fold(0.0, f64::max);
    let h_fast: f64 = segs.iter().filter(|s| s.1 == vmax).map(|s| s.0).sum();
    let x_of = |t: f64| -> (f64, f64) {
        let mut x = 0.0;
        let mut dx = 0.0;
        for &(h, v) in segs {
            let r = v / vmax;
            let a = 1.0 + (1.0 - r * r) * t * t;
            let sa = a.sqrt();
            x += h * r * t / sa;
            dx += h * r / (a * sa);
        }
        (x, dx)
    };
    // The bracket is capped where t^2 stays finite: a ray that would need a
    // larger t (a fast layer far thinner than the distance) runs along
    // that layer, which the time below (T = p X + sum h cos / v, exact on
    // the ray and stationary in p) handles in the limit.
    let (mut lo, mut hi) = (0.0, (delta / h_fast).min(MAX_TAN));
    let thick: f64 = segs.iter().map(|s| s.0).sum();
    let mut t = (delta / thick).min(hi);
    for it in 0..500 {
        let (x, dx) = x_of(t);
        let f = x - delta;
        if f.abs() <= 1e-14 * delta {
            break;
        }
        if f > 0.0 {
            hi = t;
        } else {
            lo = t;
        }
        if hi - lo <= 1e-15 * hi {
            break;
        }
        let newton = t - f / dx;
        t = if it % 8 != 7 && newton > lo && newton < hi {
            newton
        } else if lo > 0.0 {
            (lo * hi).sqrt()
        } else {
            0.5 * hi
        };
    }
    let tt = t * t;
    let sec = (1.0 + tt).sqrt();
    let cos_in = |v: f64| {
        let r = v / vmax;
        (1.0 + (1.0 - r * r) * tt).sqrt() / sec
    };
    let p = t / (sec * vmax);
    Direct {
        time: p * delta + segs.iter().map(|&(h, v)| h * cos_in(v) / v).sum::<f64>(),
        p,
        cos_first: cos_in(segs[0].1),
        cos_last: cos_in(segs[segs.len() - 1].1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arrival(top: &[f64], v: &[f64], ends: (f64, f64), x: f64, head: HeadWaves) -> Arrival {
        first_arrival(top, v, ends.0, ends.1, x, head, &mut Scratch::default())
    }

    /// A lid of 6 over 3: a head wave runs along its bottom between two
    /// ends under it, found with [`HeadWaves::Both`] only.
    #[test]
    fn fast_lid() {
        let (top, v) = ([0.0, 1.0], [6.0, 3.0]);
        let both = arrival(&top, &v, (2.0, 2.0), 30.0, HeadWaves::Both);
        let want = 30.0 / 6.0 + 2.0 * (1.0 / 9.0 - 1.0 / 36.0_f64).sqrt();
        assert!((both.time - want).abs() < 1e-12);
        assert!(both.refracted && both.up && both.velocity == 3.0);
        assert!((both.cos - 0.75_f64.sqrt()).abs() < 1e-12);
        let below = arrival(&top, &v, (2.0, 2.0), 30.0, HeadWaves::Below);
        assert_eq!((below.time, below.refracted), (10.0, false));
    }

    /// A layer slower than a lid that the ray does not cross still carries
    /// a head wave.
    #[test]
    fn lid_not_crossed_does_not_hide_a_head_wave() {
        let (top, v) = ([0.0, 1.0, 4.0], [8.0, 3.0, 6.0]);
        let a = arrival(&top, &v, (2.0, 2.0), 60.0, HeadWaves::Below);
        let want = 60.0 / 6.0 + 2.0 * 2.0 * (1.0 / 9.0 - 1.0 / 36.0_f64).sqrt();
        assert!((a.time - want).abs() < 1e-12);
        assert!(a.refracted && !a.up);
    }

    /// The same with one end, or both, on the bottom of the lid: the ray
    /// touches the lid and leaves in the layer below it.
    #[test]
    fn lid_touched_does_not_hide_a_head_wave() {
        let (top, v) = ([0.0, 1.0, 4.0], [8.0, 3.0, 6.0]);
        let c = (1.0 / 9.0 - 1.0 / 36.0_f64).sqrt();
        for (source, receiver) in [(1.0, 2.0), (2.0, 1.0)] {
            let a = arrival(&top, &v, (source, receiver), 60.0, HeadWaves::Below);
            assert!((a.time - (10.0 + 5.0 * c)).abs() < 1e-12, "{a:?}");
            assert!(a.refracted && !a.up && a.velocity == 3.0);
            assert!((a.cos - 0.75_f64.sqrt()).abs() < 1e-12);
        }
        // Along the lid itself, from an end on its bottom.
        let a = arrival(&top, &v, (1.0, 2.0), 60.0, HeadWaves::Both);
        let want = 7.5 + (1.0 / 9.0 - 1.0 / 64.0_f64).sqrt();
        assert!((a.time - want).abs() < 1e-12 && a.cos < 1e-7, "{a:?}");
        let a = arrival(&top, &v, (1.0, 1.0), 60.0, HeadWaves::Below);
        assert_eq!((a.time, a.refracted), (7.5, false));
    }

    /// Tops that rounding made equal, with both ends on them.
    #[test]
    fn layers_without_thickness() {
        let (top, v) = ([0.0, 1.0, 1.0, 1.0], [5.0, 6.0, 4.0, 7.0]);
        for head in [HeadWaves::Below, HeadWaves::Both] {
            let a = arrival(&top, &v, (1.0, 1.0), 21.0, head);
            assert!((a.time - 3.0).abs() < 1e-12, "{a:?}");
            let a = arrival(&top, &v, (1.0, 0.5), 0.0, head);
            assert!((a.time - 0.1).abs() < 1e-12, "{a:?}");
        }
    }

    /// The lengths in the layers add up to the travel time, and are its
    /// derivatives to the slownesses; the gradient is that to the source.
    #[test]
    fn lengths_and_gradient_are_derivatives() {
        let top = [0.0, 2.0, 5.0, 9.0];
        let v = [5.0, 5.8, 6.4, 8.0];
        let mut heads = 0;
        for x in [0.0, 1.0, 10.0, 30.0, 80.0] {
            for (a, b) in [(0.5, -0.3), (3.0, 0.0), (12.0, 1.0), (1.0, 6.0), (3.0, 3.0)] {
                for head in [HeadWaves::Below, HeadWaves::Both] {
                    let ray = arrival(&top, &v, (a, b), x, head);
                    heads += usize::from(ray.refracted);
                    let mut length = [0.0; 4];
                    ray_lengths(&top, &v, a, b, x, &ray, |k, l| length[k] += l);
                    let time: f64 = length.iter().zip(v).map(|(l, v)| l / v).sum();
                    assert!((time - ray.time).abs() < 1e-9, "{time} {ray:?}");
                    let h = 1e-5;
                    for k in 0..4 {
                        let at = |ds: f64| {
                            let mut w = v;
                            w[k] = 1.0 / (1.0 / w[k] + ds);
                            arrival(&top, &w, (a, b), x, head).time
                        };
                        let slope = (at(h) - at(-h)) / (2.0 * h);
                        assert!((length[k] - slope).abs() < 1e-3, "{k} {ray:?}");
                    }
                    if x > 0.0 && a != b {
                        let at = |e: f64, d: f64| {
                            arrival(&top, &v, (a + d, b), (x - e).hypot(0.0), head).time
                        };
                        let g = ray.gradient(x, 0.0, x);
                        assert!((g[0] - (at(h, 0.0) - at(-h, 0.0)) / (2.0 * h)).abs() < 1e-6);
                        assert!((g[2] - (at(0.0, h) - at(0.0, -h)) / (2.0 * h)).abs() < 1e-6);
                    }
                }
            }
        }
        assert!(heads > 5);
        // A fast lid, along whose bottom the ray runs.
        let (top, v) = ([0.0, 1.0], [6.0, 3.0]);
        let ray = arrival(&top, &v, (2.0, 2.0), 30.0, HeadWaves::Both);
        let mut length = [0.0; 2];
        ray_lengths(&top, &v, 2.0, 2.0, 30.0, &ray, |k, l| length[k] += l);
        assert!((length[0] / 6.0 + length[1] / 3.0 - ray.time).abs() < 1e-12);
        assert!(length[0] > 28.0);
    }

    /// Swapping the ends keeps the time, and it is continuous across a
    /// boundary.
    #[test]
    fn reciprocal_and_continuous() {
        let (top, v) = ([0.0, 2.0, 5.0, 9.0], [5.0, 7.0, 4.0, 8.0]);
        for head in [HeadWaves::Below, HeadWaves::Both] {
            for x in [0.0, 1.0, 10.0, 80.0] {
                for (a, b) in [(0.0, 3.0), (3.0, 7.0), (6.0, 6.5), (2.0, 9.0), (12.0, 1.0)] {
                    let there = arrival(&top, &v, (a, b), x, head);
                    let back = arrival(&top, &v, (b, a), x, head);
                    assert!((there.time - back.time).abs() < 1e-12);
                }
            }
        }
        for z in [2.0, 5.0, 9.0] {
            let at = |dz: f64| arrival(&top, &v, (z + dz, z + dz), 40.0, HeadWaves::Both).time;
            assert!((at(0.0) - at(1e-9)).abs() < 1e-7);
            assert!((at(0.0) - at(-1e-9)).abs() < 1e-7);
        }
    }
}
