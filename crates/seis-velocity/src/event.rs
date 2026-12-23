//! One earthquake in a given model: its hypocentre, and what its arrival
//! times say about the model once the hypocentre is projected out.

use std::ops::Range;

use seis_core::ray::layered::{Arrival, HeadWaves, Scratch, first_arrival, ray_lengths};

/// The catalog's hypocentre counts as known to 1000 km (the inverse of the
/// square), so that an event whose picks leave a direction open has a
/// location at all.
const WEIGHT_OF_START: f64 = 1e-6;
/// Where a location ends: a full step would lower the misfit by less.
const TOLERANCE: f64 = 1e-10;
/// How far (km) below an interface the ray of a source under it starts.
const BELOW: f64 = 1e-7;

/// A receiver: km east and north of the origin, and below sea level.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Station {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Pick {
    pub station: usize,
    /// 0 for P, 1 for S.
    pub phase: usize,
    /// Seconds after the event's origin time in the catalog.
    pub time: f64,
}

/// Origin time (s), then km east, north and down: the order in which the
/// unknowns are eliminated, so that a held depth is the last one left out.
pub(crate) type Hypocentre = [f64; 4];

pub(crate) struct Event {
    /// Which picks are its.
    pub picks: Range<usize>,
    pub start: Hypocentre,
}

/// The layers and delays of a trial model.
#[derive(Clone, Debug)]
pub(crate) struct Model {
    /// Tops (km below sea level).
    pub top: Vec<f64>,
    /// P and S velocities (km/s).
    pub velocity: [Vec<f64>; 2],
    /// The delays (s) of P and S at each station.
    pub delay: [Vec<f64>; 2],
}

/// What stays the same while the model changes.
pub(crate) struct Setting<'a> {
    pub stations: &'a [Station],
    pub picks: &'a [Pick],
    /// The variance (s²) with which each pick counts.
    pub variance: Vec<f64>,
    /// The least depth (km) of an event: that of the highest station.
    pub highest: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Located {
    pub at: Hypocentre,
    /// The squared residuals over their variances.
    pub misfit: f64,
    /// Whether the depth cannot move: at the highest station, or on an
    /// interface to which the picks pull from both sides.
    pub held: bool,
    /// Whether the ray leaves an event on an interface downward from it.
    below: bool,
}

/// A pick's derivatives to the hypocentre and its residual, both over the
/// standard deviation.
#[derive(Clone, Copy)]
struct Row {
    a: [f64; 4],
    r: f64,
}

/// The lower triangle L of M = L Lᵀ, for a symmetric matrix whose pivots are
/// at least [`WEIGHT_OF_START`] but for rounding.
#[derive(Clone, Copy)]
struct Factor([[f64; 4]; 4]);

impl Factor {
    fn new(m: &[[f64; 4]; 4]) -> Self {
        let mut l = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..=i {
                let rest: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
                l[i][j] = if i == j {
                    (m[i][i] - rest).max(WEIGHT_OF_START).sqrt()
                } else {
                    (m[i][j] - rest) / l[j][j]
                };
            }
        }
        Self(l)
    }

    /// L⁻¹ b, of the first `n` unknowns; 0 for the others.
    fn forward(&self, b: [f64; 4], n: usize) -> [f64; 4] {
        let mut x = [0.0; 4];
        for i in 0..n {
            let rest: f64 = (0..i).map(|k| self.0[i][k] * x[k]).sum();
            x[i] = (b[i] - rest) / self.0[i][i];
        }
        x
    }

    /// M⁻¹ b, of the first `n` unknowns; 0 for the others.
    fn solve(&self, b: [f64; 4], n: usize) -> [f64; 4] {
        let mut x = self.forward(b, n);
        for i in (0..n).rev() {
            let rest: f64 = (i + 1..n).map(|k| self.0[k][i] * x[k]).sum();
            x[i] = (x[i] - rest) / self.0[i][i];
        }
        x
    }
}

fn dot(a: [f64; 4], b: [f64; 4]) -> f64 {
    (0..4).map(|i| a[i] * b[i]).sum()
}

impl Setting<'_> {
    /// The picks of an event with their variances.
    fn picks(&self, event: &Event) -> impl Iterator<Item = (&Pick, f64)> {
        let variance = self.variance[event.picks.clone()].iter().copied();
        self.picks[event.picks.clone()].iter().zip(variance)
    }

    /// The ray of a pick from a source at `at`, with the receiver's place
    /// from there and their distance.
    fn ray(
        &self,
        model: &Model,
        pick: &Pick,
        at: &Hypocentre,
        scratch: &mut Scratch,
    ) -> (Arrival, [f64; 3]) {
        let station = &self.stations[pick.station];
        let (east, north) = (station.x - at[1], station.y - at[2]);
        let distance = east.hypot(north);
        let velocity = &model.velocity[pick.phase];
        let ends = (at[3], station.z);
        let head = HeadWaves::Below;
        let ray = first_arrival(
            &model.top, velocity, ends.0, ends.1, distance, head, scratch,
        );
        (ray, [east, north, distance])
    }

    /// The rows of the picks of `event` at `at`, and the misfit. `below`
    /// starts the rays under the interface on which the event is.
    fn rows(
        &self,
        model: &Model,
        event: &Event,
        at: &Hypocentre,
        below: bool,
        work: &mut Work,
    ) -> f64 {
        let mut source = *at;
        if below {
            source[3] += BELOW;
        }
        work.rows.clear();
        let mut misfit = 0.0;
        for (pick, variance) in self.picks(event) {
            let (ray, [east, north, distance]) = self.ray(model, pick, &source, &mut work.scratch);
            let g = ray.gradient(east, north, distance);
            let w = variance.sqrt().recip();
            let predicted = ray.time + model.delay[pick.phase][pick.station];
            let r = w * (pick.time - at[0] - predicted);
            let a = [w, w * g[0], w * g[1], w * g[2]];
            work.rows.push(Row { a, r });
            misfit += r * r;
        }
        misfit
            + WEIGHT_OF_START
                * (1..4)
                    .map(|i| (at[i] - event.start[i]).powi(2))
                    .sum::<f64>()
    }

    /// The normal equations of the rows: M and Aᵀr.
    fn normal(event: &Event, at: &Hypocentre, rows: &[Row]) -> ([[f64; 4]; 4], [f64; 4]) {
        let mut m = [[0.0; 4]; 4];
        let mut g = [0.0; 4];
        for i in 1..4 {
            m[i][i] = WEIGHT_OF_START;
            g[i] = WEIGHT_OF_START * (event.start[i] - at[i]);
        }
        for row in rows {
            for i in 0..4 {
                g[i] += row.a[i] * row.r;
                for j in 0..=i {
                    m[i][j] += row.a[i] * row.a[j];
                }
            }
        }
        (m, g)
    }

    /// Locate `event` in `model`, from `at`: Gauss-Newton steps, damped
    /// where they don't lower the misfit.
    pub fn locate(
        &self,
        model: &Model,
        event: &Event,
        mut at: Hypocentre,
        work: &mut Work,
    ) -> Located {
        at[3] = at[3].max(self.highest);
        let mut damping = 0.0;
        let mut now = self.rows(model, event, &at, false, work);
        let (mut held, mut below) = (false, false);
        for _ in 0..100 {
            let (mut m, mut g) = Self::normal(event, &at, &work.rows);
            let mut step = Factor::new(&m).solve(g, 4);
            held = at[3] <= self.highest && step[3] < 0.0;
            below = false;
            if !held && step[3] > 0.0 && model.top[1..].contains(&at[3]) {
                // The rays above and below an interface differ in slope: the
                // least misfit may be on the interface itself.
                self.rows(model, event, &at, true, work);
                let (mb, gb) = Self::normal(event, &at, &work.rows);
                let down = Factor::new(&mb).solve(gb, 4);
                if down[3] < 0.0 {
                    held = true;
                } else {
                    (m, g, step, below) = (mb, gb, down, true);
                }
            }
            let free = if held { 3 } else { 4 };
            if held {
                step = Factor::new(&m).solve(g, 3);
            }
            if dot(step, g) < TOLERANCE {
                break;
            }
            let mut moved = false;
            while !moved && damping < 1e12 {
                let mut damped = m;
                for (i, row) in damped.iter_mut().enumerate() {
                    row[i] *= 1.0 + damping;
                }
                let factor = Factor::new(&damped);
                step = factor.solve(g, free);
                // The full step, then one to the first interface on its way.
                let to = at[3] + step[3];
                let tops = model.top[1..].iter().copied();
                let interface = if to > at[3] {
                    tops.filter(|&t| t > at[3] && t < to).reduce(f64::min)
                } else {
                    tops.filter(|&t| t < at[3] && t > to).reduce(f64::max)
                };
                for depth in [Some(to.max(self.highest)), interface]
                    .into_iter()
                    .flatten()
                {
                    if depth != to {
                        // The other unknowns' best step with this depth.
                        let dz = depth - at[3];
                        let mut rest = g;
                        for i in 0..3 {
                            rest[i] -= damped[3][i] * dz;
                        }
                        step = factor.solve(rest, 3);
                    }
                    let mut new = at;
                    for i in 0..3 {
                        new[i] += step[i];
                    }
                    new[3] = depth;
                    let misfit = self.rows(model, event, &new, false, work);
                    if misfit < now {
                        (at, now, moved) = (new, misfit, true);
                        break;
                    }
                }
                damping = if moved {
                    if damping < 1e-3 { 0.0 } else { damping / 10.0 }
                } else {
                    (10.0 * damping).max(1e-3)
                };
            }
            if !moved {
                break;
            }
        }
        Located {
            at,
            misfit: now,
            held,
            below,
        }
    }

    /// The equations of `event`, located by [`Setting::locate`] in `model`.
    pub fn equations(
        &self,
        model: &Model,
        event: &Event,
        located: &Located,
        columns: &Columns,
        work: &mut Work,
    ) -> Equations {
        let at = &located.at;
        self.rows(model, event, at, located.below, work);
        let (m, g) = Self::normal(event, at, &work.rows);
        let mut out = Equations {
            free: if located.held { 3 } else { 4 },
            factor: Factor::new(&m),
            gradient: g,
            rows: work.rows.clone(),
            entries: Vec::new(),
            ends: Vec::with_capacity(event.picks.len()),
            columns: Vec::new(),
            coupling: Vec::new(),
        };
        let mut source = *at;
        if located.below {
            source[3] += BELOW;
        }
        for ((pick, _), row) in self.picks(event).zip(&out.rows) {
            let (ray, [_, _, distance]) = self.ray(model, pick, &source, &mut work.scratch);
            let velocity = &model.velocity[pick.phase];
            let first = out.entries.len();
            // dT/d(ln v) of a layer is minus the time the ray spends in it.
            let receiver = self.stations[pick.station].z;
            ray_lengths(
                &model.top,
                velocity,
                source[3],
                receiver,
                distance,
                &ray,
                |k, l| {
                    let value = -row.a[0] * l / velocity[k];
                    let column = pick.phase * velocity.len() + k;
                    match out.entries[first..].iter_mut().find(|e| e.0 == column) {
                        Some(entry) => entry.1 += value,
                        None => out.entries.push((column, value)),
                    }
                },
            );
            out.entries
                .push((columns.delay[pick.phase][pick.station], row.a[0]));
            out.ends.push(out.entries.len());
        }
        out.columns = out.entries.iter().map(|e| e.0).collect();
        out.columns.sort_unstable();
        out.columns.dedup();
        out.coupling = vec![[0.0; 4]; out.columns.len()];
        let mut first = 0;
        for (row, &end) in out.rows.iter().zip(&out.ends) {
            for &(column, value) in &out.entries[first..end] {
                let k = out.columns.binary_search(&column).expect("listed above");
                for i in 0..4 {
                    out.coupling[k][i] += value * row.a[i];
                }
            }
            first = end;
        }
        out
    }

    /// The takeoff angle (degrees) of the ray of each pick.
    pub fn takeoffs(&self, model: &Model, event: &Event, located: &Located) -> Vec<f64> {
        let mut scratch = Scratch::default();
        let ray = |(pick, _)| self.ray(model, pick, &located.at, &mut scratch).0;
        self.picks(event).map(ray).map(|r| r.takeoff()).collect()
    }
}

/// Reusable buffers.
#[derive(Default)]
pub(crate) struct Work {
    scratch: Scratch,
    rows: Vec<Row>,
}

/// Where each station's delays are among the unknowns of the model: first ln
/// Vp and ln Vs of the layers, then the delays of P and of S.
pub(crate) struct Columns {
    pub delay: [Vec<usize>; 2],
}

/// The linearised arrival times of one event: r ≈ A δh + B δm, for the
/// changes of its hypocentre and of the model.
pub(crate) struct Equations {
    /// How many unknowns of the hypocentre are free.
    free: usize,
    /// Of AᵀA with the start's weight.
    factor: Factor,
    /// Aᵀr, with the start's part.
    gradient: [f64; 4],
    rows: Vec<Row>,
    /// B, row after row: (column, value), and where each row ends.
    entries: Vec<(usize, f64)>,
    ends: Vec<usize>,
    /// The columns of the model that this event has something to say about.
    pub columns: Vec<usize>,
    /// BᵀA, a row for each of them.
    coupling: Vec<[f64; 4]>,
}

impl Equations {
    /// Calls `f` with each row: its number, its residual and its entries.
    fn each_row(&self, mut f: impl FnMut(usize, f64, &[(usize, f64)])) {
        let mut first = 0;
        for (i, &end) in self.ends.iter().enumerate() {
            f(i, self.rows[i].r, &self.entries[first..end]);
            first = end;
        }
    }

    /// The residuals of the picks over their standard deviations.
    pub fn residuals(&self) -> impl Iterator<Item = f64> + '_ {
        self.rows.iter().map(|row| row.r)
    }

    /// Adds this event's part of the normal equations of the model alone:
    /// `matrix(i, j, value)` for i ≥ j, and `right(i, value)`.
    pub fn reduced(
        &self,
        mut matrix: impl FnMut(usize, usize, f64),
        mut right: impl FnMut(usize, f64),
    ) {
        self.each_row(|_, r, entries| {
            for &(i, a) in entries {
                right(i, a * r);
                for &(j, b) in entries {
                    if j <= i {
                        matrix(i, j, a * b);
                    }
                }
            }
        });
        let g = self.factor.forward(self.gradient, self.free);
        let whitened = self.coupling.iter();
        let whitened: Vec<_> = whitened
            .map(|&c| self.factor.forward(c, self.free))
            .collect();
        for (&i, &a) in self.columns.iter().zip(&whitened) {
            right(i, -dot(a, g));
            for (&j, &b) in self.columns.iter().zip(&whitened) {
                if j > i {
                    break;
                }
                matrix(i, j, -dot(a, b));
            }
        }
    }

    /// C K and KᵀC K, for the covariance C of the model and the coupling K:
    /// what the hypocentre has to do with the doubt about the model.
    fn doubt(&self, c: impl Fn(usize, usize) -> f64) -> (Vec<[f64; 4]>, [[f64; 4]; 4]) {
        let mut outer = Vec::with_capacity(self.columns.len());
        let mut inner = [[0.0; 4]; 4];
        for (&i, k) in self.columns.iter().zip(&self.coupling) {
            let mut sum = [0.0; 4];
            for (&j, other) in self.columns.iter().zip(&self.coupling) {
                let c = c(i, j);
                (0..4).for_each(|n| sum[n] += c * other[n]);
            }
            for (row, k) in inner.iter_mut().zip(k) {
                (0..4).for_each(|n| row[n] += k * sum[n]);
            }
            outer.push(sum);
        }
        (outer, inner)
    }

    /// The leverage of each pick, for the covariance of the model `c(i, j)`:
    /// the part of its variance that the unknowns take up.
    pub fn leverages(&self, c: impl Fn(usize, usize) -> f64) -> Vec<f64> {
        let (outer, inner) = self.doubt(&c);
        let mut out = Vec::with_capacity(self.rows.len());
        // A row of the model alone is that of B less K x.
        self.each_row(|i, _, entries| {
            let a = self.rows[i].a;
            let x = self.factor.solve(a, self.free);
            let mut sum = dot(a, x) + dot(x, inner.map(|row| dot(row, x)));
            for &(i, value) in entries {
                let k = self.columns.binary_search(&i).expect("listed");
                let along: f64 = entries.iter().map(|&(j, v)| v * c(i, j)).sum();
                sum += value * (along - 2.0 * dot(outer[k], x));
            }
            out.push(sum);
        });
        out
    }

    /// The covariance of the hypocentre, with that of the model, `c`. The
    /// depth is free here though it may be held at its best value.
    pub fn covariance(&self, c: impl Fn(usize, usize) -> f64) -> [[f64; 4]; 4] {
        let (_, inner) = self.doubt(c);
        let mut out = [0, 1, 2, 3].map(|i| {
            let mut unit = [0.0; 4];
            unit[i] = 1.0;
            self.factor.solve(unit, 4)
        });
        let inverse = out;
        for i in 0..4 {
            let along = inner.map(|row| dot(row, inverse[i]));
            for j in 0..=i {
                out[i][j] += dot(along, inverse[j]);
                out[j][i] = out[i][j];
            }
        }
        out
    }
}
