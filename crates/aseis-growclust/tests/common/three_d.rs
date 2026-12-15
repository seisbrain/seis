//! The laterally heterogeneous synthetic of the GrowClust3D tests: a
//! known travel-time field per station, events in clusters, exact
//! differential times plus noise, and travel-time grids sampled from the
//! field.

use aseis_core::rng::Rng;
use aseis_growclust::{
    Config, DiffTimes, Ellipsoid, Events, GridKind, GridValues, GrowClust3DOptions, GrowClustError,
    Output, Projection, ProjectionKind, Stations, TravelTimeGrid, TravelTimeModel, relocate_3d,
};
use ndarray::{Array3, ArrayView1};

pub fn v<T>(x: &[T]) -> ArrayView1<'_, T> {
    ArrayView1::from(x)
}

pub const VP: f64 = 6.0;
pub const VPVS: f64 = 1.732;
/// Velocity varies by +-GRADIENT across +-30 km of path midpoint x.
pub const GRADIENT: f64 = 0.4;

pub fn projection() -> Projection {
    Projection::new(
        ProjectionKind::TransverseMercator,
        Some(Ellipsoid::proj("WGS84").unwrap()),
        36.0,
        -117.0,
        20.0,
    )
    .unwrap()
}

/// True P travel time from projected position `p` to a station at `s` in
/// a medium whose velocity depends on the path's mid-point x.
pub fn true_time(p: [f64; 3], s: [f64; 2]) -> f64 {
    let d = ((p[0] - s[0]).powi(2) + (p[1] - s[1]).powi(2) + p[2] * p[2]).sqrt();
    d / (VP * (1.0 + GRADIENT * (p[0] + s[0]) / 2.0 / 30.0))
}

pub struct Scenario {
    /// The frame of the synthetic (positions are defined in it).
    pub proj: Projection,
    pub st_xy: Vec<[f64; 2]>,
    pub true_xyz: Vec<[f64; 3]>,
    pub time: Vec<f64>,
    pub lat: Vec<f64>,
    pub lon: Vec<f64>,
    pub depth: Vec<f64>,
    pub slat: Vec<f64>,
    pub slon: Vec<f64>,
    pub selev: Vec<f64>,
    pub ev1: Vec<i64>,
    pub ev2: Vec<i64>,
    pub sta: Vec<i64>,
    pub phase: Vec<i64>,
    pub dt: Vec<f64>,
    pub w: Vec<f64>,
}

impl Scenario {
    /// `n_events` events in one 3 km cluster at 8 km depth.
    pub fn new(n_events: usize, noise: f64) -> Self {
        Self::clusters(&[([0.0, 0.0, 8.0], n_events)], noise, 7)
    }

    /// Clusters of events (3 km wide) around the given centres, with
    /// differential times between the events of each cluster and
    /// correlations varying between 0.7 and 0.95.
    pub fn clusters(spec: &[([f64; 3], usize)], noise: f64, seed: u64) -> Self {
        Self::clusters_in(projection(), spec, noise, seed)
    }

    /// [`Scenario::clusters`] in the frame of `proj`.
    pub fn clusters_in(
        proj: Projection,
        spec: &[([f64; 3], usize)],
        noise: f64,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let n_sta = 10;
        let st_xy: Vec<[f64; 2]> = (0..n_sta)
            .map(|k| {
                let a = k as f64 * std::f64::consts::TAU / n_sta as f64;
                let r = 15.0 + 10.0 * (k % 3) as f64;
                [r * a.cos(), r * a.sin()]
            })
            .collect();
        let mut true_xyz: Vec<[f64; 3]> = Vec::new();
        let mut group = Vec::new();
        for (g, (c, n)) in spec.iter().enumerate() {
            for _ in 0..*n {
                true_xyz.push([
                    c[0] + 3.0 * (rng.uniform() - 0.5),
                    c[1] + 3.0 * (rng.uniform() - 0.5),
                    c[2] + 3.0 * (rng.uniform() - 0.5),
                ]);
                group.push(g);
            }
        }
        let n_events = true_xyz.len();
        let mut s = Scenario {
            proj: proj.clone(),
            st_xy: st_xy.clone(),
            true_xyz: true_xyz.clone(),
            time: vec![0.0; n_events],
            lat: vec![],
            lon: vec![],
            depth: vec![],
            slat: vec![],
            slon: vec![],
            selev: vec![0.0; n_sta],
            ev1: vec![],
            ev2: vec![],
            sta: vec![],
            phase: vec![],
            dt: vec![],
            w: vec![],
        };
        for p in &true_xyz {
            // Catalog errors of up to 0.6 km in each direction.
            let (lat, lon) = proj.to_latlon(
                p[0] + 1.2 * (rng.uniform() - 0.5),
                p[1] + 1.2 * (rng.uniform() - 0.5),
            );
            s.lat.push(lat);
            s.lon.push(lon);
            s.depth.push(p[2] + 1.2 * (rng.uniform() - 0.5));
        }
        for st in &st_xy {
            let (lat, lon) = proj.to_latlon(st[0], st[1]);
            s.slat.push(lat);
            s.slon.push(lon);
        }
        for i in 0..n_events {
            for j in (i + 1..n_events).filter(|&j| group[j] == group[i]) {
                for (k, st) in st_xy.iter().enumerate() {
                    for ph in [1i64, 2] {
                        let f = if ph == 1 { 1.0 } else { VPVS };
                        let t = |e: usize| true_time(true_xyz[e], *st) * f;
                        s.ev1.push(i as i64);
                        s.ev2.push(j as i64);
                        s.sta.push(k as i64);
                        s.phase.push(ph);
                        // Default sign convention: t(ev1) - t(ev2).
                        s.dt.push(t(i) - t(j) + noise * rng.normal());
                        s.w.push(0.7 + 0.25 * rng.uniform());
                    }
                }
            }
        }
        s
    }

    pub fn run(
        &self,
        model: TravelTimeModel,
        cfg: &Config,
        opts: &GrowClust3DOptions,
    ) -> Result<Output, GrowClustError> {
        self.run_with(model, &self.proj, cfg, opts)
    }

    pub fn run_with(
        &self,
        model: TravelTimeModel,
        projection: &Projection,
        cfg: &Config,
        opts: &GrowClust3DOptions,
    ) -> Result<Output, GrowClustError> {
        relocate_3d(
            &Events {
                time: v(&self.time),
                lat: v(&self.lat),
                lon: v(&self.lon),
                depth: v(&self.depth),
            },
            &Stations {
                lat: v(&self.slat),
                lon: v(&self.slon),
                elev: v(&self.selev),
            },
            &DiffTimes {
                ev1: v(&self.ev1),
                ev2: v(&self.ev2),
                station: v(&self.sta),
                phase: v(&self.phase),
                dt: v(&self.dt),
                rxcor: v(&self.w),
            },
            model,
            projection,
            cfg,
            opts,
        )
    }

    /// RMS error (km) of centroid-relative positions against the truth.
    pub fn relative_error(&self, xyz: &[[f64; 3]]) -> f64 {
        let n = xyz.len() as f64;
        let mean = |v: &[[f64; 3]], d: usize| v.iter().map(|p| p[d]).sum::<f64>() / n;
        let (m, t): (Vec<f64>, Vec<f64>) = (0..3)
            .map(|d| (mean(xyz, d), mean(&self.true_xyz, d)))
            .unzip();
        let s: f64 = xyz
            .iter()
            .zip(&self.true_xyz)
            .map(|(p, q)| {
                (0..3)
                    .map(|d| (p[d] - m[d] - q[d] + t[d]).powi(2))
                    .sum::<f64>()
            })
            .sum();
        (s / n).sqrt()
    }

    pub fn catalog_xyz(&self) -> Vec<[f64; 3]> {
        let p = &self.proj;
        (0..self.lat.len())
            .map(|i| {
                let (x, y) = p.to_xy(self.lat[i], self.lon[i]);
                [x, y, self.depth[i]]
            })
            .collect()
    }
}

pub fn output_xyz(out: &Output) -> Vec<[f64; 3]> {
    output_xyz_in(&projection(), out)
}

/// Projected relocated positions in the frame of `p`.
pub fn output_xyz_in(p: &Projection, out: &Output) -> Vec<[f64; 3]> {
    let e = &out.events;
    (0..e.lat.len())
        .map(|i| {
            let (x, y) = p.to_xy(e.lat[i], e.lon[i]);
            [x, y, e.depth[i]]
        })
        .collect()
}

/// P grids sampled from the true field (f32, x/y/z volume), no S grids.
pub fn true_grids(st: &[[f64; 2]]) -> Vec<Array3<f32>> {
    st.iter()
        .map(|s| {
            Array3::from_shape_fn((49, 49, 41), |(i, j, k)| {
                let p = [
                    -6.0 + 0.25 * i as f64,
                    -6.0 + 0.25 * j as f64,
                    0.5 * k as f64,
                ];
                true_time(p, *s) as f32
            })
        })
        .collect()
}

pub fn volume(a: &Array3<f32>) -> TravelTimeGrid<'_> {
    TravelTimeGrid {
        values: GridValues::F32(a.view()),
        kind: GridKind::Volume,
        origin: [-6.0, -6.0, 0.0],
        spacing: [0.25, 0.25, 0.5],
        scale: 1.0,
    }
}

/// A 1-D (distance, depth) grid of the mean velocity.
pub fn mean_grid() -> Array3<f64> {
    Array3::from_shape_fn((1, 201, 41), |(_, j, k)| {
        (0.25 * j as f64).hypot(0.5 * k as f64) / VP
    })
}

pub fn distance(a: &Array3<f64>) -> TravelTimeGrid<'_> {
    TravelTimeGrid {
        values: GridValues::F64(a.view()),
        kind: GridKind::Distance,
        origin: [0.0, 0.0, 0.0],
        spacing: [1.0, 0.25, 0.5],
        scale: 1.0,
    }
}

pub fn config() -> Config {
    Config {
        hshiftmax: 10.0,
        vshiftmax: 10.0,
        rmsmax: 0.5,
        rmedmax: 0.5,
        tt_dep1: 20.0,
        tt_del1: 50.0,
        tt_ddel: 0.5,
        tt_ddep: 0.5,
        ..Config::default()
    }
}
