//! The GrowClust3D path: relocation with per-station 3-D travel-time grids
//! in a laterally heterogeneous medium, against a 1-D approximation, plus
//! the input checks of `relocate_3d`.

mod common;

use common::three_d::*;
use ndarray::Array3;
use seis_growclust::{
    Config, Datum, DiffTimes, Events, GridKind, GridValues, GrowClust3DOptions, GrowClustError,
    ShallowMode, StationGrids, Stations, TravelTimeGrid, TravelTimeModel, TravelTimeTables,
    VelocityModel, relocate_3d,
};

#[test]
fn three_d_grids_beat_a_one_d_approximation() {
    let sc = Scenario::new(20, 0.002);
    let cfg = config();
    let opts = GrowClust3DOptions::default();
    let n_sta = sc.st_xy.len();

    let arrays = true_grids(&sc.st_xy);
    let grids3d = StationGrids {
        grids: arrays.iter().map(volume).collect(),
        p: (0..n_sta).map(Some).collect(),
        s: vec![None; n_sta],
    };
    let out3 = sc
        .run(TravelTimeModel::Grids(&grids3d), &cfg, &opts)
        .unwrap();

    let g1 = mean_grid();
    let grids1d = StationGrids {
        grids: vec![distance(&g1)],
        p: vec![Some(0); n_sta],
        s: vec![None; n_sta],
    };
    let out1 = sc
        .run(TravelTimeModel::Grids(&grids1d), &cfg, &opts)
        .unwrap();

    let depth = [0.0, 40.0];
    let (vp, vs) = ([VP, VP], [VP / VPVS, VP / VPVS]);
    let tables =
        TravelTimeTables::build(&VelocityModel::from_slices(&depth, &vp, &vs), &cfg).unwrap();
    let out_t = sc
        .run(TravelTimeModel::Tables(&tables), &cfg, &opts)
        .unwrap();

    let before = sc.relative_error(&sc.catalog_xyz());
    let err3 = sc.relative_error(&output_xyz(&out3));
    let err1 = sc.relative_error(&output_xyz(&out1));
    let err_t = sc.relative_error(&output_xyz(&out_t));
    eprintln!(
        "relative error (km): catalog {before:.3}, 3-D {err3:.3}, 1-D grid {err1:.3}, 1-D table {err_t:.3}"
    );
    for out in [&out3, &out1, &out_t] {
        assert_eq!(out.events.cluster_size, vec![20; 20], "one cluster");
        assert_eq!(out.summary.n_relocated, 20);
    }
    assert!(before > 0.4, "{before}");
    assert!(err3 < 0.05, "3-D error {err3}");
    assert!(err1 > 3.0 * err3, "1-D error {err1} vs 3-D {err3}");
    // The 1-D grid and the 1-D tables (with Earth flattening) agree.
    assert!((err1 - err_t).abs() < 0.05, "{err1} {err_t}");
    // Residuals: 3-D fits to the noise level, 1-D does not.
    assert!(out3.summary.rms_p < 0.006, "{}", out3.summary.rms_p);
    assert!(out1.summary.rms_p > 2.0 * out3.summary.rms_p);
    assert!(out3.summary.n_dt_s > 0 && out3.summary.n_pairs_used == 190);
    // Centroid-relative coordinates and cluster centroid.
    let e = &out3.events;
    assert!(e.x_km.iter().sum::<f64>().abs() < 1e-9);
    assert!(e.z_km.iter().sum::<f64>().abs() < 1e-9);
    let mean_dep = e.depth.iter().sum::<f64>() / 20.0;
    assert!((out3.clusters.depth[0] - mean_dep).abs() < 1e-12);
    assert!(out3.clusters.time_offset[0].abs() < 1e-12);
    assert_eq!(out3.merges.len(), 19);
    assert!(out3.merges.rms.iter().all(|r| *r < 0.02));
    assert_eq!(out3.datum_km, 0.0);
    assert!(out3.warnings.is_empty());
}

#[test]
fn bootstrap_is_thread_independent_and_bounded() {
    let sc = Scenario::new(8, 0.004);
    let cfg = Config {
        nboot: 6,
        seed: 3,
        ..config()
    };
    let opts = GrowClust3DOptions::default();
    let n_sta = sc.st_xy.len();
    let arrays = true_grids(&sc.st_xy);
    let grids = StationGrids {
        grids: arrays.iter().map(volume).collect(),
        p: (0..n_sta).map(Some).collect(),
        s: vec![None; n_sta],
    };
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| sc.run(TravelTimeModel::Grids(&grids), &cfg, &opts).unwrap())
    };
    let (a, b) = (run(1), run(4));
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
    let boot = a.bootstrap.as_ref().unwrap();
    assert_eq!(boot.lat.len(), 6 * 8);
    for q in 0..8 {
        assert!(a.events.mad_h[q].is_finite() && a.events.mad_h[q] < 0.2);
        assert!(a.events.se_z[q].is_finite() && a.events.se_z[q] < 0.3);
        assert!(boot.size_min[q] >= 1 && boot.size_max[q] <= 8);
    }
    // One resample: no statistics (GrowClust3D needs nboot > 1).
    let one = sc
        .run(
            TravelTimeModel::Grids(&grids),
            &Config { nboot: 1, ..cfg },
            &opts,
        )
        .unwrap();
    assert!(one.events.mad_h.iter().all(|v| v.is_nan()));
    // Per-pair resampling also runs.
    let per_pair = Config {
        samp_type: seis_growclust::SampleType::PerPair,
        ..cfg
    };
    sc.run(TravelTimeModel::Grids(&grids), &per_pair, &opts)
        .unwrap();
}

#[test]
fn merge_cuts_and_options() {
    let sc = Scenario::new(6, 0.002);
    let n_sta = sc.st_xy.len();
    let arrays = true_grids(&sc.st_xy);
    let grids = StationGrids {
        grids: arrays.iter().map(volume).collect(),
        p: (0..n_sta).map(Some).collect(),
        s: vec![None; n_sta],
    };
    let m = TravelTimeModel::Grids(&grids);
    let opts = GrowClust3DOptions::default();
    let sizes =
        |cfg: &Config, o: &GrowClust3DOptions| sc.run(m, cfg, o).unwrap().events.cluster_size;
    let cut = |cfg: Config| sizes(&cfg, &opts);
    let base = config();
    assert_eq!(cut(base.clone()), vec![6; 6]);
    // Each cut alone prevents every merger.
    for cfg in [
        Config {
            distmax: 0.01,
            ..base.clone()
        },
        Config {
            distmax2: 1e-6,
            ..base.clone()
        },
        Config {
            rmsmax: 1e-6,
            ..base.clone()
        },
        Config {
            rmedmax: 1e-7,
            ..base.clone()
        },
        Config {
            hshiftmax: 1e-6,
            vshiftmax: 1e-6,
            nclustshiftmin: 1,
            ..base.clone()
        },
        Config {
            ngoodmin: 100,
            ..base.clone()
        },
    ] {
        assert_eq!(cut(cfg), vec![1; 6]);
    }
    // An origin-time difference above torgdifmax blocks a merger.
    let tiny = GrowClust3DOptions {
        torgdifmax: 1e-9,
        ..opts
    };
    assert_eq!(sizes(&base, &tiny), vec![1; 6]);
    // maxlink 1 and nbeststa 1 still relocate; other norms too.
    let narrow = GrowClust3DOptions {
        maxlink: 1,
        nbeststa: 1,
        ..opts
    };
    assert_eq!(sizes(&base, &narrow), vec![6; 6]);
    for norm in [seis_growclust::Norm::L2, seis_growclust::Norm::RobustL2] {
        assert_eq!(
            cut(Config {
                norm,
                ..base.clone()
            }),
            vec![6; 6]
        );
    }
    // P only.
    let p = sc
        .run(
            m,
            &Config {
                p_only: true,
                ..base.clone()
            },
            &opts,
        )
        .unwrap();
    assert_eq!(p.summary.n_dt_s, 0);
    assert!(p.events.rms_s.iter().all(|v| v.is_nan()));
    assert!(p.summary.mean_res_s.is_nan());
}

#[test]
fn shallow_events_and_grid_edges() {
    // Events near the surface of grids that start at 2 km depth.
    let mut sc = Scenario::new(5, 0.0);
    for d in sc.depth.iter_mut() {
        *d -= 7.5;
    }
    for p in sc.true_xyz.iter_mut() {
        p[2] -= 7.5;
    }
    // (the differential times stay those of the deeper events: only the
    // grid edges matter here)
    let n_sta = sc.st_xy.len();
    let arrays: Vec<Array3<f64>> = sc
        .st_xy
        .iter()
        .map(|s| {
            Array3::from_shape_fn((49, 49, 37), |(i, j, k)| {
                true_time(
                    [
                        -6.0 + 0.25 * i as f64,
                        -6.0 + 0.25 * j as f64,
                        2.0 + 0.5 * k as f64,
                    ],
                    *s,
                )
            })
        })
        .collect();
    let grids = StationGrids {
        grids: arrays
            .iter()
            .map(|a| TravelTimeGrid {
                values: GridValues::F64(a.view()),
                kind: GridKind::Volume,
                origin: [-6.0, -6.0, 2.0],
                spacing: [0.25, 0.25, 0.5],
                scale: 1.0,
            })
            .collect(),
        p: vec![None; n_sta],
        s: (0..n_sta).map(Some).collect(),
    };
    let cfg = config();
    let m = TravelTimeModel::Grids(&grids);
    for shallow in [ShallowMode::Flat, ShallowMode::Reflect, ShallowMode::Linear] {
        let o = GrowClust3DOptions {
            shallow,
            ..Default::default()
        };
        let out = sc.run(m, &cfg, &o).unwrap();
        assert!(!out.warnings.is_empty(), "outside-grid warning");
        assert!(out.warnings[0].contains("extrapolated"));
    }
    let err = sc
        .run(
            m,
            &cfg,
            &GrowClust3DOptions {
                shallow: ShallowMode::Error,
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(matches!(err, GrowClustError::OutsideGrid { .. }), "{err}");
}

#[test]
fn input_checks() {
    let sc = Scenario::new(4, 0.0);
    let n_sta = sc.st_xy.len();
    let cfg = config();
    let opts = GrowClust3DOptions::default();
    let g1 = mean_grid();
    let ok = StationGrids {
        grids: vec![distance(&g1)],
        p: vec![Some(0); n_sta],
        s: vec![None; n_sta],
    };
    sc.run(TravelTimeModel::Grids(&ok), &cfg, &opts).unwrap();
    let fails = |g: &StationGrids, cfg: &Config, o: &GrowClust3DOptions| {
        sc.run(TravelTimeModel::Grids(g), cfg, o)
            .unwrap_err()
            .to_string()
    };
    let datum = Config {
        datum: Datum::Km(1.0),
        ..cfg.clone()
    };
    assert!(fails(&ok, &datum, &opts).contains("datum"));
    let bad_opts = GrowClust3DOptions { maxlink: 0, ..opts };
    assert!(fails(&ok, &cfg, &bad_opts).contains("maxlink"));
    let mut short = ok.clone();
    short.p.pop();
    assert!(fails(&short, &cfg, &opts).contains("station grids"));
    let mut out_of_range = ok.clone();
    out_of_range.s[2] = Some(5);
    assert!(fails(&out_of_range, &cfg, &opts).contains("out of range"));
    let mut missing = ok.clone();
    missing.p[3] = None;
    assert!(fails(&missing, &cfg, &opts).contains("no travel-time grid"));
    let mut bad_grid = ok.clone();
    bad_grid.grids[0].scale = f64::NAN;
    assert!(fails(&bad_grid, &cfg, &opts).contains("scale"));
    let narrow = Array3::from_shape_fn((1, 5, 41), |(_, j, k)| j as f64 + k as f64);
    let too_short = StationGrids {
        grids: vec![distance(&narrow)],
        ..ok.clone()
    };
    assert_eq!(
        fails(&too_short, &cfg, &opts),
        "inconsistent input: station distance 13686.247 m exceeds the maximum distance 1000 m \
         of the grid of station 0"
    );
    let tdif = Config {
        tdifmax: 1e-4,
        ..cfg.clone()
    };
    assert!(fails(&ok, &tdif, &opts).contains("tdifmax"));
    let boot = Config {
        nboot: seis_growclust::MAX_BOOT_VALUES,
        ..cfg.clone()
    };
    assert!(fails(&ok, &boot, &opts).contains("nboot"));

    // Tables: distance and depth limits.
    let depth = [0.0, 40.0];
    let (vp, vs) = ([VP, VP], [3.5, 3.5]);
    let small = Config {
        tt_del1: 10.0,
        ..cfg.clone()
    };
    let t = TravelTimeTables::build(&VelocityModel::from_slices(&depth, &vp, &vs), &small).unwrap();
    let e = sc
        .run(TravelTimeModel::Tables(&t), &cfg, &opts)
        .unwrap_err();
    assert!(e.to_string().contains("extend tt_del1"), "{e}");
    let shallow = Config {
        tt_dep1: 5.0,
        ..cfg.clone()
    };
    let t =
        TravelTimeTables::build(&VelocityModel::from_slices(&depth, &vp, &vs), &shallow).unwrap();
    let e = sc
        .run(TravelTimeModel::Tables(&t), &cfg, &opts)
        .unwrap_err();
    assert!(e.to_string().contains("extend tt_dep1"), "{e}");

    // No events at all.
    let empty: [f64; 0] = [];
    let ei: [i64; 0] = [];
    let out = relocate_3d(
        &Events {
            time: v(&empty),
            lat: v(&empty),
            lon: v(&empty),
            depth: v(&empty),
        },
        &Stations {
            lat: v(&empty),
            lon: v(&empty),
            elev: v(&empty),
        },
        &DiffTimes {
            ev1: v(&ei),
            ev2: v(&ei),
            station: v(&ei),
            phase: v(&ei),
            dt: v(&empty),
            rxcor: v(&empty),
        },
        TravelTimeModel::Grids(&StationGrids::default()),
        &projection(),
        &Config { nboot: 2, ..cfg },
        &opts,
    )
    .unwrap();
    assert!(out.events.lat.is_empty() && out.clusters.size.is_empty());
}

/// P grids of the true field for every station.
fn p_grids<'a>(arrays: &'a [Array3<f32>]) -> StationGrids<'a> {
    let n = arrays.len();
    StationGrids {
        grids: arrays.iter().map(volume).collect(),
        p: (0..n).map(Some).collect(),
        s: vec![None; n],
    }
}

#[test]
fn vpvs_factor_below_001_means_sqrt3() {
    // GrowClust3D's driver replaces vpvs_factor < 0.01 by sqrt(3); a zero
    // factor must not make S times 0 (P-only grids) or P times infinite
    // (S-only grids).
    let sc = Scenario::new(6, 0.002);
    let arrays = true_grids(&sc.st_xy);
    let s_arrays: Vec<Array3<f32>> = arrays.iter().map(|a| a.mapv(|t| t * 1.75)).collect();
    let n = sc.st_xy.len();
    let p_only = p_grids(&arrays);
    let s_only = StationGrids {
        grids: s_arrays.iter().map(volume).collect(),
        p: vec![None; n],
        s: (0..n).map(Some).collect(),
    };
    let opts = GrowClust3DOptions::default();
    for g in [&p_only, &s_only] {
        let run = |vpvs_factor: f64| {
            let cfg = Config {
                vpvs_factor,
                ..config()
            };
            format!(
                "{:?}",
                sc.run(TravelTimeModel::Grids(g), &cfg, &opts).unwrap()
            )
        };
        let sqrt3 = run(3f64.sqrt());
        assert_eq!(run(0.0), sqrt3);
        assert_eq!(run(0.005), sqrt3);
        assert_ne!(run(1.9), sqrt3);
    }
}

#[test]
fn clusters_across_the_antimeridian() {
    // The same synthetic in a frame centred on 180 degrees (Fiji): the
    // events straddle the antimeridian. Results in km must equal those of
    // the original frame, and every longitude must be near the events'.
    let tmerc = |lat0: f64, lon0: f64| {
        seis_growclust::Projection::new(
            seis_growclust::ProjectionKind::TransverseMercator,
            Some(seis_growclust::Ellipsoid::proj("WGS84").unwrap()),
            lat0,
            lon0,
            20.0,
        )
        .unwrap()
    };
    let spec = [([-2.0, 0.0, 8.0], 8), ([2.5, 1.0, 9.0], 6)];
    let here = Scenario::clusters_in(projection(), &spec, 0.002, 11);
    let fiji = Scenario::clusters_in(tmerc(-17.0, 180.0), &spec, 0.002, 11);
    assert!(fiji.lon.iter().any(|l| *l > 179.9) && fiji.lon.iter().any(|l| *l < -179.9));
    let arrays = true_grids(&here.st_xy);
    let g = p_grids(&arrays);
    let cfg = Config {
        nboot: 6,
        ..config()
    };
    let opts = GrowClust3DOptions::default();
    let a = here.run(TravelTimeModel::Grids(&g), &cfg, &opts).unwrap();
    let b = fiji.run(TravelTimeModel::Grids(&g), &cfg, &opts).unwrap();
    assert_eq!(a.events.cluster_size, b.events.cluster_size);
    assert!(b.summary.n_relocated >= 10, "{:?}", b.summary);
    let (xa, xb) = (output_xyz_in(&here.proj, &a), output_xyz_in(&fiji.proj, &b));
    for q in 0..xa.len() {
        for d in 0..3 {
            assert!((xa[q][d] - xb[q][d]).abs() < 1e-6, "event {q}");
        }
        // Same convention as the input, and statistics in km.
        assert!((b.events.lon[q] - fiji.lon[q]).abs() < 0.1);
        assert!((b.events.mad_h[q] - a.events.mad_h[q]).abs() < 1e-6);
        assert!((b.events.se_h[q] - a.events.se_h[q]).abs() < 1e-6);
        let boot = b.bootstrap.as_ref().unwrap();
        assert!((boot.lon_mean[q] - fiji.lon[q]).abs() < 0.1);
        for k in 0..6 {
            assert!((boot.lon[k * xa.len() + q] - fiji.lon[q]).abs() < 0.1);
        }
    }
    for (c, lon) in b.clusters.lon.iter().enumerate() {
        let dist = (lon.abs() - 180.0).abs();
        assert!(dist < 0.1, "cluster {c} centroid longitude {lon}");
        assert!((b.clusters.depth[c] - a.clusters.depth[c]).abs() < 1e-6);
    }
    assert!(
        b.merges.dlon.iter().all(|d| d.abs() < 0.1),
        "{:?}",
        b.merges.dlon
    );
    // Longitudes given in [0, 360) come back in [0, 360).
    let mut east = Scenario::clusters_in(tmerc(-17.0, 180.0), &spec, 0.002, 11);
    for l in east.lon.iter_mut().chain(east.slon.iter_mut()) {
        *l = l.rem_euclid(360.0);
    }
    let c = east.run(TravelTimeModel::Grids(&g), &cfg, &opts).unwrap();
    assert!(c.events.lon.iter().all(|l| (179.0..181.0).contains(l)));
    assert!(c.clusters.lon.iter().all(|l| (179.0..181.0).contains(l)));
    let boot = c.bootstrap.as_ref().unwrap();
    assert!(boot.lon.iter().all(|l| (179.0..181.0).contains(l)));
}

#[test]
fn transverse_mercator_domain() {
    // 85 degrees from the central meridian on the equator is outside the
    // projection's domain (PROJ returns infinity): a typed error, not a
    // finite position on the wrong side of the globe.
    let p =
        seis_growclust::Projection::from_proj_names("tmerc", "WGS84", 0.0, 0.0, 0.0, None).unwrap();
    let z = [0.0];
    let err = relocate_3d(
        &Events {
            time: v(&z),
            lat: v(&z),
            lon: v(&[85.0]),
            depth: v(&[5.0]),
        },
        &Stations {
            lat: v(&[]),
            lon: v(&[]),
            elev: v(&[]),
        },
        &DiffTimes {
            ev1: v(&[]),
            ev2: v(&[]),
            station: v(&[]),
            phase: v(&[]),
            dt: v(&[]),
            rxcor: v(&[]),
        },
        TravelTimeModel::Grids(&StationGrids::default()),
        &p,
        &config(),
        &GrowClust3DOptions::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("outside the domain"), "{err}");
    // NonLinLoc's NONE (degrees) is not a frame: a typed error.
    let none = seis_growclust::Projection::from_nll_trans("NONE").unwrap();
    let err = relocate_3d(
        &Events {
            time: v(&z),
            lat: v(&z),
            lon: v(&z),
            depth: v(&[5.0]),
        },
        &Stations {
            lat: v(&[]),
            lon: v(&[]),
            elev: v(&[]),
        },
        &DiffTimes {
            ev1: v(&[]),
            ev2: v(&[]),
            station: v(&[]),
            phase: v(&[]),
            dt: v(&[]),
            rxcor: v(&[]),
        },
        TravelTimeModel::Grids(&StationGrids::default()),
        &none,
        &config(),
        &GrowClust3DOptions::default(),
    )
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "invalid parameter projection: NONE (x and y are longitude and latitude in degrees) is \
         not a map projection"
    );
}

#[test]
fn maxlink_and_nbeststa_change_results() {
    let sc = Scenario::clusters(&[([0.0, 0.0, 8.0], 14)], 0.01, 5);
    let arrays = true_grids(&sc.st_xy);
    let g = p_grids(&arrays);
    let base = GrowClust3DOptions::default();
    let run = |o: GrowClust3DOptions| {
        let out = sc.run(TravelTimeModel::Grids(&g), &config(), &o).unwrap();
        (format!("{:?}", out.events.lat), format!("{:?}", out.merges))
    };
    let reference = run(base);
    for o in [
        GrowClust3DOptions { maxlink: 1, ..base },
        GrowClust3DOptions {
            nbeststa: 1,
            ..base
        },
    ] {
        let r = run(o);
        assert_ne!(r.0, reference.0, "{o:?}");
        assert_ne!(r.1, reference.1, "{o:?}");
    }
}

#[test]
fn shallow_modes_change_results() {
    // A cluster at 0.6 km: the grid search reaches above the top of the
    // grids (z = 0) and of the tables (depth 0), where the shallow mode
    // decides the travel times.
    let sc = Scenario::clusters(&[([0.0, 0.0, 0.9], 8)], 0.002, 3);
    let arrays = true_grids(&sc.st_xy);
    let g = p_grids(&arrays);
    let cfg = config();
    let depth = [0.0, 40.0];
    let (vp, vs) = ([VP, VP], [VP / VPVS, VP / VPVS]);
    let tables =
        TravelTimeTables::build(&VelocityModel::from_slices(&depth, &vp, &vs), &cfg).unwrap();
    for model in [TravelTimeModel::Grids(&g), TravelTimeModel::Tables(&tables)] {
        let run = |shallow| {
            sc.run(
                model,
                &cfg,
                &GrowClust3DOptions {
                    shallow,
                    ..Default::default()
                },
            )
        };
        let out: Vec<String> = [ShallowMode::Flat, ShallowMode::Reflect, ShallowMode::Linear]
            .into_iter()
            .map(|m| format!("{:?}", run(m).unwrap().events))
            .collect();
        assert_ne!(out[0], out[1]);
        assert_ne!(out[0], out[2]);
        assert_ne!(out[1], out[2]);
        let err = run(ShallowMode::Error).unwrap_err();
        assert!(matches!(err, GrowClustError::OutsideGrid { .. }), "{err}");
    }
}
