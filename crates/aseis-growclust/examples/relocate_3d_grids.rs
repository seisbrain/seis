//! Time `relocate_3d` on a benchmark dataset made by
//! `scripts/make_dataset.py` and `scripts/make_grids.py`:
//! `relocate_3d_grids DATASET NBOOT [tables]`. Reads the arrays in
//! `DATASET/3d` and the P grids named in `DATASET/3d/meta.txt` (or, with
//! `tables`, builds 1-D tables from `DATASET/IN/vzmodel.txt`), runs the
//! engine with the default options and Vp/Vs 1.732, and prints
//! `TIMES read engine total` in seconds (the engine time excludes reading).
//! `RAYON_NUM_THREADS` sets the thread count.

use std::time::Instant;

use aseis_growclust::io::parse_velocity_model;
use aseis_growclust::{
    Config, DiffTimes, Events, GridKind, GridValues, GrowClust3DOptions, Projection, StationGrids,
    Stations, TravelTimeGrid, TravelTimeModel, TravelTimeTables, parse_nll_header, relocate_3d,
};
use ndarray::{Array3, ArrayView1};

type Fail = Box<dyn std::error::Error>;

fn rows(path: &str) -> Result<Vec<Vec<String>>, Fail> {
    Ok(std::fs::read_to_string(path)
        .map_err(|e| format!("{path}: {e}"))?
        .lines()
        .map(|l| l.split_whitespace().map(String::from).collect())
        .collect())
}

fn column<T: std::str::FromStr>(rows: &[Vec<String>], j: usize) -> Result<Vec<T>, Fail> {
    rows.iter()
        .map(|r| {
            r.get(j)
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| format!("bad column {j} in {r:?}").into())
        })
        .collect()
}

fn main() -> Result<(), Fail> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        return Err("usage: relocate_3d_grids DATASET NBOOT [tables]".into());
    }
    let (dir, nboot) = (&args[1], args[2].parse::<usize>()?);
    let use_tables = args.get(3).is_some_and(|a| a == "tables");
    let t0 = Instant::now();
    let meta = rows(&format!("{dir}/3d/meta.txt"))?;
    let meta = meta.first().ok_or("empty meta.txt")?;
    let (lat0, lon0, grid_dir) = (meta[0].parse()?, meta[1].parse()?, &meta[2]);
    let ev = rows(&format!("{dir}/3d/events.txt"))?;
    let st = rows(&format!("{dir}/3d/stations.txt"))?;
    let dt = rows(&format!("{dir}/3d/dts.txt"))?;
    let (time, lat, lon, depth): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) = (
        column(&ev, 0)?,
        column(&ev, 1)?,
        column(&ev, 2)?,
        column(&ev, 3)?,
    );
    let (slat, slon): (Vec<f64>, Vec<f64>) = (column(&st, 1)?, column(&st, 2)?);
    let elev = vec![0.0; slat.len()];
    let (ev1, ev2, sta, phase): (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) = (
        column(&dt, 0)?,
        column(&dt, 1)?,
        column(&dt, 2)?,
        column(&dt, 3)?,
    );
    let (dts, rxcor): (Vec<f64>, Vec<f64>) = (column(&dt, 4)?, column(&dt, 5)?);
    let cfg = Config {
        nboot,
        vpvs_factor: 1.732,
        ..Config::default()
    };
    let mut arrays = Vec::new();
    let mut heads = Vec::new();
    let mut tables = None;
    if use_tables {
        let path = format!("{dir}/IN/vzmodel.txt");
        let model = parse_velocity_model(&std::fs::read_to_string(&path)?, &path)?;
        tables = Some(TravelTimeTables::build(&model.view(), &cfg)?);
    } else {
        for r in &st {
            let stem = format!("{grid_dir}/model.P.{}.time", r[0]);
            let head = parse_nll_header(&std::fs::read_to_string(format!("{stem}.hdr"))?, &stem)?;
            let bytes = std::fs::read(format!("{stem}.buf"))?;
            let v: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            arrays.push(Array3::from_shape_vec(
                (head.n[0], head.n[1], head.n[2]),
                v,
            )?);
            heads.push(head);
        }
    }
    let grids = StationGrids {
        grids: arrays
            .iter()
            .zip(&heads)
            .map(|(a, h)| TravelTimeGrid {
                values: GridValues::F32(a.view()),
                kind: GridKind::Volume,
                origin: h.origin,
                spacing: h.spacing,
                scale: 1.0,
            })
            .collect(),
        p: (0..arrays.len()).map(Some).collect(),
        s: vec![None; arrays.len()],
    };
    let model = match &tables {
        Some(t) => TravelTimeModel::Tables(t),
        None => TravelTimeModel::Grids(&grids),
    };
    let proj = Projection::from_names("tmerc", "WGS84", lat0, lon0, 0.0, None)?;
    let v = ArrayView1::from;
    let t1 = Instant::now();
    let out = relocate_3d(
        &Events {
            time: v(&time),
            lat: v(&lat),
            lon: v(&lon),
            depth: v(&depth),
        },
        &Stations {
            lat: v(&slat),
            lon: v(&slon),
            elev: v(&elev),
        },
        &DiffTimes {
            ev1: ArrayView1::from(&ev1),
            ev2: ArrayView1::from(&ev2),
            station: ArrayView1::from(&sta),
            phase: ArrayView1::from(&phase),
            dt: v(&dts),
            rxcor: v(&rxcor),
        },
        model,
        &proj,
        &cfg,
        &GrowClust3DOptions::default(),
    )?;
    let t2 = Instant::now();
    println!(
        "relocated {} of {}",
        out.summary.n_relocated, out.summary.n_events
    );
    println!(
        "TIMES {:.4} {:.4} {:.4}",
        (t1 - t0).as_secs_f64(),
        (t2 - t1).as_secs_f64(),
        (t2 - t0).as_secs_f64()
    );
    Ok(())
}
