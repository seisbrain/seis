//! Replays an association from dumped inputs and prints its wall time and
//! a digest of the output (for profiling and for checking that speed work
//! leaves results unchanged).
//!
//! `cargo run --release -p aseis-pyocto --example replay -- DIR [REPS]`,
//! where DIR holds `sx.bin`, `sy.bin`, `sz.bin`, `sp.bin`, `ss.bin`
//! (stations, f64), `t.bin` (f64), `st.bin`, `ph.bin` (i64) of the picks,
//! `config.txt` (one `name value...` per line) and `model.txt`
//! (`kind 0d|1d p_velocity . s_velocity . tolerance . cutoff . table PATH`).
//! Threads: `RAYON_NUM_THREADS`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aseis_pyocto::{
    Association, Config, Homogeneous, Picks, Station, TableModel, TravelTimeTable, VelocityModel,
    associate,
};
use ndarray::Array1;

fn f64s(dir: &Path, name: &str) -> Vec<f64> {
    let b = std::fs::read(dir.join(name)).expect(name);
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

fn i64s(dir: &Path, name: &str) -> Vec<i64> {
    let b = std::fs::read(dir.join(name)).expect(name);
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

fn words(dir: &Path, name: &str) -> HashMap<String, Vec<String>> {
    let text = std::fs::read_to_string(dir.join(name)).expect(name);
    let mut out = HashMap::new();
    for line in text.lines() {
        let mut w = line.split_whitespace().map(str::to_string);
        if let Some(k) = w.next() {
            out.insert(k, w.collect());
        }
    }
    out
}

fn digest(o: &Association) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |v: u64| {
        for b in v.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for f in [&o.time, &o.x, &o.y, &o.z, &o.assignment_residual] {
        f.iter().for_each(|v| eat(v.to_bits()));
    }
    for u in [&o.n_picks, &o.assignment_event, &o.assignment_pick] {
        u.iter().for_each(|&v| eat(v as u64));
    }
    h
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let reps: usize = args.get(2).map_or(1, |r| r.parse().unwrap());
    let (sx, sy, sz) = (
        f64s(dir, "sx.bin"),
        f64s(dir, "sy.bin"),
        f64s(dir, "sz.bin"),
    );
    let (sp, ss) = (f64s(dir, "sp.bin"), f64s(dir, "ss.bin"));
    let stations: Vec<Station> = (0..sx.len())
        .map(|i| Station {
            x: sx[i],
            y: sy[i],
            z: sz[i],
            p_residual: sp[i],
            s_residual: ss[i],
        })
        .collect();
    let time = Array1::from(f64s(dir, "t.bin"));
    let station = Array1::from(i64s(dir, "st.bin"));
    let phase = Array1::from(i64s(dir, "ph.bin"));
    let cfg = words(dir, "config.txt");
    let num = |k: &str, i: usize| -> f64 { cfg[k][i].parse().unwrap() };
    let mut c = Config::new(
        (num("xlim", 0), num("xlim", 1)),
        (num("ylim", 0), num("ylim", 1)),
        (num("zlim", 0), num("zlim", 1)),
        num("time_before", 0),
    );
    c.time_slicing = num("time_slicing", 0);
    c.min_node_size = num("min_node_size", 0);
    c.min_node_size_location = num("min_node_size_location", 0);
    c.pick_match_tolerance = num("pick_match_tolerance", 0);
    c.min_interevent_time = num("min_interevent_time", 0);
    c.exponential_edt = num("exponential_edt", 0) != 0.0;
    c.edt_pick_std = num("edt_pick_std", 0);
    c.max_pick_overlap = num("max_pick_overlap", 0) as u32;
    c.n_picks = num("n_picks", 0) as u32;
    c.n_p_picks = num("n_p_picks", 0) as u32;
    c.n_s_picks = num("n_s_picks", 0) as u32;
    c.n_p_and_s_picks = num("n_p_and_s_picks", 0) as u32;
    c.refinement_iterations = num("refinement_iterations", 0) as u32;
    c.queue_memory_protection_dfs_size = num("queue_memory_protection_dfs_size", 0) as u32;
    c.location_split_depth = num("location_split_depth", 0) as u32;
    c.location_split_return = num("location_split_return", 0) as u32;
    c.min_pick_fraction = num("min_pick_fraction", 0);
    c.legacy_pyocto = std::env::var("LEGACY").is_ok_and(|v| v == "1");
    let text = std::fs::read_to_string(dir.join("model.txt")).expect("model.txt");
    let w: Vec<&str> = text.split_whitespace().collect();
    let m: HashMap<&str, Vec<String>> = w
        .chunks(2)
        .map(|kv| (kv[0], vec![kv[1].to_string()]))
        .collect();
    let mv = |k: &str| -> f64 { m[k][0].parse().unwrap() };
    let model = if m["kind"][0] == "0d" {
        VelocityModel::Homogeneous(Homogeneous {
            association_cutoff_distance: mv("cutoff"),
            ..Homogeneous::new(mv("p_velocity"), mv("s_velocity"), mv("tolerance"))
        })
    } else {
        let table = Arc::new(TravelTimeTable::read(&m["table"][0]).unwrap());
        VelocityModel::Table(TableModel {
            association_cutoff_distance: mv("cutoff"),
            ..TableModel::new(table, mv("tolerance"))
        })
    };
    let picks = Picks {
        time: time.view(),
        station: station.view(),
        phase: phase.view(),
    };
    let mut best = f64::INFINITY;
    let mut out = Association::default();
    for _ in 0..reps {
        let t = Instant::now();
        out = associate(&stations, picks, &c, &model, &model).unwrap();
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!(
        "{} wall {best:.3} s events {} assignments {} digest {:016x}",
        dir.display(),
        out.time.len(),
        out.assignment_pick.len(),
        digest(&out)
    );
}
