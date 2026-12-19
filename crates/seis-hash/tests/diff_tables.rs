//! Takeoff angle tables against the original MK_TABLE/GET_TTS, node by node
//! and between nodes, for the five velocity models shipped with HASH.

mod common;

use common::{Control, Event, Obs};

#[test]
fn takeoff_angles_match_oracle() {
    let Some(bin) = common::oracle() else { return };
    // Depths on and between the 2 km table nodes, distances likewise,
    // including 0-2 km (extrapolated in both programs), beyond the 300 km
    // table edge, and around GET_TTS's 999 km extrapolation limit (the last
    // node pair's midpoint is 299 km, so 1298 km is the last distance with
    // an angle).
    let depths: Vec<f64> = (0..=200).map(|k| k as f64 * 0.5).collect();
    let mut dists: Vec<f64> = (0..=304).map(|k| k as f64).collect();
    dists.extend([600.0, 1000.0, 1297.5, 1298.5, 1500.0]);
    let mut report = Vec::new();
    for path in common::model_paths() {
        let events: Vec<Event> = depths
            .iter()
            .map(|&d| {
                let obs = dists
                    .iter()
                    .map(|&x| Obs::new(45.0, 0.0, 0.0, 0.0, x, 1, 0, 0.0))
                    .collect();
                Event::new(d, 1.0, obs)
            })
            .collect();
        let control = Control {
            npolmin: 1_000_000, // fail every event right after the OBS lines
            nmc: 1,
            delmax: 10_000.0,
            models: vec![path.clone()],
            ..Control::default()
        };
        let out = common::run_oracle(&bin, "tables", &events, &control);
        let table = &common::tables(std::slice::from_ref(&path))[0];
        let mut diffs = Vec::new();
        let mut missing_mismatch = 0;
        for (ie, &d) in depths.iter().enumerate() {
            let oracle: std::collections::HashMap<usize, f64> = out
                .obs
                .get(&ie)
                .map(|v| v.iter().map(|&(i, _, t)| (i, t)).collect())
                .unwrap_or_default();
            for (io, &x) in dists.iter().enumerate() {
                match (table.takeoff(x, d), oracle.get(&io)) {
                    (Some((t, _)), Some(&o)) => diffs.push(((t - o).abs(), d, x, t, o)),
                    (None, None) => {}
                    _ => missing_mismatch += 1,
                }
            }
        }
        diffs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n = diffs.len();
        let q = |f: f64| diffs[((n as f64 * f) as usize).min(n - 1)].0;
        let worst = diffs[n - 1];
        let over_01 = diffs.iter().filter(|d| d.0 > 0.1).count();
        report.push(format!(
            "{}: n={n} median={:.4} p99={:.4} p999={:.4} max={:.3} at depth {} dist {} (rust {:.3}, oracle {:.3}); >0.1deg: {over_01}; availability mismatches: {missing_mismatch}",
            path.file_name().unwrap().to_string_lossy(),
            q(0.5),
            q(0.99),
            q(0.999),
            worst.0,
            worst.1,
            worst.2,
            worst.3,
            worst.4
        ));
        // Tolerances: the oracle traces rays in single precision and prints
        // three decimals, so 99 percent of the angles must agree to 0.002
        // degrees (print rounding is 0.0005). A few lookups sit where two
        // branches arrive within single-precision rounding of each other
        // (near-horizontal rays at layer interfaces), so the first arrival
        // switches branch and the angle jumps by up to about a degree; at
        // most 0.1 percent of lookups may differ by more than 0.05 degrees
        // and none by more than 2 degrees.
        let over_005 = diffs.iter().filter(|d| d.0 > 0.05).count();
        assert_eq!(missing_mismatch, 0, "{}", report.last().unwrap());
        assert!(q(0.99) < 0.002, "{}", report.last().unwrap());
        assert!(
            (over_005 as f64) < 0.001 * n as f64,
            "{}",
            report.last().unwrap()
        );
        assert!(worst.0 < 2.0, "{}", report.last().unwrap());
    }
    for line in &report {
        eprintln!("{line}");
    }
}
