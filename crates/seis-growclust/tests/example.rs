//! Differential tests on the EXAMPLE dataset of the GrowClust distribution
//! (Spanish Springs, 1616 events, 50214 pairs, 0.56 M differential times).
//!
//! Tolerances (see PORTING.md): the original is single precision, the
//! rewrite double. The double-precision build of the original matches the
//! rewrite to the printed digit (`example_matches_double_precision_original`),
//! so differences against the single-precision program are rounding effects
//! at grid-search near-ties. The two builds of the original differ by as
//! much: p90 14 m / 26 m, p99 26 m / 269 m (horizontal / vertical), one of
//! 1616 events relocated differently. The bounds below are about twice
//! those values.

mod common;

use common::*;
use seis_growclust::io::*;
use std::path::Path;

/// Largest table difference attributable to printing with four decimals
/// (5e-5 on each side) plus single-precision ray tracing (< 3e-5 s on
/// travel times of up to 40 s).
const TABLE_TOL: f64 = 1.5e-4;
/// The original rounds the interpolated model to 4 decimals when it writes
/// and re-reads `vzfine` (e.g. Vs = 4.5/1.732 = 2.598152 becomes 2.5982,
/// 2e-5 relative), which changes S times by up to 4e-4 s at 200 km.
const TABLE_TOL_ROUNDED_MODEL: f64 = 5e-4;

#[test]
fn example_matches_published_output() {
    let Some(d) = example_dir() else { return };
    let run = run_control_file(&d.path().join("ssprings.inp"), None, d.path()).unwrap();
    let ex = vendor().join("EXAMPLE");

    // Interpolated model: identical text.
    assert_eq!(
        text(&d.path().join("TT/vzfine.txt")),
        text(&ex.join("TT/vzfine.txt"))
    );
    // Travel-time tables.
    for (f, tol) in [
        ("TT/tt.pg", TABLE_TOL),
        ("TT/tt.sg", TABLE_TOL_ROUNDED_MODEL),
    ] {
        let a = parse_table(&text(&d.path().join(f)), f).unwrap();
        let b = parse_table(&text(&ex.join(f)), f).unwrap();
        let diff = max_table_diff(&a, &b);
        assert!(diff <= tol, "{f}: max difference {diff}");
    }

    // Catalog, event by event.
    let rust = parse_catalog(&text(&d.path().join("OUT/out.growclust_cat")), "rust").unwrap();
    let orig = parse_catalog(&text(&ex.join("OUT/out.growclust_cat")), "published").unwrap();
    let c = compare_catalogs(&rust, &orig, 1616);
    eprintln!("EXAMPLE vs published: {}", c.summary());
    assert!(c.relocated_mismatch <= 0.005);
    // Observed 1.0 for cluster numbers, sizes and counts; the double-
    // precision original agrees with the single-precision one on only 0.74
    // (numbers) and 0.56 (sizes), so these bounds are tight for this
    // dataset rather than general.
    assert!(c.same_cluster >= 0.98, "{}", c.same_cluster);
    assert!(c.same_size >= 0.95, "{}", c.same_size);
    assert!(c.same_counts() >= 0.95, "{}", c.same_counts());
    assert!(CatalogDiff::pct(&c.dh, 50.0) <= 1.5);
    assert!(CatalogDiff::pct(&c.dz, 50.0) <= 1.5);
    assert!(CatalogDiff::pct(&c.dh, 90.0) <= 30.0);
    assert!(CatalogDiff::pct(&c.dz, 90.0) <= 60.0);
    assert!(CatalogDiff::pct(&c.dh, 99.0) <= 75.0);
    assert!(CatalogDiff::pct(&c.dz, 99.0) <= 600.0);
    assert!(CatalogDiff::pct(&c.dt, 99.0) <= 0.015);
    assert!(CatalogDiff::pct(&c.drms, 99.0) <= 0.02);

    // Run summary.
    let s = &run.output.summary;
    assert_eq!(s.n_events, 1616);
    assert_eq!(s.n_pairs, 50214);
    assert!((s.n_relocated as i64 - 734).abs() <= 8, "{}", s.n_relocated);
    assert!((s.n_pairs_used as i64 - 48459).abs() <= 500);
    assert!((s.rms_p - 0.0708).abs() <= 0.002 && (s.rms_s - 0.0244).abs() <= 0.002);
    let log_rows = growlog(&text(&d.path().join("OUT/out.growclust_log")));
    let orig_rows = growlog(&text(&ex.join("OUT/out.growclust_log")));
    assert_eq!(log_rows.len(), run.output.merges.len());
    assert!((log_rows.len() as i64 - orig_rows.len() as i64).abs() <= 8);
    // One merge decided differently shifts later rows and the tree sizes
    // printed in them, so compare the linked events and the data counts
    // (CID1, CID2, NPR, NDT) as sets.
    let key = |r: &(Vec<i64>, Vec<f64>)| (r.0[0], r.0[1], r.0[6], r.0[7]);
    let theirs: std::collections::HashSet<_> = orig_rows.iter().map(key).collect();
    let same = log_rows.iter().filter(|r| theirs.contains(&key(r))).count();
    eprintln!("{same} of {} merges identical", orig_rows.len());
    // The double-precision build of the original shares 630 of 728 with the
    // single-precision one; the rewrite shares 619.
    assert!(
        same as f64 >= 0.8 * orig_rows.len() as f64,
        "{same} of {} merges identical",
        orig_rows.len()
    );

    // The cluster file lists every event once (nbranch_min = 1).
    let cl = parse_clusters(&text(&d.path().join("OUT/out.growclust_clust")), "clust").unwrap();
    assert_eq!(cl.members.len(), 1616);
    assert_eq!(cl.clusters.len(), run.output.clusters.size.len());
    assert_eq!(cl.clusters[0].size, run.output.clusters.size[0]);
}

#[test]
fn example_single_precision_oracle() {
    let Some(bin) = oracle() else { return };
    let Some(d) = example_dir() else { return };
    run_fortran(&bin, d.path(), "ssprings.inp", None);
    let ex = vendor().join("EXAMPLE");
    // The reference build reproduces the published catalog exactly, so the
    // comparisons against the published files above apply to it.
    assert_eq!(
        text(&d.path().join("OUT/out.growclust_cat")),
        text(&ex.join("OUT/out.growclust_cat"))
    );
    // Tables ray-traced from the original's (rounded) interpolated model
    // agree to the printed precision for both phases.
    let r = rust_run(d.path(), "ssprings.inp", None);
    for (t, f) in [(&r.tables.p, "TT/tt.pg"), (&r.tables.s, "TT/tt.sg")] {
        let theirs = parse_table(&text(&d.path().join(f)), f).unwrap();
        let diff = max_table_diff(t, &theirs);
        assert!(diff <= TABLE_TOL, "{f}: {diff}");
    }
}

#[test]
fn example_matches_double_precision_original() {
    let Some(bin) = oracle_f64() else { return };
    let Some(d) = example_dir() else { return };
    run_fortran(&bin, d.path(), "ssprings.inp", None);
    let r = rust_run(d.path(), "ssprings.inp", None);
    assert_eq!(r.out.summary.n_events, 1616);
    assert_matches_f64_run(d.path(), &r, "EXAMPLE", false);
}

/// Removes the ties of `IN/xcordata.txt`: the first correlation of pair `k`
/// (counted from 1) from 0.6 to below 0.99 is raised by `k 1e-7`. The
/// correlations have two decimals, so no two pairs' sums are equal then.
fn remove_ties(dir: &Path) {
    let path = dir.join("IN/xcordata.txt");
    let (mut pair, mut raised) = (0, 0);
    let mut out = String::new();
    for line in text(&path).lines() {
        let field: Vec<&str> = line.split_whitespace().collect();
        if field[0] == "#" {
            pair += 1;
        } else {
            let cc: f64 = field[2].parse().unwrap();
            assert_eq!(cc, (cc * 100.0).round() / 100.0);
            if raised < pair && (0.6..0.99).contains(&cc) {
                raised = pair;
                let cc = cc + f64::from(pair) * 1e-7;
                out += &format!("{} {} {cc:.7} {}\n", field[0], field[1], field[3]);
                continue;
            }
        }
        out += &format!("{line}\n");
    }
    assert!(pair < 100_000);
    std::fs::write(&path, out).unwrap();
}

/// As it comes, 96 % of the EXAMPLE's pairs tie, so the test above also needs
/// the original's order of ties. Without ties the port is the original too,
/// merge for merge.
#[test]
fn example_without_ties_matches_double_precision_original() {
    let Some(bin) = oracle_f64() else { return };
    let Some(d) = example_dir() else { return };
    remove_ties(d.path());
    run_fortran(&bin, d.path(), "ssprings.inp", None);
    let r = rust_run(d.path(), "ssprings.inp", None);
    assert_eq!(r.out.summary.n_events, 1616);
    assert_matches_f64_run(d.path(), &r, "EXAMPLE without ties", false);
}
