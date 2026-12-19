//! The Podvin-Lecomte finite-difference scheme against the original
//! `Time_3d` compiled in double precision, from a single node at time 0
//! (the original's multiple-source mode), which compares the stencils,
//! scans and reverse passes without the initialization around a point
//! source (compared through Grid2Time in `accuracy.rs`).
//!
//! The test compiles `tests/data/time3d_scheme_harness.c` with
//! `../../vendor/nonlinloc/src/Time_3d_NLL.c` using `cc` (or `$CC`), or
//! runs a prebuilt harness named by `NLL_TIME3D_SCHEME`.

mod common;

use ndarray::Array3;
use seis_core::rng::Rng;
use seis_nonlinloc::GridValues;
use seis_nonlinloc::io::{FloatType, encode};
use seis_nonlinloc::plfd::podvin_lecomte_from_node;
use seis_testsupport::oracle::skip;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Relative differences |ours - original| / max(original, 1) agree to this
/// (float32 rounding of the times) except on layered models with head
/// waves (kinds 1 and 4 below), where up to [`TIE_DIFF`] either way: we
/// accept a stencil whose validity is a tie in exact arithmetic (`TIE` in
/// `plfd::face`; PORTING.md), where the original's rounding may reject it,
/// and the flags that follow differ (with `TIE` zero every model of
/// `scheme_matches_original` agrees to 2.5e-7). Bounds: the measured
/// values (4.5e-7 and 2.9e-5) plus 25%.
const AGREE: f64 = 5.6e-7;
const TIE_DIFF: f64 = 3.6e-5;
/// Kinds of [`model`] whose interfaces can make such ties.
const LAYERED: [usize; 2] = [1, 4];

/// The compiled harness, deleted with its directory when dropped.
struct Harness {
    exe: PathBuf,
    dir: Option<PathBuf>,
}

impl Drop for Harness {
    fn drop(&mut self) {
        if let Some(d) = &self.dir {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

/// The harness: `$NLL_TIME3D_SCHEME`, or compiled here with `$CC` (a
/// command and its arguments, split on whitespace; default `cc`).
fn harness() -> Option<Harness> {
    if let Some(exe) = std::env::var_os("NLL_TIME3D_SCHEME").filter(|v| !v.is_empty()) {
        return Some(Harness {
            exe: exe.into(),
            dir: None,
        });
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = root.join("../../vendor/nonlinloc/src/Time_3d_NLL.c");
    if !src.exists() {
        return skip("vendor/nonlinloc source missing");
    }
    let cc = std::env::var("CC").unwrap_or_default();
    let mut cc = cc.split_whitespace();
    // the directory goes with `h`, also when compiling fails
    let dir = common::workdir("t3d");
    let exe = dir.join("time3d_scheme");
    let mut h = Harness {
        exe: PathBuf::new(),
        dir: Some(dir),
    };
    let out = Command::new(cc.next().unwrap_or("cc"))
        .args(cc)
        .args(["-O2", "-DNO_IEEE_PROTOCOL", "-w"])
        .arg(root.join("tests/data/time3d_scheme_harness.c"))
        .arg(&src)
        .args(["-lm", "-o"])
        .arg(&exe)
        .output();
    match out {
        Ok(o) if o.status.success() => {
            h.exe = exe;
            Some(h)
        }
        Ok(o) => skip(&format!(
            "cc failed: {}",
            String::from_utf8_lossy(&o.stderr)
        )),
        Err(e) => skip(&format!("no C compiler: {e}")),
    }
}

fn write_f64(path: &Path, a: &Array3<f64>) {
    std::fs::write(path, encode(&GridValues::F64(a.view()), FloatType::Double)).unwrap();
}

/// Times of the original from time 0 at `node`.
fn original_from_node(h: &Harness, m: &Array3<f64>, node: [usize; 3]) -> Array3<f64> {
    let d = common::workdir("t3d-run");
    let (nx, ny, nz) = m.dim();
    let mut t0 = Array3::from_elem((nx, ny, nz), f64::INFINITY);
    t0[node] = 0.0;
    write_f64(&d.join("hs.bin"), m);
    write_f64(&d.join("t0.bin"), &t0);
    let out = Command::new(&h.exe)
        .args([nx.to_string(), ny.to_string(), nz.to_string()])
        .arg(d.join("hs.bin"))
        .arg(d.join("t.bin"))
        .arg(d.join("t0.bin"))
        .output();
    let b = std::fs::read(d.join("t.bin"));
    std::fs::remove_dir_all(&d).unwrap();
    let out = out.unwrap();
    assert!(out.status.success(), "{out:?}");
    let b = b.unwrap();
    let v: Vec<f64> = b
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    Array3::from_shape_vec((nx, ny, nz), v).unwrap()
}

/// Largest relative difference |ours - original| / max(original, 1) and
/// its node, over every node: both times must be finite (every node of a
/// grid of finite slowness is reached), so a NaN or a missed node fails
/// rather than dropping out of the maximum.
fn largest_difference(ours: &Array3<f32>, c: &Array3<f64>, what: &str) -> (f64, [usize; 3]) {
    assert_eq!(ours.dim(), c.dim(), "{what}");
    let mut worst = (0.0, [0; 3]);
    let mut compared = 0;
    for ((i, j, k), &a) in ours.indexed_iter() {
        let (a, b) = (f64::from(a), c[[i, j, k]]);
        assert!(
            a.is_finite() && b.is_finite(),
            "{what}: ours {a}, original {b} at {:?}",
            [i, j, k]
        );
        let d = (a - b).abs() / b.max(1.0);
        if d > worst.0 {
            worst = (d, [i, j, k]);
        }
        compared += 1;
    }
    assert_eq!(compared, c.len(), "{what}");
    worst
}

/// Cell slowness of model `kind`: homogeneous, two layers, a gradient,
/// cell-by-cell variations, a low-velocity layer. Values are float32, as
/// Grid2Time reads them.
fn model(kind: usize, n: [usize; 3]) -> Array3<f64> {
    Array3::from_shape_fn((n[0], n[1], n[2]), |(i, j, k)| match kind {
        0 => 0.1,
        1 => {
            if k > n[2] / 3 {
                0.05
            } else {
                0.1
            }
        }
        2 => 0.1 / (1.0 + 0.05 * k as f64),
        3 => 0.05 + 0.1 * ((i * 7 + j * 13 + k * 3) % 5) as f64 / 5.0,
        _ => {
            if k > n[2] / 4 && k < n[2] / 2 {
                0.12
            } else {
                0.07
            }
        }
    })
    .mapv(|v| f64::from(v as f32))
}

#[test]
fn scheme_matches_original() {
    let Some(h) = harness() else { return };
    let mut r = Rng::for_stream(777, 0);
    let mut worst: f64 = 0.0;
    for case in 0..60 {
        // from 2 nodes per axis (a 2D slab when the first is 2) to 31
        let n: [usize; 3] = std::array::from_fn(|_| 2 + (r.uniform() * 30.0) as usize);
        let kind = case % 5;
        let m = model(kind, n);
        let node: [usize; 3] =
            std::array::from_fn(|a| ((n[a] - 1) as f64 * r.uniform()).round() as usize);
        let ours = podvin_lecomte_from_node(m.view(), node).unwrap();
        let c = original_from_node(&h, &m, node);
        let what = format!("case {case}: n {n:?} node {node:?} kind {kind}");
        let (d, at) = largest_difference(&ours, &c, &what);
        eprintln!("{what}: {d:.2e} at {at:?}");
        if d > AGREE {
            assert!(LAYERED.contains(&kind), "{what}: {d:e} at {at:?}");
            assert!(d <= TIE_DIFF, "{what}: {d:e} at {at:?}");
        }
        worst = worst.max(d);
    }
    eprintln!("worst relative difference {worst:e}");
}

/// Smooth cell slowness in [0.05, 0.2] (float32 values) of a random
/// sinusoid from `seed`.
fn smooth(n: [usize; 3], seed: u64) -> Array3<f64> {
    let mut r = Rng::for_stream(seed, 0);
    let (a, b, c) = (r.uniform(), r.uniform(), r.uniform());
    Array3::from_shape_fn((n[0], n[1], n[2]), |(i, j, k)| {
        let x = 0.5 + 0.5 * (a * i as f64 + b * j as f64 * 0.7 + c * k as f64 * 1.3).sin();
        f64::from((0.05 + 0.15 * x) as f32)
    })
}

/// Models whose first arrivals come back through planes the box has
/// passed agree with the original to [`AGREE`]:
///
/// * fast layers, a channel, a shell and a lattice (1:5) carry head waves
///   ahead of the box, whose sides send the computation back through the
///   planes behind (reverse passes); without them these differ by 3-28%;
/// * two smooth models among the 3000 random ones whose times change most
///   when a reverse pass does not turn again where a wave runs along its
///   plane (nested reversals); without them they differ by 2.1e-3 and
///   1.6e-3.
///
/// Not every such model agrees (PORTING.md): the two others of those four
/// (`smooth` seeds 91 and 796) and a fast lid crossed by a fast dike are
/// earlier than the original by up to 9.8e-4, 1.1e-5 and 4.7e-6, also
/// with `face::TIE` zero and against Time_3d built with double grids; the
/// cause is not identified.
#[test]
fn reverse_propagation_matches_original() {
    let Some(h) = harness() else { return };
    let (slow, fast) = (0.15f32, 0.03f32);
    let layered = |n: [usize; 3], is_fast: &dyn Fn(usize, usize, usize) -> bool| {
        Array3::from_shape_fn((n[0], n[1], n[2]), |(i, j, k)| {
            f64::from(if is_fast(i, j, k) { fast } else { slow })
        })
    };
    let band = |v: usize, lo: usize| v == lo || v == lo + 1;
    let cube = |n: usize| [n, n + 1, n - 1];
    let cases = [
        (
            "fast lid",
            layered([41, 41, 25], &|_, _, k| band(k, 2)),
            [20, 20, 22],
        ),
        (
            "fast dike",
            layered([41, 31, 31], &|i, _, _| band(i, 12)),
            [30, 15, 15],
        ),
        (
            "fast channel",
            layered([41, 31, 25], &|_, j, k| band(j, 14) && band(k, 6)),
            [5, 25, 20],
        ),
        (
            "fast shell",
            layered([31, 31, 31], &|i, j, k| {
                [i, j, k].iter().any(|&v| band(v, 8) || band(v, 21))
            }),
            [15, 15, 15],
        ),
        (
            "fast lattice",
            layered([37, 37, 37], &|i, j, k| {
                [i, j, k].iter().filter(|&&v| v % 9 < 2).count() >= 2
            }),
            [3, 33, 4],
        ),
        ("smooth 579", smooth(cube(22), 579), [17, 17, 3]),
        ("smooth 78", smooth(cube(19), 78), [1, 10, 15]),
    ];
    for (name, m, node) in cases {
        let ours = podvin_lecomte_from_node(m.view(), node).unwrap();
        let c = original_from_node(&h, &m, node);
        let (d, at) = largest_difference(&ours, &c, name);
        eprintln!("{name}: {d:.2e} at {at:?}");
        assert!(d <= AGREE, "{name}: {d:e} at {at:?}");
    }
}

/// Raising the slowness of some cells can lower a time, in the original
/// as here: the scheme's stencils take the smaller slowness of the cells
/// along a face or edge and are valid only within angular windows, so a
/// local change can open a faster stencil. Every second cell of a smooth
/// model 1.8% slower lowers the time at node (4, 3, 6) from node
/// (1, 10, 1) by 0.3%.
#[test]
fn local_slowness_increase_can_lower_times() {
    let Some(h) = harness() else { return };
    let m = smooth([10, 11, 9], 0);
    let mut slower = m.clone();
    for (i, v) in slower.iter_mut().enumerate() {
        if i % 2 == 0 {
            *v *= 1.018_261_497_495_522;
        }
    }
    let (node, at) = ([1, 10, 1], [4, 3, 6]);
    let ours = |m: &Array3<f64>| f64::from(podvin_lecomte_from_node(m.view(), node).unwrap()[at]);
    let orig = |m: &Array3<f64>| original_from_node(&h, m, node)[at];
    for (who, before, after) in [
        ("ours", ours(&m), ours(&slower)),
        ("original", orig(&m), orig(&slower)),
    ] {
        eprintln!("{who}: {before} -> {after}");
        assert!(after < before * (1.0 - 2e-3), "{who}: {before} -> {after}");
    }
}
