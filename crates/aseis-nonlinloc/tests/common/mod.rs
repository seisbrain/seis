//! Shared helpers of the differential tests against the original NonLinLoc
//! programs in `$ASEIS_BIN_DIR`. Tests skip (pass trivially, printing the
//! reason) when the binaries are missing, unless `ASEIS_REQUIRE_REFERENCE=1`
//! makes that a failure.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use aseis_nonlinloc::Layer;

/// True if a value of `ASEIS_REQUIRE_REFERENCE` requires the reference:
/// any value except unset, empty or "0".
pub fn required(value: Option<&str>) -> bool {
    !matches!(value, None | Some("") | Some("0"))
}

/// True if the environment variable `name` is on: set, and not empty or
/// "0" (the rule of [`required`]).
pub fn flag(name: &str) -> bool {
    required(std::env::var(name).ok().as_deref())
}

/// True when re-recording measured tolerances (`ACC_MEASURE` on): tests
/// print their values instead of asserting them.
pub fn measuring() -> bool {
    flag("ACC_MEASURE")
}

/// Skip with `reason`, or fail if the reference is required (see
/// [`required`]).
pub fn skip<T>(reason: &str) -> Option<T> {
    if flag("ASEIS_REQUIRE_REFERENCE") {
        panic!("reference required but missing: {reason}");
    }
    eprintln!("skipping: {reason}");
    None
}

/// Directory holding `Vel2Grid`, `Grid2Time` and `NLLoc`, if configured.
pub fn bin_dir() -> Option<PathBuf> {
    let Some(dir) = std::env::var_os("ASEIS_BIN_DIR") else {
        return skip("ASEIS_BIN_DIR is unset");
    };
    let dir = PathBuf::from(dir);
    if dir.join("NLLoc").exists() {
        Some(dir)
    } else {
        skip("ASEIS_BIN_DIR has no NLLoc")
    }
}

/// Fresh scratch directory with `model`, `time` and `loc` subdirectories.
pub fn workdir(name: &str) -> PathBuf {
    // unique per call: tests run in parallel threads of one process, and
    // two of them may use the same case name
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("aseis-nll-{name}-{}-{k}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for sub in ["model", "time", "loc"] {
        std::fs::create_dir_all(dir.join(sub)).unwrap();
    }
    dir
}

/// Run `program control` in `dir`, panicking with its output on failure.
pub fn run(bin: &Path, program: &str, dir: &Path, control: &str) {
    let out = Command::new(bin.join(program))
        .arg(control)
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{program} failed: {}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A station for control files: label, lat, lon, depth and elevation (km).
#[derive(Clone, Debug)]
pub struct Sta {
    pub label: &'static str,
    pub lat: f64,
    pub lon: f64,
    pub depth: f64,
    pub elev: f64,
}

/// Generic control-file parts.
pub struct Control {
    pub trans: String,
    pub vggrid: String,
    pub layers: Vec<Layer>,
    pub gtmode: String,
    pub stations: Vec<Sta>,
    pub loc: Vec<String>,
}

impl Control {
    pub fn text(&self, phase: &str) -> String {
        let mut s = String::new();
        s += "CONTROL 1 54321\n";
        s += &format!("TRANS {}\n", self.trans);
        s += "VGOUT ./model/layer\nVGTYPE P\nVGTYPE S\n";
        s += &format!("VGGRID {}\n", self.vggrid);
        for l in &self.layers {
            s += &format!(
                "LAYER {} {} {} {} {} {} {}\n",
                l.depth, l.vp, l.vp_grad, l.vs, l.vs_grad, l.density, l.density_grad
            );
        }
        s += &format!("GTFILES ./model/layer ./time/layer {phase}\n");
        s += &format!("GTMODE {}\n", self.gtmode);
        for st in &self.stations {
            s += &format!(
                "GTSRCE {} LATLON {:.6} {:.6} {:.4} {:.4}\n",
                st.label, st.lat, st.lon, st.depth, st.elev
            );
        }
        s += "GT_PLFD 1.0e-3 0\n";
        for l in &self.loc {
            s += l;
            s += "\n";
        }
        s
    }

    /// Write `nll_P.in` and `nll_S.in` and run Vel2Grid and Grid2Time.
    pub fn run_grids(&self, bin: &Path, dir: &Path) {
        for ph in ["P", "S"] {
            std::fs::write(dir.join(format!("nll_{ph}.in")), self.text(ph)).unwrap();
        }
        run(bin, "Vel2Grid", dir, "nll_P.in");
        run(bin, "Grid2Time", dir, "nll_P.in");
        run(bin, "Grid2Time", dir, "nll_S.in");
    }
}

/// Model with a gradient layer and a velocity jump.
/// A layer from the 7 values of a `LAYER` statement.
fn layer([depth, vp, vp_grad, vs, vs_grad, density, density_grad]: [f64; 7]) -> Layer {
    Layer {
        depth,
        vp,
        vp_grad,
        vs,
        vs_grad,
        density,
        density_grad,
    }
}

pub fn layers() -> Vec<Layer> {
    vec![
        layer([-2.0, 4.5, 0.0, 2.6, 0.0, 2.7, 0.0]),
        layer([1.0, 5.0, 0.04, 2.9, 0.02, 2.7, 0.0]),
        layer([12.0, 6.4, 0.0, 3.7, 0.0, 2.8, 0.0]),
        layer([25.0, 7.8, 0.0, 4.4, 0.0, 3.2, 0.0]),
    ]
}

pub fn stations() -> Vec<Sta> {
    vec![
        Sta {
            label: "STA1",
            lat: 35.10,
            lon: -118.10,
            depth: 0.0,
            elev: 0.5,
        },
        Sta {
            label: "STA2",
            lat: 34.90,
            lon: -117.95,
            depth: 0.0,
            elev: 0.2,
        },
        Sta {
            label: "STA3",
            lat: 35.05,
            lon: -117.85,
            depth: 0.0,
            elev: 0.0,
        },
        Sta {
            label: "STA4",
            lat: 34.95,
            lon: -118.15,
            depth: 0.0,
            elev: 1.0,
        },
        Sta {
            label: "STA5",
            lat: 35.15,
            lon: -117.90,
            depth: 0.0,
            elev: 0.3,
        },
        Sta {
            label: "STA6",
            lat: 35.00,
            lon: -118.02,
            depth: 0.0,
            elev: 0.1,
        },
    ]
}

/// Model with a low-velocity zone under a fast lid: rays from a source in
/// or below the zone turn back (head waves along the lid), which needs the
/// reverse propagation of the eikonal solvers.
pub fn layers_lvz() -> Vec<Layer> {
    vec![
        layer([-2.0, 4.5, 0.0, 2.6, 0.0, 2.7, 0.0]),
        layer([2.0, 6.5, 0.0, 3.8, 0.0, 2.8, 0.0]),
        layer([5.0, 4.0, 0.0, 2.3, 0.0, 2.6, 0.0]),
        layer([9.0, 6.8, 0.0, 3.9, 0.0, 2.9, 0.0]),
    ]
}

/// Stations for the low-velocity-zone model: two at the surface and two
/// boreholes, one in the zone and one below it.
pub fn stations_lvz() -> Vec<Sta> {
    let mut s = stations()[..2].to_vec();
    s.push(Sta {
        label: "BH1",
        lat: 35.02,
        lon: -118.03,
        depth: 7.0,
        elev: 0.0,
    });
    s.push(Sta {
        label: "BH2",
        lat: 34.97,
        lon: -117.97,
        depth: 10.5,
        elev: 0.0,
    });
    s
}

/// Largest `|a - b| / (1 + |b|)` and the number of nodes above `loose`;
/// panics on any non-finite value or length mismatch.
pub fn rel_diff(
    a: impl Iterator<Item = f64>,
    b: impl Iterator<Item = f64>,
    loose: f64,
) -> (f64, usize, usize) {
    let (mut max, mut n_loose, mut n) = (0.0f64, 0usize, 0usize);
    let mut b = b;
    for x in a {
        let y = b.next().expect("equal lengths");
        assert!(x.is_finite() && y.is_finite(), "non-finite time {x} vs {y}");
        let r = (x - y).abs() / (1.0 + y.abs());
        max = max.max(r);
        n_loose += usize::from(r > loose);
        n += 1;
    }
    assert!(b.next().is_none(), "equal lengths");
    (max, n_loose, n)
}
