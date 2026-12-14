//! Peak heap memory of one station's grid against `station_bytes`, the
//! estimate behind `TimeGridOptions::max_memory`, for every solver and
//! mode, kept in memory or written to files as it finishes, measured with
//! a counting global allocator (one test in this binary, so no other test
//! allocates at the same time).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use aseis_nonlinloc::grid2time::{grid2time_each, station_bytes};
use aseis_nonlinloc::io::{WRITE_BUFFER, write_time_grid};
use aseis_nonlinloc::{
    GridGeometry, Layer, ModelGridType, Solver, Station, TimeGridMode, TimeGridOptions, WaveType,
    grid2time, vel2grid,
};

struct Counting;

static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to the system allocator, only counting bytes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let now = NOW.fetch_add(l.size(), Relaxed) + l.size();
        PEAK.fetch_max(now, Relaxed);
        // SAFETY: same layout as requested.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        NOW.fetch_sub(l.size(), Relaxed);
        // SAFETY: `p` was allocated by `alloc` with `l`.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

#[test]
fn station_bytes_bounds_the_peak() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let layers = [
        Layer::constant(-1.0, 5.0, 3.0),
        Layer::constant(4.0, 6.0, 3.5),
    ];
    let dir = std::env::temp_dir().join(format!("aseis-nll-memory-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (mode, shape, src) in [
        (TimeGridMode::Grid3D, [61, 57, 41], [14.6, 13.2, 3.1]),
        (TimeGridMode::Grid3D, [9, 7, 8], [1.6, 1.2, 0.4]),
        (TimeGridMode::Grid3D, [121, 101, 41], [0.0, 0.0, 0.0]),
        (TimeGridMode::Grid2D, [2, 801, 201], [0.0, 0.0, 1.3]),
        (TimeGridMode::Grid2D, [2, 9, 8], [0.0, 0.0, 0.3]),
    ] {
        let g = GridGeometry::new(shape, [0.0, 0.0, -1.0], [0.5; 3]).unwrap();
        let m = vel2grid(&layers, &g, WaveType::P, ModelGridType::SlowLen).unwrap();
        let sta = [Station {
            label: "S".into(),
            x: src[0],
            y: src[1],
            z: src[2],
        }];
        let grid_shape = match mode {
            TimeGridMode::Grid2D => [1, shape[1], shape[2]],
            TimeGridMode::Grid3D => shape,
        };
        for solver in [Solver::PodvinLecomte, Solver::FastMarching] {
            let opts = TimeGridOptions {
                mode,
                solver,
                ..Default::default()
            };
            let (peak, out) = pool.install(|| {
                let base = NOW.load(Relaxed);
                PEAK.store(base, Relaxed);
                let out = grid2time(m.view(), &g, "P", &sta, &opts).unwrap();
                (PEAK.load(Relaxed) - base, out)
            });
            assert!(out[0].is_ok());
            drop(out);
            let est = station_bytes(grid_shape, solver);
            eprintln!(
                "{mode:?} {shape:?} {}: peak {peak} B, station_bytes {est} B ({:.2})",
                solver.name(),
                peak as f64 / est as f64
            );
            // the estimate plus small fixed allocations (labels, the
            // result vector, the thread's buffers)
            assert!(
                peak <= est + 4096,
                "{mode:?} {shape:?} {}: peak {peak} > {est}",
                solver.name()
            );
            // written as it finishes (Grid2Time's files): the grid is
            // streamed through the write buffer
            let root = dir.join(format!("g{}", solver.name()));
            let peak = pool.install(|| {
                let base = NOW.load(Relaxed);
                PEAK.store(base, Relaxed);
                let out = grid2time_each(m.view(), &g, "P", &sta, &opts, |_, r| {
                    write_time_grid(&root, &r?, "TRANSFORM  NONE")
                })
                .unwrap();
                assert!(out[0].is_ok());
                drop(out);
                PEAK.load(Relaxed) - base
            });
            eprintln!("  written: peak {peak} B");
            assert!(
                peak <= est + 4096 + WRITE_BUFFER,
                "{mode:?} {shape:?} {} written: peak {peak} > {est}",
                solver.name()
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
