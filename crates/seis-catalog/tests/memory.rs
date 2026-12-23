//! Peak heap memory of `fault_planes`, measured with a counting global
//! allocator (one test in this binary, so no other test allocates at the same
//! time).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use seis_catalog::faults::{Params, fault_planes};
use seis_catalog::planes::Events;
use seis_core::rng::Rng;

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

/// The memory grows with the number of events, whatever `min_events` is: a
/// table of the distances to this many would take 4 MB here.
#[test]
fn memory_does_not_grow_with_min_events() {
    const N: usize = 1000;
    let mut rng = Rng::new(1);
    let mut column = |size: f64| -> Vec<f64> { (0..N).map(|_| size * rng.uniform()).collect() };
    let (latitude, longitude, zeros) = (column(0.01), column(0.01), column(0.0));
    let events = Events {
        time: &zeros,
        latitude: &latitude,
        longitude: &longitude,
        depth: &zeros,
        major_error: &zeros,
        minor_error: &zeros,
        error_azimuth: &zeros,
        depth_error: &zeros,
    };
    let params = Params {
        max_neighbors: N,
        min_events: N / 2,
        n_trials: 3,
        ..Params::default()
    };
    let before = NOW.load(Relaxed);
    PEAK.store(before, Relaxed);
    let planes = fault_planes(&events, &params).unwrap();
    let peak = PEAK.load(Relaxed) - before;
    assert_eq!(planes.strike.len(), 1);
    assert!(peak < 1000 * N, "{peak} bytes for {N} events");
}
