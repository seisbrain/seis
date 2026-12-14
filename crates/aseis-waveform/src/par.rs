//! Splitting one long trace across the threads of the current rayon pool.
//!
//! Only element-wise work is split, so each sample is computed exactly as
//! it is without splitting: results do not depend on the number of
//! threads.

use rayon::prelude::*;

/// Samples per piece of a split trace.
pub const CHUNK: usize = 1 << 16;

/// Whether `n` samples are split: at least two pieces, on a thread of a
/// rayon pool with more than one thread. Work running on the caller's
/// own thread is not split, so it never starts rayon's global pool.
#[must_use]
pub fn split(n: usize) -> bool {
    n >= 2 * CHUNK && rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1
}

/// Runs `f(offset, piece)` on `data` whole or, when [`split`], on pieces
/// of [`CHUNK`] samples in parallel (`offset`: the index of the piece's
/// first sample).
pub fn pieces_mut<T, F>(data: &mut [T], f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    if split(data.len()) {
        data.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(k, c)| f(k * CHUNK, c));
    } else {
        f(0, data);
    }
}

/// `src` mapped by `f` into `out` (its contents replaced), in parallel
/// when [`split`].
pub fn map_into<T, F>(src: &[T], out: &mut Vec<f64>, f: F)
where
    T: Copy + Sync,
    F: Fn(T) -> f64 + Sync + Send,
{
    if split(src.len()) {
        src.par_iter()
            .with_min_len(CHUNK)
            .map(|&x| f(x))
            .collect_into_vec(out);
    } else {
        out.clear();
        out.reserve_exact(src.len());
        out.extend(src.iter().map(|&x| f(x)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    #[test]
    fn split_only_long_traces_in_a_pool() {
        let n = 2 * CHUNK;
        assert!(!split(n), "not on a pool thread");
        assert!(pool(2).install(|| split(n) && !split(n - 1)));
        assert!(!pool(1).install(|| split(n)));
    }

    #[test]
    fn same_results_split_or_not() {
        let src: Vec<f64> = (0..2 * CHUNK + 17).map(|i| i as f64 * 0.5).collect();
        let run = || {
            let mut out = vec![1.0];
            map_into(&src, &mut out, |x| x / 3.0);
            let mut data = src.clone();
            pieces_mut(&mut data, |off, c| {
                for (j, x) in c.iter_mut().enumerate() {
                    *x += (off + j) as f64;
                }
            });
            (out, data)
        };
        let serial = run();
        assert_eq!(serial.0.len(), src.len());
        assert_eq!(serial.1[5], src[5] + 5.0);
        assert_eq!(pool(4).install(run), serial);
    }
}
