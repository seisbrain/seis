// `ndarray::Array1` generators, included after `bytes.rs` and `special.rs`.

impl Bytes<'_> {
    pub fn floats(&mut self, n: usize, lo: f64, hi: f64) -> ndarray::Array1<f64> {
        (0..n).map(|_| self.f64(lo, hi)).collect()
    }

    pub fn ints(&mut self, n: usize, lo: i64, hi: i64) -> ndarray::Array1<i64> {
        (0..n)
            .map(|_| lo + self.below((hi - lo + 1) as usize) as i64)
            .collect()
    }
}
