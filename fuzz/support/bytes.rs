// The byte cursor of the fuzz crates, included (`include!`) by each
// crate's `fuzz_targets/common.rs` with the decoders it uses (`special.rs`,
// `special16.rs` or `small.rs`, then `vec.rs`, `array.rs` or `trace.rs`).
// Past the end it reads zeros. What each decoder returns and how many bytes it consumes decide
// what the saved corpus inputs mean: add decoders rather than change one.

pub struct Bytes<'a>(pub &'a [u8]);

impl Bytes<'_> {
    pub fn u8(&mut self) -> u8 {
        match self.0.split_first() {
            Some((&b, rest)) => {
                self.0 = rest;
                b
            }
            None => 0,
        }
    }

    pub fn below(&mut self, n: usize) -> usize {
        let v = u16::from_le_bytes([self.u8(), self.u8()]) as usize;
        v % n.max(1)
    }

    pub fn bool(&mut self) -> bool {
        self.u8() & 1 == 1
    }

    pub fn i64(&mut self) -> i64 {
        i64::from_le_bytes(std::array::from_fn(|_| self.u8()))
    }
}
