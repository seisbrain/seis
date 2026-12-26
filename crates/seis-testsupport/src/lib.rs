//! Shared support of the tests of the program crates, used only as a
//! dev-dependency. For the golden tests: the FNV-1a digest, the rule for
//! when exact digests are asserted, gzip text fixtures and tolerance pins
//! ([`pins`]); each program keeps its own serialization order, precision,
//! tolerances and fixture locations. For the others: the on/off switches
//! ([`env`]), finding the original programs ([`oracle`]), scratch
//! directories, thread counts and peak memory ([`alloc`]).

pub mod alloc;
pub mod env;
pub mod oracle;
pub mod pins;

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use flate2::Compression;
use flate2::read::GzDecoder;

/// FNV-1a (64 bit), a fixed hash with no dependency.
#[derive(Clone, Copy, Debug)]
pub struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    /// The hash of no bytes.
    pub fn new() -> Self {
        Self::default()
    }

    /// Hash the bytes `b`.
    pub fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    /// Hash `v`'s little-endian bytes.
    pub fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    /// Hash each value's little-endian bytes.
    pub fn i64s<'a>(&mut self, v: impl IntoIterator<Item = &'a i64>) {
        for x in v {
            self.bytes(&x.to_le_bytes());
        }
    }

    /// Hash the little-endian bytes of each value's bits.
    pub fn f64s<'a>(&mut self, v: impl IntoIterator<Item = &'a f64>) {
        for x in v {
            self.u64(x.to_bits());
        }
    }

    /// The digest of everything hashed so far.
    pub fn finish(&self) -> u64 {
        self.0
    }
}

/// FNV-1a digest of `bytes` (a text's UTF-8 bytes).
pub fn fnv(bytes: impl AsRef<[u8]>) -> u64 {
    let mut h = Fnv::new();
    h.bytes(bytes.as_ref());
    h.finish()
}

/// The platform whose math library recorded the digests: linux x86-64.
/// Other math libraries (or glibc's non-FMA code path) change the last
/// bits of some results.
pub const GOLDEN_PLATFORM: bool = cfg!(all(target_os = "linux", target_arch = "x86_64"));

/// Whether exact digests are asserted: ``SEIS_GOLDEN_EXACT`` is on
/// ([`env::flag`], read first so that a bad value fails on
/// every platform) on [`GOLDEN_PLATFORM`]. Set elsewhere, it is ignored
/// with a note.
pub fn exact_golden() -> bool {
    let on = env::flag("SEIS_GOLDEN_EXACT");
    if on && !GOLDEN_PLATFORM {
        note(
            "SEIS_GOLDEN_EXACT is set, but exact digests are only checked on linux \
             x86-64: the exact check was skipped",
        );
    }
    on && GOLDEN_PLATFORM
}

/// Write `message` as a note straight to stderr (the test harness
/// captures `eprintln!` of a test that passes).
pub fn note(message: &str) {
    let line = format!("note: {message}\n");
    std::io::stderr().write_all(line.as_bytes()).unwrap();
}

/// Write `text` to `path` (creating its directory), gzip-compressed with
/// no file name and a zero modification time, so that the bytes depend on
/// the text alone.
pub fn write_gz(path: &Path, text: &str) {
    let mut gz = flate2::GzBuilder::new()
        .mtime(0)
        .write(Vec::new(), Compression::best());
    gz.write_all(text.as_bytes()).unwrap();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).unwrap();
    }
    std::fs::write(path, gz.finish().unwrap()).unwrap();
}

/// The text of the gzip fixture at `path`.
#[track_caller]
pub fn read_gz(path: &Path) -> String {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut text = String::new();
    GzDecoder::new(&bytes[..])
        .read_to_string(&mut text)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text
}

/// A fresh, empty directory under the system's temporary directory. Its
/// name has `name`, the process and a count, so that tests running at the
/// same time never share one. The test removes it.
pub fn scratch_dir(name: &str) -> PathBuf {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let k = CALLS.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("seis-{name}-{}-{k}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir); // of an earlier process
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `f` run on a rayon pool of `n` threads, but in WebAssembly on the only
/// thread there is.
pub fn on_threads<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    if cfg!(target_family = "wasm") {
        return f();
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build();
    pool.unwrap().install(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_matches_known_values() {
        // FNV-1a 64 test vectors (Fowler, Noll and Vo).
        assert_eq!(fnv(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv("a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv(b"foobar"), 0x8594_4171_f739_67e8);
        let mut h = Fnv::new();
        h.u64(1);
        h.i64s(&[-1]);
        h.f64s(&[1.5]);
        let mut bytes = 1u64.to_le_bytes().to_vec();
        bytes.extend((-1i64).to_le_bytes());
        bytes.extend(1.5f64.to_bits().to_le_bytes());
        assert_eq!(h.finish(), fnv(&bytes));
    }

    #[test]
    fn gzip_fixtures_round_trip_to_fixed_bytes() {
        let dir = scratch_dir("gzip");
        let (a, b) = (dir.join("x/a.txt.gz"), dir.join("b.txt.gz"));
        write_gz(&a, "one\ntwo\n");
        write_gz(&b, "one\ntwo\n");
        assert_eq!(read_gz(&a), "one\ntwo\n");
        assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn scratch_directories_are_fresh() {
        let (a, b) = (scratch_dir("x"), scratch_dir("x"));
        assert_ne!(a, b);
        assert_eq!(std::fs::read_dir(&a).unwrap().count(), 0);
        std::fs::remove_dir_all(&a).unwrap();
        std::fs::remove_dir_all(&b).unwrap();
    }

    #[test]
    fn work_runs_on_the_asked_threads() {
        for n in [1, 3] {
            assert_eq!(on_threads(n, rayon::current_num_threads), n);
        }
    }

    #[test]
    #[should_panic(expected = "missing.txt.gz")]
    fn missing_fixture_names_its_path() {
        read_gz(Path::new("missing.txt.gz"));
    }

    #[test]
    fn exact_golden_follows_the_switch() {
        // The switch as the test run sets it; a bad value would panic.
        let on = env::flag("SEIS_GOLDEN_EXACT");
        assert_eq!(exact_golden(), on && GOLDEN_PLATFORM);
        note("seis-testsupport: notes go to stderr");
    }
}
