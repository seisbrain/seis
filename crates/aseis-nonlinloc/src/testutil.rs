//! Golden results of the unit tests.
//!
//! Each case is checked three ways (PORTING.md, "Golden values"):
//!
//! - one thread gives the same as several, bit for bit (by each test,
//!   always);
//! - every value pinned, from a gzip fixture `tests/data/golden/<case>.txt.gz`
//!   (always): integer columns exactly, float columns value by value within
//!   the case's tolerance (NaN matching NaN, infinities matching
//!   themselves), every column's length exactly;
//! - an exact digest of every value's bits, asserted only when
//!   `ASEIS_GOLDEN_EXACT` is on, on the platform that recorded it
//!   ([`GOLDEN_PLATFORM`], glibc on x86-64 Linux); otherwise a digest that
//!   differs is printed as a note. Bits that pass through the math library
//!   (`exp`, `ln`, `atan2`, `hypot`, `sin`, `cos`) may differ in the last
//!   place without any regression: on another platform, and on the same
//!   machine with another of glibc's implementations (e.g. without FMA,
//!   `GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA`).
//!
//! A change meant to keep the results bit for bit (an optimization, a
//! refactoring) is proven to keep them only by a run with
//! `ASEIS_GOLDEN_EXACT=1` on x86-64 Linux. A change meant to alter results
//! rewrites the fixtures with `ASEIS_GOLDEN_PRINT` on (the tests then
//! write instead of checking), stating why the results moved. An
//! environment flag is on when it is set and neither empty nor "0".
//!
//! Fixtures are text, one line per column, floats as shortest round-trip
//! decimals (of `f32` when every value of the column is one, as the grids'
//! times are), gzip-compressed with a zero modification time so the same
//! results give the same bytes.

use std::fmt::Write as _;
use std::io::{Read as _, Write as _};
use std::path::PathBuf;

use flate2::Compression;
use flate2::read::GzDecoder;

/// The platform whose math library recorded the digests.
pub(crate) const GOLDEN_PLATFORM: bool = cfg!(all(target_os = "linux", target_arch = "x86_64"));

/// True when the environment variable `name` is set and neither empty nor
/// "0".
fn flag(name: &str) -> bool {
    !matches!(
        std::env::var(name).ok().as_deref(),
        None | Some("") | Some("0")
    )
}

/// True when the golden values are written instead of checked.
fn printing() -> bool {
    flag("ASEIS_GOLDEN_PRINT")
}

/// True when digests are asserted (`ASEIS_GOLDEN_EXACT` on, on
/// [`GOLDEN_PLATFORM`]).
fn exact() -> bool {
    GOLDEN_PLATFORM && flag("ASEIS_GOLDEN_EXACT")
}

/// FNV-1a, a fixed hash with no dependency.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// FNV-1a digest of a text, as an integer column value.
pub(crate) fn text_digest(text: &str) -> i64 {
    let mut h = Fnv::new();
    h.bytes(text.as_bytes());
    h.0 as i64
}

/// Whether every value of `column` is an `f32` (NaN and infinities
/// included), so that it is written as one.
fn all_f32(column: &[f64]) -> bool {
    column
        .iter()
        .all(|&x| x.is_nan() || f64::from(x as f32) == x)
}

/// The results of one golden case: named integer and float columns.
#[derive(Default)]
pub(crate) struct Golden {
    ints: Vec<(String, Vec<i64>)>,
    floats: Vec<(String, Vec<f64>)>,
}

impl Golden {
    /// Add an integer column, pinned exactly.
    pub(crate) fn int(&mut self, name: &str, values: impl IntoIterator<Item = i64>) {
        self.ints
            .push((name.to_string(), values.into_iter().collect()));
    }

    /// Add a float column, pinned within the case's tolerance.
    pub(crate) fn float(&mut self, name: &str, values: impl IntoIterator<Item = f64>) {
        self.floats
            .push((name.to_string(), values.into_iter().collect()));
    }

    /// The float column `name`, to change in tests of the pins.
    pub(crate) fn column_mut(&mut self, name: &str) -> &mut Vec<f64> {
        &mut self
            .floats
            .iter_mut()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no column {name}"))
            .1
    }

    /// Digest of every value's bits, in order.
    fn digest(&self) -> u64 {
        let mut h = Fnv::new();
        for (name, v) in &self.ints {
            h.bytes(name.as_bytes());
            h.bytes(&(v.len() as u64).to_le_bytes());
            v.iter().for_each(|x| h.bytes(&x.to_le_bytes()));
        }
        for (name, v) in &self.floats {
            h.bytes(name.as_bytes());
            h.bytes(&(v.len() as u64).to_le_bytes());
            v.iter().for_each(|x| h.bytes(&x.to_bits().to_le_bytes()));
        }
        h.0
    }

    /// The fixture text (floats as shortest round-trip decimals).
    fn text(&self, case: &str) -> String {
        let join = |v: Vec<String>| v.join(" ");
        let mut t = format!(
            "# Golden pins of {case} (crate::testutil), written by ASEIS_GOLDEN_PRINT=1.\n"
        );
        writeln!(t, "digest {:#018x}", self.digest()).unwrap();
        for (name, v) in &self.ints {
            writeln!(
                t,
                "int {name} {}",
                join(v.iter().map(i64::to_string).collect())
            )
            .unwrap();
        }
        for (name, v) in &self.floats {
            let values: Vec<String> = if all_f32(v) {
                v.iter().map(|&x| format!("{:?}", x as f32)).collect()
            } else {
                v.iter().map(|x| format!("{x:?}")).collect()
            };
            let kind = if all_f32(v) { "f32" } else { "f64" };
            writeln!(t, "{kind} {name} {}", join(values)).unwrap();
        }
        t
    }

    /// The mismatches of these results against the fixture text `want`,
    /// as messages (none: they match), floats within `tol(want)` (NaN
    /// matching NaN). The digest line is not compared here.
    fn mismatches(
        &self,
        case: &str,
        want: &str,
        tol: &dyn Fn(f64) -> f64,
        prefix: bool,
    ) -> Vec<String> {
        let got = self.text(case);
        let lines = |t: &str| -> Vec<String> {
            t.lines()
                .filter(|l| !l.starts_with('#') && !l.starts_with("digest"))
                .map(str::to_string)
                .collect()
        };
        let (got, mut want) = (lines(&got), lines(want));
        if prefix {
            want.truncate(got.len());
        }
        if got.len() != want.len() {
            return vec![format!(
                "{} pinned lines, fixture {}",
                got.len(),
                want.len()
            )];
        }
        let close =
            |g: f64, w: f64| g == w || (g.is_nan() && w.is_nan()) || (g - w).abs() <= tol(w);
        let parse = |x: &str| x.parse::<f64>().unwrap();
        let mut bad = Vec::new();
        for (g, w) in got.iter().zip(&want) {
            let (gk, wk): (Vec<&str>, Vec<&str>) = (
                g.split_whitespace().collect(),
                w.split_whitespace().collect(),
            );
            if gk.len() != wk.len() || gk[1] != wk[1] {
                bad.push(format!(
                    "{} {}: {} values, fixture {} {}: {}",
                    gk[0],
                    gk[1],
                    gk.len() - 2,
                    wk[0],
                    wk[1],
                    wk.len() - 2
                ));
                continue;
            }
            let float = gk[0] != "int";
            let differ: Vec<usize> = (2..gk.len())
                .filter(|&k| {
                    if float {
                        !close(parse(gk[k]), parse(wk[k]))
                    } else {
                        gk[k] != wk[k]
                    }
                })
                .collect();
            if let Some(&k) = differ.first() {
                bad.push(format!(
                    "{} {}: {} value(s) differ, first [{}]: {} != {}",
                    gk[0],
                    gk[1],
                    differ.len(),
                    k - 2,
                    gk[k],
                    wk[k]
                ));
            }
        }
        bad
    }

    /// Check these results of `case` against its fixture: the tolerance
    /// pins always (floats within `tol(pinned value)`), the digest when
    /// [`exact`] (else a differing digest is printed as a note). With
    /// `ASEIS_GOLDEN_PRINT` on, write the fixture instead.
    #[track_caller]
    pub(crate) fn check(&self, case: &str, tol: &dyn Fn(f64) -> f64) {
        let path = fixture(case);
        if printing() {
            write_gz(&path, &self.text(case));
            eprintln!("{case}: wrote {}", path.display());
            return;
        }
        let want = read_gz(&path);
        let bad = self.mismatches(case, &want, tol, false);
        assert!(bad.is_empty(), "{case}: pins differ: {bad:#?}");
        let pinned = want
            .lines()
            .find_map(|l| l.strip_prefix("digest "))
            .and_then(|d| u64::from_str_radix(d.trim_start_matches("0x"), 16).ok())
            .unwrap_or_else(|| panic!("{case}: no digest in {}", path.display()));
        let digest = self.digest();
        if exact() {
            assert_eq!(
                digest, pinned,
                "{case}: digest {digest:#x}, golden {pinned:#x}"
            );
        } else if digest != pinned {
            eprintln!(
                "note: {case}: digest {digest:#x}, golden {pinned:#x}: the results moved \
                 within the pinned tolerances (not asserted: ASEIS_GOLDEN_EXACT is off or \
                 this is not the golden platform)"
            );
        }
    }

    /// Whether the pins of `case` catch these results, which hold the
    /// first columns of the case (for tests of the pins themselves).
    pub(crate) fn caught_prefix(&self, case: &str, tol: &dyn Fn(f64) -> f64) -> bool {
        let want = read_gz(&fixture(case));
        !self.mismatches(case, &want, tol, true).is_empty()
    }
}

/// The rows that the former sampled pins checked one by one: 256 fixed
/// pseudo-random rows of a column longer than that (`Rng::for_stream(SEED,
/// 0)`), in increasing order. Kept to show that changes these rows would
/// have missed are caught now.
pub(crate) fn formerly_sampled(n: usize) -> Vec<usize> {
    const SAMPLE: usize = 256;
    const SEED: u64 = 0x6e11_0c00;
    if n <= SAMPLE {
        return (0..n).collect();
    }
    let mut rng = aseis_core::rng::Rng::for_stream(SEED, 0);
    let mut taken = vec![false; n];
    let mut rows = Vec::with_capacity(SAMPLE);
    while rows.len() < SAMPLE {
        let k = rng.below(n);
        if !taken[k] {
            taken[k] = true;
            rows.push(k);
        }
    }
    rows.sort_unstable();
    rows
}

/// Change two values of `v` that the former sampling skipped
/// ([`formerly_sampled`]), the first nonzero ones after the middle, by
/// +1e-6 and -1e-6 relative.
pub(crate) fn nudge_two_unsampled(v: &mut [f64]) {
    let sampled = formerly_sampled(v.len());
    let mut rows = (v.len() / 2..v.len())
        .filter(|k| sampled.binary_search(k).is_err() && v[*k].is_finite() && v[*k] != 0.0);
    let (a, b) = (rows.next().unwrap(), rows.next().unwrap());
    v[a] *= 1.0 + 1e-6;
    v[b] *= 1.0 - 1e-6;
}

/// Swap two pairs of neighbouring values of `v` that the former sampling
/// skipped, `(a, a + 1)` and `(c, c + 1)` with `v[a] - v[a + 1] ==
/// v[c + 1] - v[c] != 0`, so that the plain sum and the index-weighted sum
/// `sum(k * v[k])` stay the same, bit for bit; false if there are no such
/// pairs.
pub(crate) fn cancelling_double_swap(v: &mut [f64]) -> bool {
    let sampled = formerly_sampled(v.len());
    let free =
        |k: usize| sampled.binary_search(&k).is_err() && sampled.binary_search(&(k + 1)).is_err();
    let mut by_diff = std::collections::HashMap::new();
    for a in 0..v.len().saturating_sub(1) {
        let d = v[a] - v[a + 1];
        if d == 0.0 || !d.is_finite() || !free(a) {
            continue;
        }
        if let Some(&c) = by_diff.get(&(-d).to_bits()) {
            let c: usize = c;
            if c + 1 < a {
                let linear =
                    |v: &[f64]| -> f64 { v.iter().enumerate().map(|(k, x)| k as f64 * x).sum() };
                let (plain, lin) = (v.iter().sum::<f64>(), linear(v));
                v.swap(a, a + 1);
                v.swap(c, c + 1);
                assert_eq!((v.iter().sum::<f64>(), linear(v)), (plain, lin));
                return true;
            }
        }
        by_diff.entry(d.to_bits()).or_insert(a);
    }
    false
}

/// Write `text` gzip-compressed with a zero modification time and no file
/// name, so the bytes depend on the text alone.
fn write_gz(path: &std::path::Path, text: &str) {
    let mut gz = flate2::GzBuilder::new()
        .mtime(0)
        .write(Vec::new(), Compression::best());
    gz.write_all(text.as_bytes()).unwrap();
    std::fs::write(path, gz.finish().unwrap()).unwrap();
}

/// The text of a gzip fixture.
#[track_caller]
fn read_gz(path: &std::path::Path) -> String {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut text = String::new();
    GzDecoder::new(&bytes[..])
        .read_to_string(&mut text)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text
}

/// The fixture file of `case`.
fn fixture(case: &str) -> PathBuf {
    let name: String = case
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/golden")
        .join(format!("{name}.txt.gz"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixtures_round_trip() {
        let mut g = Golden::default();
        g.int("i", [1, -2]);
        g.float("t", [0.1f32, f32::NAN, f32::INFINITY].map(f64::from));
        g.float("x", [0.1, -1e-300, f64::NEG_INFINITY]);
        let text = g.text("round trip");
        assert!(text.contains("\nf32 t 0.1 NaN inf\n"), "{text}");
        assert!(text.contains("\nf64 x 0.1 -1e-300 -inf\n"), "{text}");
        let dir = std::env::temp_dir().join(format!("aseis-golden-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("g.txt.gz");
        write_gz(&path, &text);
        let first = std::fs::read(&path).unwrap();
        write_gz(&path, &text);
        assert_eq!(std::fs::read(&path).unwrap(), first, "reproducible bytes");
        assert_eq!(read_gz(&path), text);
        std::fs::remove_dir_all(&dir).unwrap();
        // exact matches, NaN and infinities included, and nothing else
        let none = |_: f64| 0.0;
        assert!(g.mismatches("round trip", &text, &none, false).is_empty());
        g.column_mut("x")[0] = 0.1 + 1e-12;
        assert_eq!(g.mismatches("round trip", &text, &none, false).len(), 1);
        assert!(
            g.mismatches("round trip", &text, &|_| 1e-9, false)
                .is_empty()
        );
        let rows = formerly_sampled(10_000);
        assert_eq!(rows.len(), 256);
        assert!(rows.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(formerly_sampled(5), vec![0, 1, 2, 3, 4]);
    }
}
