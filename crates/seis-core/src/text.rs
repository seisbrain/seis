//! Text files: one rule for decoding and line endings in every reader, and
//! atomic writes for every writer.
//!
//! * Reading: [`decode`] turns a file's bytes into text: UTF-8, invalid
//!   sequences replaced by U+FFFD (as Fortran's byte-oriented reading
//!   passes them through), a leading byte order mark dropped, and every
//!   line ending (`\n`, `\r\n` and a lone `\r`, the classic Mac OS ending)
//!   made `\n`. The locale's encoding is never used, so a file reads the
//!   same on every platform. [`read_text`] reads and decodes a file.
//! * Lines: [`lines`] splits text at the same three endings, for text that
//!   did not come through [`decode`] (`str::lines` keeps a lone `\r`).
//!   [`fixed`] reads the columns and numbers of fixed-column lines.
//! * Writing: writers produce `\n` endings and [`replace_file`] puts the
//!   bytes in place as they are (no translation to the platform's ending):
//!   it writes a temporary file next to the target and renames it over the
//!   target, so readers see the old file or the new one, never a partial
//!   one, and memory maps of the old file stay valid.

use std::borrow::Cow;
use std::io::Write;
use std::path::{Path, PathBuf};

pub mod fixed;

/// The UTF-8 byte order mark, dropped at the start of a file.
pub const BOM: &[u8] = b"\xEF\xBB\xBF";

/// Size (bytes) of the buffer that [`write_temporary`] writes through.
pub const WRITE_BUFFER: usize = 64 << 10;

/// The text of a file's `bytes`: UTF-8 with invalid sequences replaced by
/// U+FFFD, a leading byte order mark dropped, and `\r\n` and lone `\r`
/// line endings made `\n`. Borrowed when nothing changes.
pub fn decode(bytes: &[u8]) -> Cow<'_, str> {
    let bytes = bytes.strip_prefix(BOM).unwrap_or(bytes);
    match String::from_utf8_lossy(bytes) {
        Cow::Borrowed(text) => normalize_newlines(text),
        Cow::Owned(text) => match normalize_newlines(&text) {
            Cow::Borrowed(_) => Cow::Owned(text),
            Cow::Owned(normalized) => Cow::Owned(normalized),
        },
    }
}

/// `text` with every `\r\n` and lone `\r` made `\n` (borrowed when it has
/// no `\r`).
pub fn normalize_newlines(text: &str) -> Cow<'_, str> {
    if !text.contains('\r') {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find('\r') {
        out.push_str(&rest[..i]);
        out.push('\n');
        rest = &rest[i + 1..];
        rest = rest.strip_prefix('\n').unwrap_or(rest);
    }
    out.push_str(rest);
    Cow::Owned(out)
}

/// The lines of `text`, without their endings: like `str::lines`, but a
/// lone `\r` ends a line too. A final line ending does not start an empty
/// last line.
pub fn lines(text: &str) -> Lines<'_> {
    Lines { rest: text }
}

/// The iterator of [`lines`].
#[derive(Clone, Debug)]
pub struct Lines<'a> {
    rest: &'a str,
}

impl<'a> Iterator for Lines<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        if self.rest.is_empty() {
            return None;
        }
        let Some(i) = self.rest.find(['\n', '\r']) else {
            return Some(std::mem::take(&mut self.rest));
        };
        let line = &self.rest[..i];
        let skip = if self.rest[i..].starts_with("\r\n") {
            2
        } else {
            1
        };
        self.rest = &self.rest[i + skip..];
        Some(line)
    }
}

/// Read the file `path` and [`decode`] it.
pub fn read_text(path: &Path) -> std::io::Result<String> {
    Ok(decode(&std::fs::read(path)?).into_owned())
}

/// Write `bytes` to `path` as they are, atomically: a temporary file next
/// to `path` is written and renamed over it ([`replace_file_with`]).
pub fn replace_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    replace_file_with(path, |w| w.write_all(bytes))
}

/// [`replace_file`] with the contents written by `write` through a
/// [`WRITE_BUFFER`]-byte buffer. On an error nothing is left behind and
/// the old file, if any, is unchanged. `std::fs::rename` falls back to
/// POSIX semantics on Windows, so a file that is open or memory-mapped
/// elsewhere is replaced too (NTFS, Windows 10 1607 or later).
pub fn replace_file_with(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let tmp = write_temporary(path, write)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Rename the file `from` over `to` ([`replace_file_with`]'s last step),
/// removing `from` if the rename fails.
pub fn rename_over(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::rename(from, to).inspect_err(|_| {
        let _ = std::fs::remove_file(from);
    })
}

/// A name next to `path`, unique in this process: `<name>.<tag><pid>-<k>`.
pub fn temporary_name(path: &Path, tag: &str) -> PathBuf {
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{tag}{}-{k}", std::process::id()));
    path.with_file_name(name)
}

/// A new file next to `path` ([`temporary_name`]), created exclusively:
/// a name that exists already (left by another process, say) is skipped,
/// never truncated.
fn create_temporary(path: &Path) -> std::io::Result<(PathBuf, std::fs::File)> {
    loop {
        let tmp = temporary_name(path, "tmp");
        match std::fs::File::create_new(&tmp) {
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            file => return file.map(|f| (tmp, f)),
        }
    }
}

/// Write a new file next to `path` through a [`WRITE_BUFFER`]-byte buffer
/// and return its name; nothing is left behind on an error.
pub fn write_temporary(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> std::io::Result<PathBuf> {
    let (tmp, file) = create_temporary(path)?;
    let mut w = std::io::BufWriter::with_capacity(WRITE_BUFFER, file);
    let out = write(&mut w).and_then(|()| {
        w.into_inner()
            .map(drop)
            .map_err(std::io::IntoInnerError::into_error)
    });
    match out {
        Ok(()) => Ok(tmp),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn tmp(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("seis-core-text-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn decode_drops_the_bom_and_replaces_invalid_bytes() {
        assert!(matches!(decode(b"a b\nc"), Cow::Borrowed("a b\nc")));
        assert!(matches!(decode(b"\xEF\xBB\xBFab"), Cow::Borrowed("ab")));
        // only one leading mark is dropped; one elsewhere is text
        assert_eq!(decode(b"\xEF\xBB\xBF\xEF\xBB\xBFa"), "\u{feff}a");
        assert_eq!(decode(b"a\xEF\xBB\xBF"), "a\u{feff}");
        assert_eq!(decode(b"a\xffb\r\nc"), "a\u{fffd}b\nc");
        assert_eq!(decode(b"\xe9t\xe9"), "\u{fffd}t\u{fffd}");
        assert_eq!(decode(b"caf\xc3\xa9"), "caf\u{e9}");
        assert!(matches!(decode(b"x\xff"), Cow::Owned(s) if s == "x\u{fffd}"));
        assert_eq!(decode(b""), "");
    }

    #[test]
    fn line_endings_are_normalized() {
        assert_eq!(decode(b"a\r\nb\rc\nd\r"), "a\nb\nc\nd\n");
        assert_eq!(decode(b"\r\r\n\n\r"), "\n\n\n\n");
        assert_eq!(normalize_newlines("a\r\n\r\nb"), "a\n\nb");
        assert!(matches!(normalize_newlines("a\nb"), Cow::Borrowed("a\nb")));
    }

    #[test]
    fn lines_split_at_every_ending() {
        fn split(t: &str) -> Vec<&str> {
            lines(t).collect()
        }
        assert_eq!(split("a\nb\r\nc\rd"), ["a", "b", "c", "d"]);
        assert_eq!(split("a\n"), ["a"]);
        assert_eq!(split("a\r"), ["a"]);
        assert_eq!(split("a\r\n"), ["a"]);
        assert_eq!(split("\n\n"), ["", ""]);
        assert_eq!(split("\r\r\n"), ["", ""]);
        assert_eq!(split("\n\r"), ["", ""]);
        assert!(split("").is_empty());
        assert_eq!(split("one"), ["one"]);
        // str::lines agrees where there is no lone \r
        let t = "x\r\ny\n\nz";
        assert_eq!(split(t), t.lines().collect::<Vec<_>>());
        let it = lines("q\nr");
        assert_eq!(it.clone().count(), 2);
        assert!(format!("{it:?}").contains("rest"));
    }

    #[test]
    fn files_read_and_replace() {
        let dir = tmp("files");
        let path = dir.join("a.txt");
        replace_file(&path, b"one\r\ntwo\r").unwrap();
        // written as given, read through decode
        assert_eq!(std::fs::read(&path).unwrap(), b"one\r\ntwo\r");
        assert_eq!(read_text(&path).unwrap(), "one\ntwo\n");
        replace_file(&path, b"new\n").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new\n");
        assert!(read_text(&dir.join("missing")).is_err());
        // failures leave the old file and no temporary
        assert!(replace_file(&dir.join("no/such/dir/x"), b"1").is_err());
        assert!(replace_file(&dir, b"1").is_err());
        assert!(replace_file_with(&path, |_| Err(std::io::Error::other("disk full"))).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"new\n");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        // rename_over replaces, or removes the source on failure
        let t = write_temporary(&path, |w| w.write_all(b"moved")).unwrap();
        rename_over(&t, &path).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"moved");
        let t = write_temporary(&path, |w| w.write_all(b"x")).unwrap();
        assert!(rename_over(&t, &dir).is_err());
        assert!(!t.exists());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        // temporary names are unique and next to the target
        let (n1, n2) = (temporary_name(&path, "tmp"), temporary_name(&path, "tmp"));
        assert_ne!(n1, n2);
        assert_eq!(n1.parent(), path.parent());
        assert!(
            temporary_name(Path::new(".."), "t")
                .to_string_lossy()
                .contains(".t")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn existing_temporary_names_are_skipped() {
        let dir = tmp("taken");
        let path = dir.join("b.txt");
        // take the next names (other tests may use some of them meanwhile)
        let next = temporary_name(&path, "tmp");
        let stem = next
            .to_string_lossy()
            .rsplit_once('-')
            .unwrap()
            .0
            .to_owned();
        let k: usize = next
            .to_string_lossy()
            .rsplit_once('-')
            .unwrap()
            .1
            .parse()
            .unwrap();
        let taken: Vec<PathBuf> = (k + 1..k + 65)
            .map(|i| PathBuf::from(format!("{stem}-{i}")))
            .collect();
        for t in &taken {
            std::fs::write(t, b"keep").unwrap();
        }
        let t = write_temporary(&path, |w| w.write_all(b"new")).unwrap();
        assert!(!taken.contains(&t));
        assert_eq!(std::fs::read(&t).unwrap(), b"new");
        for t in &taken {
            assert_eq!(std::fs::read(t).unwrap(), b"keep");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn ending() -> impl Strategy<Value = &'static str> {
        prop_oneof![Just("\n"), Just("\r\n"), Just("\r")]
    }

    proptest! {
        /// Lines joined with any mix of endings decode to the lines joined
        /// with `\n`, and split into the lines `str::split` finds there.
        #[test]
        fn endings_round_trip(
            parts in proptest::collection::vec(("[^\r\n\u{feff}]{0,8}", ending()), 0..12),
            last in "[^\r\n\u{feff}]{0,8}",
        ) {
            let mut raw = String::new();
            for (line, end) in &parts {
                raw.push_str(line);
                raw.push_str(end);
            }
            raw.push_str(&last);
            let model = raw.replace("\r\n", "\n").replace('\r', "\n");
            let mut want: Vec<&str> = model.split('\n').collect();
            if model.is_empty() || model.ends_with('\n') {
                want.pop();
            }
            let text = decode(raw.as_bytes());
            prop_assert_eq!(text.as_ref(), model.as_str());
            prop_assert_eq!(lines(&raw).collect::<Vec<_>>(), want.clone());
            prop_assert_eq!(lines(&text).collect::<Vec<_>>(), want);
        }

        /// Any bytes decode to text without `\r` whose lines are the lines
        /// of the lossy text, and valid UTF-8 without `\r` or a leading
        /// mark decodes to itself, borrowed.
        #[test]
        fn decoding_any_bytes(bytes in proptest::collection::vec(any::<u8>(), 0..64)) {
            let text = decode(&bytes);
            prop_assert!(!text.contains('\r'));
            let lossy = String::from_utf8_lossy(bytes.strip_prefix(BOM).unwrap_or(&bytes));
            prop_assert_eq!(lines(&text).count(), lines(&lossy).count());
            prop_assert!(matches!(normalize_newlines(&text), Cow::Borrowed(_)));
            if let Ok(s) = std::str::from_utf8(&bytes)
                && !s.contains('\r')
                && !bytes.starts_with(BOM)
            {
                prop_assert!(matches!(decode(&bytes), Cow::Borrowed(t) if t == s));
            }
        }
    }
}
