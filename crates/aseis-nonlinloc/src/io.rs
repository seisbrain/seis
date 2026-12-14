//! NonLinLoc files: grids (`<root>.hdr` text header and `<root>.buf` binary
//! data in C order; `WriteGrid3dHdr`, `WriteGrid3dBuf`, `ReadGrid3dHdr`,
//! `ReadGrid3dBuf`) and scatter samples (`<root>.scat`). Values are
//! native-endian in the original; this module reads and writes
//! little-endian, the byte order of all supported hosts.

use std::path::{Path, PathBuf};

use ndarray::{Array2, Array3, ArrayView2};

use crate::angles::AngleGrid;
use crate::error::{NllError, Result, parse_err};
use crate::geometry::GridGeometry;
use crate::grid::{GridValues, MAX_GRID_NODES, check_alloc};
use crate::grid2time::{Station, TimeGrid, TimeGridMode};
use crate::locate::MAX_SCATTER;

/// Grid types of the original (`convert_grid_type`).
pub const GRID_TYPES: [&str; 20] = [
    "VELOCITY",
    "VELOCITY_METERS",
    "SLOWNESS",
    "SLOW_LEN",
    "VEL2",
    "SLOW2",
    "SLOW2_METERS",
    "TIME",
    "TIME2D",
    "ANGLE",
    "ANGLE2D",
    "INCLINATION",
    "INCLINATION2D",
    "PROB_DENSITY",
    "MISFIT",
    "LIKELIHOOD",
    "DEPTH",
    "LENGTH",
    "COULOMB",
    "SSST_TIMECORR",
];

/// Element type of a `.buf` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatType {
    /// `FLOAT`: 4-byte floats.
    Float,
    /// `DOUBLE`: 8-byte floats.
    Double,
}

impl FloatType {
    /// Header keyword.
    pub fn as_str(self) -> &'static str {
        match self {
            FloatType::Float => "FLOAT",
            FloatType::Double => "DOUBLE",
        }
    }

    /// Bytes per value.
    pub fn size(self) -> usize {
        match self {
            FloatType::Float => 4,
            FloatType::Double => 8,
        }
    }
}

/// Contents of a grid header file.
#[derive(Clone, Debug, PartialEq)]
pub struct GridHeader {
    /// Grid geometry.
    pub geometry: GridGeometry,
    /// Grid type (one of [`GRID_TYPES`]).
    pub grid_type: String,
    /// Element type of the `.buf` file.
    pub float_type: FloatType,
    /// Source (station) of time, angle and inclination grids.
    pub source: Option<Station>,
    /// `TRANSFORM ...` line, if present.
    pub transform: Option<String>,
}

impl GridHeader {
    /// True for grid types whose header has a source line.
    pub fn needs_source(grid_type: &str) -> bool {
        matches!(
            grid_type,
            "TIME" | "TIME2D" | "ANGLE" | "ANGLE2D" | "INCLINATION" | "INCLINATION2D"
        )
    }

    /// Header text as written by `WriteGrid3dHdr` (without a transform
    /// line, `TRANSFORM  NONE`). A spacing below 5e-7, which `%lf` would
    /// write as 0, is written in exponent form so the header reads back.
    pub fn format(&self) -> String {
        let g = &self.geometry;
        let d = g.spacing.map(|v| {
            let f = format!("{v:.6}");
            if f.parse::<f64>().is_ok_and(|x| x > 0.0) {
                f
            } else {
                format!("{v:e}")
            }
        });
        let mut s = format!(
            "{} {} {}  {:.6} {:.6} {:.6}  {} {} {} {} {}\n",
            g.shape[0],
            g.shape[1],
            g.shape[2],
            g.origin[0],
            g.origin[1],
            g.origin[2],
            d[0],
            d[1],
            d[2],
            self.grid_type,
            self.float_type.as_str()
        );
        if let Some(src) = &self.source {
            s += &format!("{} {:.6} {:.6} {:.6}\n", src.label, src.x, src.y, src.z);
        }
        s += self.transform.as_deref().unwrap_or("TRANSFORM  NONE");
        s += "\n\n";
        s
    }

    /// Parse header text (`ReadGrid3dHdr`).
    pub fn parse(text: &str) -> Result<Self> {
        let first = text.lines().next().unwrap_or("");
        let tok: Vec<&str> = first.split_whitespace().collect();
        if tok.len() < 10 {
            return parse_err(1, format!("grid header needs 10 fields: {first:?}"));
        }
        let int = |i: usize| -> Result<usize> {
            tok[i].parse::<usize>().map_err(|_| NllError::Parse {
                line: 1,
                message: format!("bad grid size {:?}", tok[i]),
            })
        };
        let num = |i: usize| -> Result<f64> {
            tok[i].parse::<f64>().map_err(|_| NllError::Parse {
                line: 1,
                message: format!("bad number {:?}", tok[i]),
            })
        };
        let float_type = match tok.get(10) {
            None | Some(&"FLOAT") => FloatType::Float,
            Some(&"DOUBLE") => FloatType::Double,
            Some(t) => return parse_err(1, format!("unsupported grid float type {t}")),
        };
        let geometry = GridGeometry::new(
            [int(0)?, int(1)?, int(2)?],
            [num(3)?, num(4)?, num(5)?],
            [num(6)?, num(7)?, num(8)?],
        )
        .map_err(|e| NllError::Parse {
            line: 1,
            message: e.to_string(),
        })?;
        let grid_type = tok[9].to_string();
        if !GRID_TYPES.contains(&grid_type.as_str()) {
            return parse_err(1, format!("unknown grid type {grid_type:?}"));
        }
        let mut source = None;
        let mut transform = None;
        for (i, line) in text.lines().enumerate().skip(1) {
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.first() == Some(&"TRANSFORM") {
                transform = Some(line.trim_end().to_string());
            } else if i == 1 && Self::needs_source(&grid_type) {
                let bad = || NllError::Parse {
                    line: 2,
                    message: format!("bad source line {line:?}"),
                };
                if t.len() < 4 {
                    return Err(bad());
                }
                let v: Vec<f64> = t[1..4]
                    .iter()
                    .map(|s| s.parse::<f64>().ok().filter(|v| v.is_finite()))
                    .collect::<Option<_>>()
                    .ok_or_else(bad)?;
                source = Some(Station {
                    label: t[0].to_string(),
                    x: v[0],
                    y: v[1],
                    z: v[2],
                });
            }
        }
        if Self::needs_source(&grid_type) && source.is_none() {
            return parse_err(2, format!("{grid_type} grid header has no source line"));
        }
        Ok(Self {
            geometry,
            grid_type,
            float_type,
            source,
            transform,
        })
    }

    /// Expected size of the `.buf` file in bytes.
    pub fn buffer_bytes(&self) -> Result<usize> {
        self.geometry
            .shape
            .iter()
            .try_fold(self.float_type.size(), |a, &n| a.checked_mul(n))
            .ok_or_else(|| NllError::InvalidGrid("grid too large".into()))
    }
}

/// `root` with `ext` appended (`root.hdr`, `root.buf`, ...).
pub fn with_ext(root: &Path, ext: &str) -> PathBuf {
    let mut s = root.as_os_str().to_owned();
    s.push(ext);
    PathBuf::from(s)
}

/// Grid values read into memory.
#[derive(Clone, Debug, PartialEq)]
pub enum GridData {
    /// `FLOAT` file.
    F32(Array3<f32>),
    /// `DOUBLE` file.
    F64(Array3<f64>),
}

impl GridData {
    /// Borrowed view.
    pub fn view(&self) -> GridValues<'_> {
        match self {
            GridData::F32(a) => GridValues::F32(a.view()),
            GridData::F64(a) => GridValues::F64(a.view()),
        }
    }
}

/// Decode a little-endian buffer of `shape` values of type `ft`.
pub fn decode(bytes: &[u8], shape: [usize; 3], ft: FloatType) -> Result<GridData> {
    let n = check_alloc(shape, "file")?;
    let need = n.checked_mul(ft.size()).expect("bounded by MAX_GRID_NODES");
    if bytes.len() < need {
        return Err(NllError::InvalidGrid(format!(
            "grid buffer has {} bytes, expected {need}",
            bytes.len()
        )));
    }
    let dim = (shape[0], shape[1], shape[2]);
    Ok(match ft {
        FloatType::Float => {
            let v: Vec<f32> = bytes[..need]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            GridData::F32(Array3::from_shape_vec(dim, v).expect("length checked"))
        }
        FloatType::Double => {
            let v: Vec<f64> = bytes[..need]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect();
            GridData::F64(Array3::from_shape_vec(dim, v).expect("length checked"))
        }
    })
}

/// Encode grid values as little-endian `ft` (C order).
pub fn encode(values: &GridValues, ft: FloatType) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.shape().iter().product::<usize>() * ft.size());
    write_values(&mut out, values, ft).expect("writing to a Vec");
    out
}

/// Write grid values to `w` as little-endian `ft` (C order).
fn write_values(
    w: &mut dyn std::io::Write,
    values: &GridValues,
    ft: FloatType,
) -> std::io::Result<()> {
    let mut put = |v: f64| match ft {
        FloatType::Float => w.write_all(&(v as f32).to_le_bytes()),
        FloatType::Double => w.write_all(&v.to_le_bytes()),
    };
    match values {
        GridValues::F32(a) => a.iter().try_for_each(|&v| put(f64::from(v))),
        GridValues::F64(a) => a.iter().try_for_each(|&v| put(v)),
    }
}

/// Write `root.hdr` and `root.buf` in the header's float type, replacing
/// them as a pair ([`replace_files`]): a failed write leaves the old pair.
pub fn write_grid(root: &Path, header: &GridHeader, data: &GridValues) -> Result<()> {
    if data.shape() != header.geometry.shape {
        return Err(NllError::InvalidGrid(format!(
            "data shape {:?} != header {:?}",
            data.shape(),
            header.geometry.shape
        )));
    }
    let buf = with_ext(root, ".buf");
    let hdr = with_ext(root, ".hdr");
    // streamed through a buffer: no encoded copy of the whole grid
    let tmp_buf = write_temporary(&buf, |w| write_values(w, data, header.float_type))?;
    let tmp_hdr = match write_temporary(&hdr, |w| w.write_all(header.format().as_bytes())) {
        Ok(t) => t,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_buf);
            return Err(e);
        }
    };
    Ok(replace_files(&[(buf, tmp_buf), (hdr, tmp_hdr)])?)
}

/// Size (bytes) of the buffer that [`write_grid`] writes values through,
/// the only memory it needs beyond the grid.
pub const WRITE_BUFFER: usize = 64 << 10;

/// Write `bytes` to a new file next to `path` and rename it over `path`,
/// so maps of the old file (e.g. the grid being written) stay valid.
pub fn replace_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = write_temporary(path, |w| w.write_all(bytes))?;
    Ok(replace_files(&[(path.to_path_buf(), tmp)])?)
}

/// A name next to `path`, unique in this process.
fn temporary_name(path: &Path, tag: &str) -> PathBuf {
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{tag}{}-{k}", std::process::id()));
    path.with_file_name(name)
}

/// Write a new file next to `path` through a [`WRITE_BUFFER`]-byte buffer
/// and return its name; nothing is left behind on an error.
fn write_temporary(
    path: &Path,
    write: impl FnOnce(&mut dyn std::io::Write) -> std::io::Result<()>,
) -> Result<PathBuf> {
    let tmp = temporary_name(path, "tmp");
    let out = std::fs::File::create(&tmp).and_then(|f| {
        let mut w = std::io::BufWriter::with_capacity(WRITE_BUFFER, f);
        write(&mut w)?;
        w.into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        Ok(())
    });
    match out {
        Ok(()) => Ok(tmp),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e.into())
        }
    }
}

/// Put the written temporaries of `(path, temporary)` pairs in place as a
/// group: move the old files aside, rename the temporaries over the paths,
/// then delete the old files. On a failure (a path that is a directory
/// fails before anything moves) the old files are put back, as far as
/// they can be, and the temporaries removed; the first error is returned.
/// `std::fs::rename` and `remove_file` fall back to POSIX semantics on
/// Windows, so a memory-mapped old file is replaced and its maps stay
/// valid, as on Linux and macOS. Not guarded: a crash between the renames
/// (the old files stay under temporary names) and concurrent writers to
/// the same paths, whose files can mix.
pub fn replace_files(files: &[(PathBuf, PathBuf)]) -> std::io::Result<()> {
    let mut aside = Vec::new();
    let mut placed = Vec::new();
    let mut step = || -> std::io::Result<()> {
        for (path, _) in files {
            if path.is_dir() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::IsADirectory,
                    format!("{} is a directory", path.display()),
                ));
            }
        }
        for (path, _) in files {
            if path.exists() {
                let old = temporary_name(path, "old");
                std::fs::rename(path, &old)?;
                aside.push((path, old));
            }
        }
        for (path, tmp) in files {
            std::fs::rename(tmp, path)?;
            placed.push(path);
        }
        Ok(())
    };
    if let Err(e) = step() {
        // best effort: the first error is the one returned
        for path in &placed {
            let _ = std::fs::remove_file(path);
        }
        for (path, old) in &aside {
            let _ = std::fs::rename(old, path);
        }
        for (_, tmp) in files {
            let _ = std::fs::remove_file(tmp);
        }
        return Err(e);
    }
    // The new files are in place; an old file whose delete is refused
    // stays under its temporary name rather than failing the write.
    for (_, old) in &aside {
        let _ = std::fs::remove_file(old);
    }
    Ok(())
}

/// A read-only memory map of a whole file. The file is closed once mapped,
/// so any number of maps hold no file descriptors.
pub struct MappedFile {
    map: memmap2::Mmap,
}

impl MappedFile {
    /// Map `path` (an empty file maps to no bytes).
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: the map is read-only and private to this process; like
        // numpy.memmap, it shows changes other processes make to the file
        // (and truncating the file under a live map faults), which this
        // crate does not do to files it maps.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Self { map })
    }

    /// The mapped bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    /// The first `n` little-endian values of type `T` (`f32` or `f64`),
    /// if the file holds them. Maps are page-aligned.
    pub fn values<T: MappedValue>(&self, n: usize) -> Result<&[T]> {
        let need = n.checked_mul(std::mem::size_of::<T>());
        if need.is_none_or(|b| b > self.map.len()) {
            return Err(NllError::InvalidGrid(format!(
                "file has {} bytes, {n} values need more",
                self.map.len()
            )));
        }
        if cfg!(target_endian = "big") {
            return Err(NllError::InvalidGrid(
                "mapping little-endian grid files needs a little-endian host".into(),
            ));
        }
        // SAFETY: f32 and f64 accept every bit pattern; the prefix is empty
        // because the map is page-aligned (asserted).
        let (pre, vals, _) = unsafe { self.map.align_to::<T>() };
        assert!(pre.is_empty(), "memory maps are page-aligned");
        Ok(&vals[..n])
    }
}

/// Element types of mapped grid files.
pub trait MappedValue: Copy + private::Sealed {}
impl MappedValue for f32 {}
impl MappedValue for f64 {}

mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Read the header `root.hdr`.
pub fn read_header(root: &Path) -> Result<GridHeader> {
    GridHeader::parse(&std::fs::read_to_string(with_ext(root, ".hdr"))?)
}

/// Read `root.hdr` and `root.buf` into memory (at most
/// [`MAX_GRID_NODES`] nodes).
pub fn read_grid(root: &Path) -> Result<(GridHeader, GridData)> {
    let header = read_header(root)?;
    let bytes = std::fs::read(with_ext(root, ".buf"))?;
    let data = decode(&bytes, header.geometry.shape, header.float_type)?;
    Ok((header, data))
}

fn time_header(grid: &TimeGrid, grid_type: &str, transform: &str) -> GridHeader {
    let two_d = grid.mode == TimeGridMode::Grid2D;
    GridHeader {
        geometry: grid.geometry,
        grid_type: format!("{grid_type}{}", if two_d { "2D" } else { "" }),
        float_type: FloatType::Float,
        source: Some(grid.station.clone()),
        transform: Some(transform.to_string()),
    }
}

/// Write a travel-time grid as `root.time.{hdr,buf}` and, with angles,
/// `root.angle.{hdr,buf}` (packed `FLOAT`), as Grid2Time does. Without
/// angles, an angle grid left at `root.angle` (e.g. by an earlier run) is
/// removed first, so reading `root` does not attach it to the new times.
pub fn write_time_grid(root: &Path, grid: &TimeGrid, transform: &str) -> Result<()> {
    if grid.angles.is_none() {
        let angle = with_ext(root, ".angle");
        for ext in [".hdr", ".buf"] {
            match std::fs::remove_file(with_ext(&angle, ext)) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
                _ => {}
            }
        }
    }
    let header = time_header(grid, "TIME", transform);
    write_grid(
        &with_ext(root, ".time"),
        &header,
        &GridValues::F32(grid.times.view()),
    )?;
    if let Some(a) = &grid.angles {
        let header = time_header(grid, "ANGLE", transform);
        write_grid(
            &with_ext(root, ".angle"),
            &header,
            &GridValues::F32(a.packed.view()),
        )?;
    }
    Ok(())
}

/// Read a travel-time grid `root.time` and, if present, its angle grid
/// `root.angle` into memory.
pub fn read_time_grid(root: &Path, phase: &str) -> Result<TimeGrid> {
    let (h, data) = read_grid(&with_ext(root, ".time"))?;
    let mode = match h.grid_type.as_str() {
        "TIME" => TimeGridMode::Grid3D,
        "TIME2D" => TimeGridMode::Grid2D,
        t => return parse_err(1, format!("not a time grid: {t}")),
    };
    let angle_root = with_ext(root, ".angle");
    let angles = if with_ext(&angle_root, ".buf").exists() {
        let (ah, packed) = read_grid(&angle_root)?;
        if ah.geometry.shape != h.geometry.shape {
            return Err(NllError::InvalidGrid(
                "angle and time grid shapes differ".into(),
            ));
        }
        // DOUBLE angle files hold the packed float words as doubles.
        let packed = match packed {
            GridData::F32(a) => a,
            GridData::F64(a) => a.mapv(|v| v as f32),
        };
        Some(AngleGrid { packed })
    } else {
        None
    };
    let station = h.source.expect("time headers have a source line");
    let times = match data {
        GridData::F32(a) => a,
        GridData::F64(a) => a.mapv(|v| v as f32),
    };
    let grid = TimeGrid {
        station,
        phase: phase.to_string(),
        mode,
        geometry: h.geometry,
        times,
        angles,
    };
    grid.view().validate()?;
    Ok(grid)
}

/// Read a scatter file (`<root>.scat`): the maximum pdf value and the
/// samples `(n, 4)` (x, y, z, value).
pub fn read_scatter(path: &Path) -> Result<(f64, Array2<f64>)> {
    parse_scatter(&std::fs::read(path)?)
}

/// Decode scatter file bytes: a 16-byte header (sample count `i32`,
/// maximum pdf `f32`, 8 unused bytes) and `n` records of 4 `f32`.
pub fn parse_scatter(bytes: &[u8]) -> Result<(f64, Array2<f64>)> {
    if bytes.len() < 16 {
        return Err(NllError::InvalidGrid(
            "scatter file shorter than its header".into(),
        ));
    }
    let n = i32::from_le_bytes(bytes[0..4].try_into().expect("4 bytes"));
    let prob_max = f64::from(f32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes")));
    let n = usize::try_from(n)
        .ok()
        .filter(|&n| n <= MAX_SCATTER.max(MAX_GRID_NODES / 4))
        .ok_or_else(|| NllError::InvalidGrid(format!("bad scatter sample count {n}")))?;
    let need = 16 + 16 * n;
    if bytes.len() < need {
        return Err(NllError::InvalidGrid(format!(
            "scatter file has {} bytes, expected {need}",
            bytes.len()
        )));
    }
    let v: Vec<f64> = bytes[16..need]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f64::from(f32::from_le_bytes(*c)))
        .collect();
    Ok((
        prob_max,
        Array2::from_shape_vec((n, 4), v).expect("length checked"),
    ))
}

/// Encode scatter samples `(n, 4)` as a scatter file (see
/// [`parse_scatter`]).
pub fn format_scatter(prob_max: f64, samples: ArrayView2<f64>) -> Result<Vec<u8>> {
    if samples.ncols() != 4 {
        return Err(NllError::InvalidParameter(
            "scatter samples need 4 columns".into(),
        ));
    }
    let n = i32::try_from(samples.nrows())
        .map_err(|_| NllError::InvalidParameter("too many scatter samples".into()))?;
    let mut out = Vec::with_capacity(16 + 16 * samples.nrows());
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&(prob_max as f32).to_le_bytes());
    out.extend_from_slice(&[0u8; 8]);
    for v in samples.iter() {
        out.extend_from_slice(&(*v as f32).to_le_bytes());
    }
    Ok(out)
}

/// Write a scatter file.
pub fn write_scatter(path: &Path, prob_max: f64, samples: ArrayView2<f64>) -> Result<()> {
    std::fs::write(path, format_scatter(prob_max, samples)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("aseis-nll-io-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn mapped_files() {
        let dir = tmp("map");
        let path = dir.join("v.buf");
        let vals = [1.5f32, -2.0, 3.25];
        std::fs::write(
            &path,
            vals.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let m = MappedFile::open(&path).unwrap();
        assert_eq!(m.bytes().len(), 12);
        assert_eq!(m.values::<f32>(3).unwrap(), &vals);
        assert_eq!(m.values::<f64>(1).unwrap().len(), 1);
        assert!(m.values::<f32>(4).is_err());
        assert!(m.values::<f64>(usize::MAX).is_err());
        // the map outlives a replacement of the file
        std::fs::write(dir.join("w.buf"), [0u8; 4]).unwrap();
        std::fs::rename(dir.join("w.buf"), &path).unwrap();
        assert_eq!(m.values::<f32>(3).unwrap(), &vals);
        std::fs::write(dir.join("e.buf"), []).unwrap();
        let e = MappedFile::open(&dir.join("e.buf")).unwrap();
        assert!(e.values::<f32>(0).unwrap().is_empty());
        assert!(MappedFile::open(&dir.join("missing")).is_err());
        // replacing a mapped file keeps the map; failures leave no temp file
        replace_file(&path, &[0u8; 8]).unwrap();
        assert_eq!(m.values::<f32>(3).unwrap(), &vals);
        assert_eq!(std::fs::read(&path).unwrap(), [0u8; 8]);
        assert!(replace_file(&dir.join("no/such/dir"), &[1]).is_err());
        assert!(replace_file(&dir, &[1]).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A group replacement that fails part way puts the old files back and
    /// leaves nothing else; one that succeeds deletes the old files.
    #[test]
    fn failed_group_replacement_restores_the_old_files() {
        let dir = tmp("group");
        let (a, b) = (dir.join("g.buf"), dir.join("g.hdr"));
        std::fs::write(&a, b"old a").unwrap();
        std::fs::write(&b, b"old b").unwrap();
        let ta = write_temporary(&a, |w| w.write_all(b"new a")).unwrap();
        // the second temporary is missing: its rename fails after the
        // first new file is in place
        let missing = dir.join("never-written");
        assert!(replace_files(&[(a.clone(), ta), (b.clone(), missing)]).is_err());
        assert_eq!(std::fs::read(&a).unwrap(), b"old a");
        assert_eq!(std::fs::read(&b).unwrap(), b"old b");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        let ta = write_temporary(&a, |w| w.write_all(b"new a")).unwrap();
        let tb = write_temporary(&b, |w| w.write_all(b"new b")).unwrap();
        replace_files(&[(a.clone(), ta), (b.clone(), tb)]).unwrap();
        assert_eq!(std::fs::read(&a).unwrap(), b"new a");
        assert_eq!(std::fs::read(&b).unwrap(), b"new b");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        // a failed temporary write leaves nothing
        assert!(write_temporary(&a, |_| Err(std::io::Error::other("disk full"))).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn tiny_spacing_round_trips() {
        let text = "1 27 83  0.0 0.0 -10.0  5e-89 0.5 82.0 VELOCITY FLOAT\nTRANSFORM  NONE\n\n";
        let h = GridHeader::parse(text).unwrap();
        let back = GridHeader::parse(&h.format()).unwrap();
        assert_eq!(back.geometry.spacing, [5e-89, 0.5, 82.0]);
        assert!(
            h.format()
                .starts_with("1 27 83  0.000000 0.000000 -10.000000  5e-89 0.500000 82.000000 ")
        );
    }

    #[test]
    fn header_round_trip() {
        let text = "1 101 61  0.000000 0.000000 -2.000000  0.500000 0.500000 0.500000 TIME2D FLOAT\nSTA1 -9.107604 11.136512 -0.500000\nTRANSFORM  AZIMUTHAL_EQUIDIST RefEllipsoid WGS-84  LatOrig 35.000000  LongOrig -118.000000  RotCW 0.000000\n\n";
        let h = GridHeader::parse(text).unwrap();
        assert_eq!(h.geometry.shape, [1, 101, 61]);
        assert_eq!(h.source.as_ref().unwrap().label, "STA1");
        assert_eq!(h.format(), text);
        let m = "2 3 4  0.0 0.0 0.0  1.0 1.0 1.0 SLOW_LEN DOUBLE\nTRANSFORM  NONE\n\n";
        let hm = GridHeader::parse(m).unwrap();
        assert!(hm.source.is_none());
        assert_eq!(hm.float_type, FloatType::Double);
        assert_eq!(hm.buffer_bytes().unwrap(), 192);
        assert_eq!(hm.transform.as_deref(), Some("TRANSFORM  NONE"));
        let mut no_tr = hm.clone();
        no_tr.transform = None;
        assert!(no_tr.format().contains("TRANSFORM  NONE"));
        // the float type is optional (FLOAT)
        let h = GridHeader::parse("2 3 4 0 0 0 1 1 1 MISFIT").unwrap();
        assert_eq!(h.float_type, FloatType::Float);
        assert_eq!(GRID_TYPES.len(), 20);
    }

    #[test]
    fn header_errors() {
        assert!(GridHeader::parse("").is_err());
        assert!(GridHeader::parse("1 2 3 0 0 0 1 1 1").is_err());
        assert!(GridHeader::parse("x 2 3 0 0 0 1 1 1 TIME FLOAT").is_err());
        assert!(GridHeader::parse("1 2 3 0 0 y 1 1 1 TIME FLOAT").is_err());
        assert!(GridHeader::parse("1 2 3 0 0 0 1 1 1 TIME INT").is_err());
        assert!(GridHeader::parse("1 2 3 0 0 0 1 1 1 TIME FLOAT\n").is_err());
        assert!(GridHeader::parse("1 2 3 0 0 0 1 1 1 TIME FLOAT\nA 1 2\n").is_err());
        assert!(GridHeader::parse("1 2 3 0 0 0 1 1 1 TIME FLOAT\nA 1 2 z\n").is_err());
        assert!(GridHeader::parse("1 2 3 0 0 0 1 1 1 TIME FLOAT\nA 1 nan 2\n").is_err());
        assert!(GridHeader::parse("1 2 3 0 0 0 1 1 1 BANANA FLOAT").is_err());
        assert!(GridHeader::parse("0 2 3 0 0 0 1 1 1 SLOW_LEN FLOAT").is_err());
        let huge = format!("{} {} 2 0 0 0 1 1 1 SLOW_LEN DOUBLE", usize::MAX / 2, 4);
        assert!(GridHeader::parse(&huge).is_err());
        let big = GridHeader::parse("100000 100000 100000 0 0 0 1 1 1 SLOW_LEN DOUBLE").unwrap();
        assert!(big.buffer_bytes().is_ok());
        assert!(decode(&[], big.geometry.shape, FloatType::Double).is_err());
        assert!(decode(&[0, 0, 0], [1, 1, 1], FloatType::Float).is_err());
    }

    #[test]
    fn float_and_double_round_trip() {
        let dir = tmp("fd");
        let geo = GridGeometry::new([2, 3, 4], [0.0, -1.0, 2.0], [0.5; 3]).unwrap();
        let a = Array3::from_shape_fn((2, 3, 4), |(i, j, k)| (i * 12 + j * 4 + k) as f64 / 3.0);
        for ft in [FloatType::Float, FloatType::Double] {
            let h = GridHeader {
                geometry: geo,
                grid_type: "PROB_DENSITY".into(),
                float_type: ft,
                source: None,
                transform: None,
            };
            let root = dir.join(ft.as_str());
            write_grid(&root, &h, &GridValues::F64(a.view())).unwrap();
            let (h2, d) = read_grid(&root).unwrap();
            assert_eq!(
                h2,
                GridHeader {
                    transform: Some("TRANSFORM  NONE".into()),
                    ..h.clone()
                }
            );
            match (ft, d) {
                (FloatType::Float, GridData::F32(v)) => assert_eq!(v, a.mapv(|x| x as f32)),
                (FloatType::Double, GridData::F64(v)) => assert_eq!(v, a),
                _ => panic!("wrong type"),
            }
            let bad = Array3::<f64>::zeros((1, 1, 1));
            assert!(write_grid(&root, &h, &GridValues::F64(bad.view())).is_err());
        }
        // f32 input written as double
        let a32 = a.mapv(|x| x as f32);
        let h = GridHeader {
            geometry: geo,
            grid_type: "VELOCITY".into(),
            float_type: FloatType::Double,
            source: None,
            transform: None,
        };
        write_grid(&dir.join("v"), &h, &GridValues::F32(a32.view())).unwrap();
        let (_, d) = read_grid(&dir.join("v")).unwrap();
        assert_eq!(d.view().to_f64(), a32.mapv(f64::from));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn time_grid_round_trip() {
        let dir = tmp("tg");
        let geo = GridGeometry::new([1, 3, 3], [0.0, 0.0, 0.0], [1.0; 3]).unwrap();
        let times = Array3::from_shape_fn((1, 3, 3), |(_, j, k)| (j + k) as f32 * 0.25);
        let angles = crate::angles::angles_from_times(times.view(), [1.0; 3], true);
        let tg = TimeGrid {
            station: Station {
                label: "S".into(),
                x: 1.0,
                y: 2.0,
                z: 0.0,
            },
            phase: "P".into(),
            mode: TimeGridMode::Grid2D,
            geometry: geo,
            times,
            angles: Some(angles),
        };
        let root = dir.join("layer.P.S");
        write_time_grid(&root, &tg, "TRANSFORM  NONE").unwrap();
        let back = read_time_grid(&root, "P").unwrap();
        assert_eq!(back.times, tg.times);
        assert_eq!(back.station, tg.station);
        assert_eq!(
            back.angles.as_ref().unwrap().packed.mapv(f32::to_bits),
            tg.angles.as_ref().unwrap().packed.mapv(f32::to_bits)
        );
        // DOUBLE angle file
        let (ah, packed) = read_grid(&with_ext(&root, ".angle")).unwrap();
        let dh = GridHeader {
            float_type: FloatType::Double,
            ..ah
        };
        write_grid(&with_ext(&root, ".angle"), &dh, &packed.view()).unwrap();
        let back2 = read_time_grid(&root, "P").unwrap();
        assert_eq!(back2.angles, back.angles);
        // missing angle file
        std::fs::remove_file(dir.join("layer.P.S.angle.buf")).unwrap();
        assert!(read_time_grid(&root, "P").unwrap().angles.is_none());
        // wrong type
        let h = GridHeader {
            geometry: geo,
            grid_type: "SLOW_LEN".into(),
            float_type: FloatType::Float,
            source: None,
            transform: None,
        };
        write_grid(&dir.join("m.time"), &h, &GridValues::F32(tg.times.view())).unwrap();
        assert!(read_time_grid(&dir.join("m"), "P").is_err());
        assert!(read_grid(&dir.join("missing")).is_err());
        // angle shape mismatch
        let mut tg3 = tg.clone();
        tg3.mode = TimeGridMode::Grid3D;
        write_time_grid(&dir.join("t3"), &tg3, "TRANSFORM  NONE").unwrap();
        let hbad = GridHeader {
            geometry: GridGeometry::new([1, 1, 1], [0.0; 3], [1.0; 3]).unwrap(),
            grid_type: "ANGLE".into(),
            float_type: FloatType::Float,
            source: Some(tg3.station.clone()),
            transform: None,
        };
        let z = Array3::<f64>::zeros((1, 1, 1));
        write_grid(&dir.join("t3.angle"), &hbad, &GridValues::F64(z.view())).unwrap();
        assert!(read_time_grid(&dir.join("t3"), "P").is_err());
        // rewriting without angles removes the old angle grid
        let mut plain = tg.clone();
        plain.angles = None;
        plain.times.fill(9.0);
        write_time_grid(&root, &tg, "TRANSFORM  NONE").unwrap();
        write_time_grid(&root, &plain, "TRANSFORM  NONE").unwrap();
        assert_eq!(read_time_grid(&root, "P").unwrap(), plain);
        assert!(!dir.join("layer.P.S.angle.hdr").exists());
        // ... and fails if it cannot
        std::fs::create_dir(dir.join("d.angle.hdr")).unwrap();
        assert!(write_time_grid(&dir.join("d"), &plain, "TRANSFORM  NONE").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn scatter_round_trip() {
        let dir = tmp("scat");
        let s = Array2::from_shape_fn((5, 4), |(i, j)| (i * 4 + j) as f64 * 0.5);
        let p = dir.join("x.scat");
        write_scatter(&p, 0.25, s.view()).unwrap();
        let (pm, back) = read_scatter(&p).unwrap();
        assert_eq!(pm, 0.25);
        assert_eq!(back, s);
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(bytes.len(), 16 + 16 * 5);
        assert!(parse_scatter(&bytes[..20]).is_err());
        assert!(parse_scatter(&bytes[..10]).is_err());
        let mut neg = bytes.clone();
        neg[..4].copy_from_slice(&(-1i32).to_le_bytes());
        assert!(parse_scatter(&neg).is_err());
        assert!(format_scatter(1.0, Array2::zeros((2, 3)).view()).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
