//! NonLinLoc grid files: `<root>.hdr` text header and `<root>.buf` binary
//! values in C order (`WriteGrid3dBuf`, `ReadGrid3dBuf`). Values are
//! native-endian in the original; this module reads and writes
//! little-endian, the byte order of all supported hosts.

use std::path::{Path, PathBuf};

use ndarray::Array3;

use super::{
    FloatType, GridData, GridError, GridHeader, GridValues, MAX_GRID_NODES, Result, check_alloc,
};

/// `root` with `ext` appended (`root.hdr`, `root.buf`, ...).
pub fn with_ext(root: &Path, ext: &str) -> PathBuf {
    let mut s = root.as_os_str().to_owned();
    s.push(ext);
    PathBuf::from(s)
}

/// Decode a little-endian buffer of `shape` values of type `ft` (at most
/// [`MAX_GRID_NODES`] nodes).
pub fn decode(bytes: &[u8], shape: [usize; 3], ft: FloatType) -> Result<GridData> {
    let n = check_alloc(shape, MAX_GRID_NODES, "file")?;
    let need = n.checked_mul(ft.size()).expect("bounded by MAX_GRID_NODES");
    if bytes.len() < need {
        return Err(GridError::InvalidGrid(format!(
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

/// Write grid values of any strides to `w` as little-endian `ft`, in C
/// order. `f32` values written as `FLOAT` keep their bits (packed angle
/// words included).
pub fn write_values(
    w: &mut dyn std::io::Write,
    values: &GridValues,
    ft: FloatType,
) -> std::io::Result<()> {
    if let (GridValues::F32(a), FloatType::Float) = (values, ft) {
        return a.iter().try_for_each(|v| w.write_all(&v.to_le_bytes()));
    }
    let mut put = |v: f64| match ft {
        FloatType::Float => w.write_all(&(v as f32).to_le_bytes()),
        FloatType::Double => w.write_all(&v.to_le_bytes()),
    };
    match values {
        GridValues::F32(a) => a.iter().try_for_each(|&v| put(f64::from(v))),
        GridValues::F64(a) => a.iter().try_for_each(|&v| put(v)),
    }
}

/// Write `root.hdr` and `root.buf` in the header's float type, streaming
/// the values (no copy of the grid; see [`replace_file`]).
pub fn write_grid(root: &Path, header: &GridHeader, data: &GridValues) -> Result<()> {
    if data.shape() != header.geometry.shape {
        return Err(GridError::InvalidGrid(format!(
            "data shape {:?} != header {:?}",
            data.shape(),
            header.geometry.shape
        )));
    }
    replace_file(&with_ext(root, ".hdr"), header.format().as_bytes())?;
    replace_file_with(&with_ext(root, ".buf"), |w| {
        write_values(w, data, header.float_type)
    })
}

/// Size (bytes) of the buffer that [`write_grid`] writes values through,
/// the only memory it needs beyond the grid.
pub const WRITE_BUFFER: usize = 64 << 10;

/// Write `bytes` to a new file next to `path` and rename it over `path`,
/// so maps of the old file (e.g. the grid being written) stay valid.
pub fn replace_file(path: &Path, bytes: &[u8]) -> Result<()> {
    replace_file_with(path, |w| w.write_all(bytes))
}

/// [`replace_file`] with the contents written by `write` through a
/// [`WRITE_BUFFER`]-byte buffer.
pub fn replace_file_with(
    path: &Path,
    write: impl FnOnce(&mut dyn std::io::Write) -> std::io::Result<()>,
) -> Result<()> {
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp{}-{k}", std::process::id()));
    let tmp = path.with_file_name(name);
    let out = std::fs::File::create(&tmp)
        .and_then(|f| {
            let mut w = std::io::BufWriter::with_capacity(WRITE_BUFFER, f);
            write(&mut w)?;
            w.into_inner()
                .map_err(std::io::IntoInnerError::into_error)?;
            Ok(())
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if out.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    Ok(out?)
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
            return Err(GridError::InvalidGrid(format!(
                "file has {} bytes, {n} values need more",
                self.map.len()
            )));
        }
        #[cfg(target_endian = "big")]
        return Err(GridError::InvalidGrid(
            "mapping little-endian grid files needs a little-endian host".into(),
        ));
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

#[cfg(test)]
mod tests {
    use super::super::GridGeometry;
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("aseis-core-grid-{name}-{}", std::process::id()));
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
        let failing = replace_file_with(&dir.join("f.buf"), |_| Err(std::io::Error::other("x")));
        assert!(matches!(failing, Err(GridError::Io(_))));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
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
            assert_eq!(matches!(d, GridData::F32(_)), ft == FloatType::Float);
            let d = d.view();
            let narrow = |x: f64| {
                if ft == FloatType::Float {
                    f64::from(x as f32)
                } else {
                    x
                }
            };
            assert!(
                a.indexed_iter()
                    .all(|((i, j, k), &x)| d.get([i, j, k]) == narrow(x))
            );
            let bad = Array3::<f64>::zeros((1, 1, 1));
            assert!(write_grid(&root, &h, &GridValues::F64(bad.view())).is_err());
        }
        // f32 input written as double, and strided input
        let a32 = a.mapv(|x| x as f32);
        let h = GridHeader {
            geometry: GridGeometry::new([4, 3, 2], [0.0; 3], [0.5; 3]).unwrap(),
            grid_type: "VELOCITY".into(),
            float_type: FloatType::Double,
            source: None,
            transform: None,
        };
        let t = a32.view().reversed_axes();
        write_grid(&dir.join("v"), &h, &GridValues::F32(t)).unwrap();
        let (_, d) = read_grid(&dir.join("v")).unwrap();
        assert_eq!(d.view().to_f64(), t.mapv(f64::from));
        assert!(read_grid(&dir.join("missing")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn float_words_keep_their_bits() {
        // packed angle words that are signalling NaNs as floats
        let words = [
            f32::from_bits(0x7F80_0001),
            f32::from_bits(0xFFFF_00A1),
            1.0,
        ];
        let a = Array3::from_shape_vec((1, 1, 3), words.to_vec()).unwrap();
        let bytes = encode(&GridValues::F32(a.view()), FloatType::Float);
        let back = decode(&bytes, [1, 1, 3], FloatType::Float).unwrap();
        let back = back.view();
        let bits: Vec<u32> = back
            .as_slice_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(bits, words.map(f32::to_bits));
        assert!(decode(&[], [100000, 100000, 100000], FloatType::Double).is_err());
        assert!(decode(&[0, 0, 0], [1, 1, 1], FloatType::Float).is_err());
        let d = decode(
            &encode(&GridValues::F32(a.view()), FloatType::Double),
            [1, 1, 3],
            FloatType::Double,
        );
        assert_eq!(d.unwrap().view().get([0, 0, 2]), 1.0);
    }
}
