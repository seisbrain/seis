//! NonLinLoc files: travel-time grids (`<root>.time` and `<root>.angle`
//! grid pairs, as Grid2Time writes them) and scatter samples
//! (`<root>.scat`). Grid headers and `.buf` files are shared
//! ([`aseis_core::grid`], re-exported here). Values are native-endian in
//! the original; these modules read and write little-endian, the byte
//! order of all supported hosts.

use std::path::Path;

use ndarray::{Array2, ArrayView2};

use crate::angles::AngleGrid;
use crate::error::{NllError, Result, parse_err};
use crate::grid::{GridValues, MAX_GRID_NODES};
use crate::grid2time::{TimeGrid, TimeGridMode};
use crate::locate::MAX_SCATTER;

pub use aseis_core::grid::buf::{
    WRITE_BUFFER, decode, encode, read_header, replace_file, replace_files, with_ext,
};
pub use aseis_core::grid::{FloatType, GRID_TYPES, GridData, GridHeader, MappedFile, MappedValue};

/// Write `root.hdr` and `root.buf` (see [`aseis_core::grid::write_grid`]).
pub fn write_grid(root: &Path, header: &GridHeader, data: &GridValues) -> Result<()> {
    Ok(aseis_core::grid::write_grid(root, header, data)?)
}

/// Read `root.hdr` and `root.buf` into memory (see
/// [`aseis_core::grid::read_grid`]).
pub fn read_grid(root: &Path) -> Result<(GridHeader, GridData)> {
    Ok(aseis_core::grid::read_grid(root)?)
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
    use crate::GridGeometry;
    use crate::grid2time::Station;
    use ndarray::Array3;
    use std::path::PathBuf;

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("aseis-nll-io-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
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
