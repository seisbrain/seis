//! Output files: relocated catalog, cluster file, bootstrap file, log file,
//! travel-time tables and the interpolated velocity model.

use std::fmt::Write as _;

use seis_core::text::{
    fixed::{Record, constant, items, records},
    lines,
};

use super::fortran::{date_fields, f, f_sep, fixed_int, fixed_real, i, id_field, parse_int};
use super::inputs::EventList;
use crate::config::Config;
use crate::error::{GrowClustError, Result};
use crate::run::Output;
use crate::time::{calendar, file_time};
use crate::velocity::{FineModel, Phase, TravelTimeTable};

/// `x`, or the file sentinel `nan` if `x` is NaN ("no value").
fn or(x: f64, nan: f64) -> f64 {
    if x.is_nan() { nan } else { x }
}

fn check_len(catalog: &EventList, out: &Output) -> Result<()> {
    let n = catalog.len();
    let e = &out.events;
    let cols = [
        ("lat", e.lat.len()),
        ("lon", e.lon.len()),
        ("depth", e.depth.len()),
        ("time", e.time.len()),
        ("cluster", e.cluster.len()),
        ("cluster_size", e.cluster_size.len()),
        ("x_km", e.x_km.len()),
        ("y_km", e.y_km.len()),
        ("z_km", e.z_km.len()),
        ("n_pairs", e.n_pairs.len()),
        ("n_dt_p", e.n_dt_p.len()),
        ("n_dt_s", e.n_dt_s.len()),
        ("rms_p", e.rms_p.len()),
        ("rms_s", e.rms_s.len()),
        ("mad_h", e.mad_h.len()),
        ("mad_z", e.mad_z.len()),
        ("mad_t", e.mad_t.len()),
        ("se_h", e.se_h.len()),
        ("se_z", e.se_z.len()),
        ("se_t", e.se_t.len()),
    ];
    for (name, got) in cols {
        if got != n {
            return Err(GrowClustError::LengthMismatch {
                name,
                got,
                expected: n,
            });
        }
    }
    Ok(())
}

/// Format the relocated catalog (`fout_cat`): one line per input event,
/// `(i4, 4i3, f7.3, i10, f10.5, f11.5, f8.3, f6.2, 3i8, 3i6, 2f6.2, 3f8.3,
/// 2x, f10.5, f11.5, f8.3)`. `catalog` is the input event list. NaN RMS
/// and MAD values are written as `cfg.rms_nan` and `cfg.mad_nan`; an ID
/// that does not fit its field is an error.
pub fn format_catalog(catalog: &EventList, out: &Output, cfg: &Config) -> Result<String> {
    check_len(catalog, out)?;
    let e = &out.events;
    let mut s = String::new();
    for q in 0..catalog.len() {
        let _ = writeln!(
            s,
            "{}{}{}{}{}{}{}{}",
            date_fields(e.time[q]).concat(),
            id_field(catalog.id[q], 10, q)?,
            [
                f(e.lat[q], 10, 5),
                f(e.lon[q], 11, 5),
                f(e.depth[q], 8, 3),
                f(catalog.mag[q], 6, 2)
            ]
            .concat(),
            [
                i(q as i64 + 1, 8),
                i(e.cluster[q], 8),
                i(e.cluster_size[q], 8)
            ]
            .concat(),
            [i(e.n_pairs[q], 6), i(e.n_dt_p[q], 6), i(e.n_dt_s[q], 6)].concat(),
            [
                f(or(e.rms_p[q], cfg.rms_nan), 6, 2),
                f(or(e.rms_s[q], cfg.rms_nan), 6, 2)
            ]
            .concat(),
            mad_fields(out, q, cfg),
            [
                "  ".to_string(),
                f(catalog.lat[q], 10, 5),
                f(catalog.lon[q], 11, 5),
                f(catalog.depth[q], 8, 3)
            ]
            .concat(),
        );
    }
    Ok(s)
}

fn mad_fields(out: &Output, q: usize, cfg: &Config) -> String {
    let e = &out.events;
    [e.mad_h[q], e.mad_z[q], e.mad_t[q]]
        .map(|x| f(or(x, cfg.mad_nan), 8, 3))
        .concat()
}

/// A relocated catalog file (all 25 columns).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CatalogFile {
    /// Relocated origin time (s since 1970-01-01).
    pub time: Vec<f64>,
    /// Event ID.
    pub id: Vec<i64>,
    /// Relocated latitude.
    pub lat: Vec<f64>,
    /// Relocated longitude.
    pub lon: Vec<f64>,
    /// Relocated depth.
    pub depth: Vec<f64>,
    /// Magnitude.
    pub mag: Vec<f64>,
    /// Event serial number (1-based).
    pub qid: Vec<i64>,
    /// Cluster number.
    pub cluster: Vec<i64>,
    /// Cluster size.
    pub cluster_size: Vec<i64>,
    /// Number of pairs.
    pub n_pairs: Vec<i64>,
    /// Number of P differential times.
    pub n_dt_p: Vec<i64>,
    /// Number of S differential times.
    pub n_dt_s: Vec<i64>,
    /// P RMS residual.
    pub rms_p: Vec<f64>,
    /// S RMS residual.
    pub rms_s: Vec<f64>,
    /// Horizontal MAD error.
    pub mad_h: Vec<f64>,
    /// Vertical MAD error.
    pub mad_z: Vec<f64>,
    /// Origin-time MAD error.
    pub mad_t: Vec<f64>,
    /// Catalog latitude.
    pub lat_cat: Vec<f64>,
    /// Catalog longitude.
    pub lon_cat: Vec<f64>,
    /// Catalog depth.
    pub depth_cat: Vec<f64>,
}

/// The edit descriptor of a field: its width, and its decimals (0 for an
/// integer or blanks).
type Descriptor = (usize, i32);

const LAT: Descriptor = (10, 5);
const LON: Descriptor = (11, 5);
const F8: Descriptor = (8, 3);
const I8: Descriptor = (8, 0);

#[rustfmt::skip]
const CAT: [Descriptor; 26] = [
    (4, 0), (3, 0), (3, 0), (3, 0), (3, 0), (7, 3), (10, 0), LAT, LON, F8, (6, 2),
    I8, I8, I8, (6, 0), (6, 0), (6, 0), (6, 2), (6, 2), F8, F8, F8, (2, 0), LAT, LON, F8,
];

/// Parse a relocated catalog file (fixed columns, see [`format_catalog`]).
pub fn parse_catalog(text: &str, path: &str) -> Result<CatalogFile> {
    let mut c = CatalogFile::default();
    for r in records(text) {
        if r.is_blank() {
            continue;
        }
        let ln = r.number();
        let v = Fields::complete(r, &CAT, path)?;
        let int = |k: usize| v.int(k);
        let real = |k: usize| v.real(k);
        let t = file_time(int(0)?, int(1)?, int(2)?, int(3)?, int(4)?, real(5)?);
        c.time
            .push(t.ok_or_else(|| GrowClustError::parse(path, ln, "date out of range"))?);
        c.id.push(int(6)?);
        c.lat.push(real(7)?);
        c.lon.push(real(8)?);
        c.depth.push(real(9)?);
        c.mag.push(real(10)?);
        c.qid.push(int(11)?);
        c.cluster.push(int(12)?);
        c.cluster_size.push(int(13)?);
        c.n_pairs.push(int(14)?);
        c.n_dt_p.push(int(15)?);
        c.n_dt_s.push(int(16)?);
        c.rms_p.push(real(17)?);
        c.rms_s.push(real(18)?);
        c.mad_h.push(real(19)?);
        c.mad_z.push(real(20)?);
        c.mad_t.push(real(21)?);
        c.lat_cat.push(real(23)?);
        c.lon_cat.push(real(24)?);
        c.depth_cat.push(real(25)?);
    }
    Ok(c)
}

/// Format the cluster file (`fout_clust`): for every cluster with at least
/// `cfg.nbranch_min` events a header `(i8, i8, f10.5, f11.5, f8.3, f8.3)`
/// and its events `(i8, i9, i10, f6.2, i5, 4i3, f7.3, f10.5, f11.5, f8.3,
/// 3f10.4, 3f8.3, 2x, f10.5, f11.5, f8.3)`.
pub fn format_clusters(catalog: &EventList, out: &Output, cfg: &Config) -> Result<String> {
    let nbranch_min = cfg.nbranch_min;
    check_len(catalog, out)?;
    let e = &out.events;
    let c = &out.clusters;
    let nc = c.size.len();
    if [c.lat.len(), c.lon.len(), c.depth.len(), c.time_offset.len()]
        .iter()
        .any(|&l| l != nc)
    {
        return Err(GrowClustError::Inconsistent(
            "cluster columns differ in length".into(),
        ));
    }
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); nc];
    for (q, &cid) in e.cluster.iter().enumerate() {
        let list = usize::try_from(cid - 1)
            .ok()
            .and_then(|k| members.get_mut(k));
        let Some(list) = list else {
            return Err(GrowClustError::Inconsistent(format!(
                "event {q} has cluster number {cid} of {nc}"
            )));
        };
        list.push(q);
    }
    let mut s = String::new();
    for k in 0..c.size.len() {
        if (c.size[k] as usize) < nbranch_min {
            continue;
        }
        let _ = writeln!(
            s,
            "{}{}{}{}{}{}",
            i(k as i64 + 1, 8),
            i(c.size[k], 8),
            f(c.lat[k], 10, 5),
            f(c.lon[k], 11, 5),
            f(c.depth[k], 8, 3),
            f(c.time_offset[k], 8, 3)
        );
        for &q in &members[k] {
            let mut d = date_fields(e.time[q]);
            d[0] = i(calendar(e.time[q]).year, 5);
            let _ = writeln!(
                s,
                "{}{}{}{}{}{}{}{}{}",
                i(k as i64 + 1, 8),
                i(q as i64 + 1, 9),
                id_field(catalog.id[q], 10, q)?,
                f(catalog.mag[q], 6, 2),
                d.concat(),
                [f(e.lat[q], 10, 5), f(e.lon[q], 11, 5), f(e.depth[q], 8, 3)].concat(),
                [
                    f(e.x_km[q], 10, 4),
                    f(e.y_km[q], 10, 4),
                    f(e.z_km[q], 10, 4)
                ]
                .concat(),
                mad_fields(out, q, cfg),
                [
                    "  ".to_string(),
                    f(catalog.lat[q], 10, 5),
                    f(catalog.lon[q], 11, 5),
                    f(catalog.depth[q], 8, 3)
                ]
                .concat(),
            );
        }
    }
    Ok(s)
}

/// One event line of a cluster file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClusterMember {
    /// Cluster number.
    pub cluster: i64,
    /// Event serial number (1-based).
    pub qid: i64,
    /// Event ID.
    pub id: i64,
    /// Relocated latitude.
    pub lat: f64,
    /// Relocated longitude.
    pub lon: f64,
    /// Relocated depth.
    pub depth: f64,
    /// East, north and depth offsets from the centroid (km).
    pub xyz: [f64; 3],
    /// Catalog depth (km, as in the input event list).
    pub depth_cat: f64,
}

/// One header line of a cluster file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClusterHeader {
    /// Cluster number.
    pub cluster: i64,
    /// Number of events.
    pub size: i64,
    /// Centroid latitude.
    pub lat: f64,
    /// Centroid longitude.
    pub lon: f64,
    /// Centroid depth.
    pub depth: f64,
    /// Centroid time offset.
    pub time_offset: f64,
}

/// Contents of a cluster file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClusterFile {
    /// Cluster headers.
    pub clusters: Vec<ClusterHeader>,
    /// Event lines.
    pub members: Vec<ClusterMember>,
}

const CLUST_HEAD: [Descriptor; 6] = [I8, I8, LAT, LON, F8, F8];
#[rustfmt::skip]
const CLUST_EVENT: [Descriptor; 23] = [
    I8, (9, 0), (10, 0), (6, 2), (5, 0), (3, 0), (3, 0), (3, 0), (3, 0), (7, 3), LAT, LON, F8,
    (10, 4), (10, 4), (10, 4), F8, F8, F8, (2, 0), LAT, LON, F8,
];

/// Parse a cluster file (see [`format_clusters`]). Each header must be
/// followed by as many event lines of its cluster as its size.
pub fn parse_clusters(text: &str, path: &str) -> Result<ClusterFile> {
    let mut c = ClusterFile::default();
    // The current header's cluster, size and event lines still expected.
    let mut open: Option<(i64, i64)> = None;
    let mut left = 0i64;
    let unfinished = |ln: usize, (cluster, size): (i64, i64), left: i64| {
        GrowClustError::parse(
            path,
            ln,
            format!(
                "cluster {cluster} has {size} events but {} event lines",
                size - left
            ),
        )
    };
    let mut last_line = 0;
    for r in records(text) {
        if r.is_blank() {
            continue;
        }
        let ln = r.number();
        last_line = ln;
        let header = r.end() <= width(&CLUST_HEAD);
        let fields: &[Descriptor] = if header { &CLUST_HEAD } else { &CLUST_EVENT };
        let v = Fields::complete(r, fields, path)?;
        let int = |k: usize| v.int(k);
        let real = |k: usize| v.real(k);
        if header {
            if let Some(h) = open.filter(|_| left > 0) {
                return Err(unfinished(ln, h, left));
            }
            let (cluster, size) = (int(0)?, int(1)?);
            if size < 0 {
                return Err(GrowClustError::parse(path, ln, "negative cluster size"));
            }
            (open, left) = (Some((cluster, size)), size);
            c.clusters.push(ClusterHeader {
                cluster,
                size,
                lat: real(2)?,
                lon: real(3)?,
                depth: real(4)?,
                time_offset: real(5)?,
            });
        } else {
            let cluster = int(0)?;
            match open {
                Some((current, _)) if left > 0 && cluster == current => left -= 1,
                Some((current, _)) if left > 0 => {
                    return Err(GrowClustError::parse(
                        path,
                        ln,
                        format!(
                            "event line of cluster {cluster} under the header of cluster {current}"
                        ),
                    ));
                }
                _ => {
                    return Err(GrowClustError::parse(
                        path,
                        ln,
                        "event line beyond its cluster's size, or before any header",
                    ));
                }
            }
            c.members.push(ClusterMember {
                cluster,
                qid: int(1)?,
                id: int(2)?,
                lat: real(10)?,
                lon: real(11)?,
                depth: real(12)?,
                xyz: [real(13)?, real(14)?, real(15)?],
                depth_cat: real(22)?,
            });
        }
    }
    match open {
        Some(h) if left > 0 => Err(unfinished(last_line, h, left)),
        _ => Ok(c),
    }
}

/// Format the bootstrap file (`fout_boot`): `(i8, i6)` with `nq nboot`,
/// then per event a summary line `(i8, i10, f10.5, f11.5, f8.3, 2i8, f7.2,
/// 2i8, f10.5, f11.5, f8.3, 6f8.3)` and one line per resample `(f10.5, x,
/// f11.5, x, f8.5, x, i8, x, i8)`. NaN MAD and SE values are written as
/// `cfg.mad_nan` and `cfg.se_nan`. `None` without bootstrap.
pub fn format_bootstrap(catalog: &EventList, out: &Output, cfg: &Config) -> Result<Option<String>> {
    check_len(catalog, out)?;
    let Some(b) = &out.bootstrap else {
        return Ok(None);
    };
    let e = &out.events;
    let nq = catalog.len();
    let per_sample = [
        b.lat.len(),
        b.lon.len(),
        b.depth.len(),
        b.cluster.len(),
        b.cluster_size.len(),
    ];
    let per_event = [
        b.size_mean.len(),
        b.size_min.len(),
        b.size_max.len(),
        b.lat_mean.len(),
        b.lon_mean.len(),
        b.depth_mean.len(),
    ];
    if per_sample
        .iter()
        .any(|&l| Some(l) != nq.checked_mul(b.nboot))
        || per_event.iter().any(|&l| l != nq)
    {
        return Err(GrowClustError::Inconsistent(
            "bootstrap arrays do not match nboot and the catalog".into(),
        ));
    }
    let mut s = format!("{}{}\n", i(nq as i64, 8), i(b.nboot as i64, 6));
    for q in 0..nq {
        let _ = writeln!(
            s,
            "{}{}{}{}{}{}{}{}",
            i(q as i64 + 1, 8),
            id_field(catalog.id[q], 10, q)?,
            [f(e.lat[q], 10, 5), f(e.lon[q], 11, 5), f(e.depth[q], 8, 3)].concat(),
            [i(e.cluster[q], 8), i(e.cluster_size[q], 8)].concat(),
            [
                f(b.size_mean[q], 7, 2),
                i(b.size_min[q], 8),
                i(b.size_max[q], 8)
            ]
            .concat(),
            [
                f(b.lat_mean[q], 10, 5),
                f(b.lon_mean[q], 11, 5),
                f(b.depth_mean[q], 8, 3)
            ]
            .concat(),
            mad_fields(out, q, cfg),
            [e.se_h[q], e.se_z[q], e.se_t[q]]
                .map(|x| f(or(x, cfg.se_nan), 8, 3))
                .concat(),
        );
        for k in 0..b.nboot {
            let j = k * nq + q;
            let _ = writeln!(
                s,
                "{} {} {} {} {}",
                f(b.lat[j], 10, 5),
                f(b.lon[j], 11, 5),
                f(b.depth[j], 8, 5),
                i(b.cluster[j], 8),
                i(b.cluster_size[j], 8)
            );
        }
    }
    Ok(Some(s))
}

/// Contents of a bootstrap file. Per-event columns have `nq` entries;
/// per-resample columns are row-major `(nq, nboot)` as in the file (entry
/// `q * nboot + b`). Fields printed as asterisks read as NaN (real) or
/// are an error (integer).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BootstrapFile {
    /// Number of events.
    pub nq: usize,
    /// Number of resamples.
    pub nboot: usize,
    /// Event ID.
    pub id: Vec<i64>,
    /// Relocated latitude, longitude and depth.
    pub location: Vec<[f64; 3]>,
    /// Cluster number and size.
    pub cluster: Vec<[i64; 2]>,
    /// Mean cluster size over the resamples.
    pub size_mean: Vec<f64>,
    /// Minimum and maximum cluster size over the resamples.
    pub size_range: Vec<[i64; 2]>,
    /// Bootstrap mean `[lat, lon, depth]`.
    pub mean: Vec<[f64; 3]>,
    /// `[mad_h, mad_z, mad_t, se_h, se_z, se_t]`.
    pub errors: Vec<[f64; 6]>,
    /// Resampled `[lat, lon, depth]`.
    pub samples: Vec<[f64; 3]>,
    /// Resampled cluster number.
    pub sample_cluster: Vec<i64>,
    /// Resampled cluster size.
    pub sizes: Vec<i64>,
}

const BOOT_HEAD: [Descriptor; 2] = [I8, (6, 0)];
#[rustfmt::skip]
const BOOT_EVENT: [Descriptor; 19] = [
    I8, (10, 0), LAT, LON, F8, I8, I8, (7, 2), I8, I8, LAT, LON, F8, F8, F8, F8, F8, F8, F8,
];
#[rustfmt::skip]
const BOOT_SAMPLE: [Descriptor; 9] = [
    LAT, (1, 0), LON, (1, 0), (8, 5), (1, 0), I8, (1, 0), I8,
];

/// The columns that `fields` take.
fn width(fields: &[Descriptor]) -> usize {
    fields.iter().map(|f| f.0).sum()
}

/// Fixed-column fields of one line of a file, with typed accessors.
struct Fields<'a> {
    record: Record<'a>,
    /// First and last column of each field, and its decimals.
    at: Vec<(usize, usize, i32)>,
    path: &'a str,
}

impl<'a> Fields<'a> {
    fn new(record: Record<'a>, fields: &[Descriptor], path: &'a str) -> Self {
        let mut end = 0;
        let at = fields
            .iter()
            .map(|&(w, d)| {
                end += w;
                (end + 1 - w, end, d)
            })
            .collect();
        Self { record, at, path }
    }

    /// The fields of a line that reaches the end of its last field: the
    /// writers right-justify every value in its field, so a shorter line
    /// is cut off (its missing columns would read as blanks, which Fortran
    /// reads as zeros: a cut-off 6.720 would read as 6.7).
    fn complete(record: Record<'a>, fields: &[Descriptor], path: &'a str) -> Result<Self> {
        let (len, end) = (record.end(), width(fields));
        let v = Self::new(record, fields, path);
        if len < end {
            return Err(v.error(format!(
                "line ends at column {len}, before column {end}, the end of its last field"
            )));
        }
        Ok(v)
    }

    fn error(&self, why: String) -> GrowClustError {
        GrowClustError::parse(self.path, self.record.number(), why)
    }

    /// The text of field `k`, with its blanks.
    fn raw(&self, k: usize) -> &'a str {
        self.record.raw(self.at[k].0, self.at[k].1)
    }

    fn bad(&self, k: usize, what: &str) -> GrowClustError {
        let (a, b, _) = self.at[k];
        self.error(format!("columns {a}-{b}: bad {what} {:?}", self.raw(k)))
    }

    fn int(&self, k: usize) -> Result<i64> {
        fixed_int(&self.record, self.at[k].0, self.at[k].1).ok_or_else(|| self.bad(k, "integer"))
    }

    /// A real field; asterisks (a value that did not fit) and gfortran's
    /// NaN read as NaN.
    fn real(&self, k: usize) -> Result<f64> {
        let t = self.raw(k).trim();
        if (!t.is_empty() && t.bytes().all(|c| c == b'*')) || t.eq_ignore_ascii_case("nan") {
            return Ok(f64::NAN);
        }
        let (a, b, d) = self.at[k];
        fixed_real(&self.record, a, b, d).ok_or_else(|| self.bad(k, "number"))
    }
}

/// Parse a bootstrap file (fixed columns, see [`format_bootstrap`]).
pub fn parse_bootstrap(text: &str, path: &str) -> Result<BootstrapFile> {
    let mut rows = records(text).filter(|r| !r.is_blank());
    let mut next = |what: &str| {
        rows.next()
            .ok_or_else(|| GrowClustError::parse(path, 0, format!("file ends before {what}")))
    };
    let h = Fields::new(next("the header")?, &BOOT_HEAD, path);
    let count = |k: usize| usize::try_from(h.int(k)?).map_err(|_| h.error("negative count".into()));
    let (nq, nboot) = (count(0)?, count(1)?);
    let mut b = BootstrapFile {
        nq,
        nboot,
        ..BootstrapFile::default()
    };
    for _ in 0..nq {
        let v = Fields::new(next("an event line")?, &BOOT_EVENT, path);
        b.id.push(v.int(1)?);
        b.location.push([v.real(2)?, v.real(3)?, v.real(4)?]);
        b.cluster.push([v.int(5)?, v.int(6)?]);
        b.size_mean.push(v.real(7)?);
        b.size_range.push([v.int(8)?, v.int(9)?]);
        b.mean.push([v.real(10)?, v.real(11)?, v.real(12)?]);
        b.errors.push([
            v.real(13)?,
            v.real(14)?,
            v.real(15)?,
            v.real(16)?,
            v.real(17)?,
            v.real(18)?,
        ]);
        for _ in 0..nboot {
            let v = Fields::new(next("a resample line")?, &BOOT_SAMPLE, path);
            b.samples.push([v.real(0)?, v.real(2)?, v.real(4)?]);
            b.sample_cluster.push(v.int(6)?);
            b.sizes.push(v.int(8)?);
        }
    }
    Ok(b)
}

/// Names of the files shown in the log header.
#[derive(Clone, Debug, Default)]
pub struct LogNames {
    /// Control file, event list, station list, xcor file, velocity model,
    /// P table, S table, catalog, cluster, log and bootstrap files.
    pub files: [String; 11],
}

/// Format the log file (`fout_log`): run parameters, the GrowLog of
/// cluster mergers and the run summary.
pub fn format_log(names: &LogNames, cfg: &Config, out: &Output) -> String {
    let n = &names.files;
    let mut s = String::new();
    let mut w = |line: String| {
        s.push_str(&line);
        s.push('\n');
    };
    w(" ************************ Input files ************************".into());
    for (label, k) in [
        ("control file", 0),
        ("event list", 1),
        ("station list", 2),
        ("xcordat file", 3),
        ("velocity mdl", 4),
    ] {
        w(format!(" {label:>17}:   {}", n[k]));
    }
    w(" ******************** Travel Time Tables *********************".into());
    w(format!(" {:>17}:   {}", "P-phase", n[5]));
    w(format!(" {:>17}:   {}", "S-phase", n[6]));
    w(" *********************** Output files ************************".into());
    for (label, k) in [
        ("catalog file", 7),
        ("cluster file", 8),
        ("log file", 9),
        ("bootstrap file", 10),
    ] {
        w(format!(" {label:>17}:   {}", n[k]));
    }
    w(" **************** GROWCLUST Run Parameters *******************".into());
    w(format!(
        "{:>56}{}",
        " (min rxcor value for evpair similarity coeff.): rmin =",
        f(cfg.rmin, 6, 2)
    ));
    w(format!(
        "{:>56}{}",
        " (max sta. dist for evpair similarity coeff.): delmax =",
        f(cfg.delmax, 6, 1)
    ));
    w(format!(
        "{:>56}{}",
        " (max rms residual to join clusters): rmsmax =",
        f(cfg.rmsmax, 6, 2)
    ));
    w(format!(
        "{:>56}{}",
        " (num. bootstrap uncertainty iterations): nboot =",
        i(cfg.nboot as i64, 6)
    ));
    w(" **************** Auxiliary Run Parameters *******************".into());
    w(format!(
        "{:>56}{}",
        " max catalog dist to join clusters: ",
        f(cfg.distmax, 6, 2)
    ));
    w(format!(
        "{:>56}{}",
        " max relocated dist to join clusters: ",
        f(cfg.distmax2, 6, 2)
    ));
    w(format!(
        "{:>56}{}",
        " min number in cluster to apply shift test: ",
        i(cfg.nclustshiftmin as i64, 6)
    ));
    w(format!(
        "{:>56}{}",
        " max permitted horizontal cluster shifts: ",
        f(cfg.hshiftmax, 6, 2)
    ));
    w(format!(
        "{:>56}{}",
        " max permitted vertical cluster shifts: ",
        f(cfg.vshiftmax, 6, 2)
    ));
    w(format!(
        "{:>56}{}",
        " max median absolute residual to join clusters: ",
        f(cfg.rmedmax, 6, 2)
    ));
    w(" *************************************************************".into());
    w("  ".into());
    w(" *************************************   Cluster GrowLog   ****************************************".into());
    w("  ".into());
    w("   CID1   CID2    NB1   NB2   CID    NB NPR NDT   dLATC     dLONC     dDEPC     dDISTC   RMSC  RMEDC".into());
    let m = &out.merges;
    for k in 0..m.len() {
        let c1 = m.event1[k] + 1;
        w(format!(
            "{}{}{}{}{}{}{}{}{}{}{}{}{}{}",
            i(c1, 7),
            i(m.event2[k] + 1, 7),
            i(m.size1[k], 6),
            i(m.size2[k], 6),
            i(c1, 7),
            i(m.size1[k] + m.size2[k], 6),
            i(m.n_pairs[k], 3),
            i(m.n_dt[k], 4),
            f(m.dlat[k], 10, 5),
            f(m.dlon[k], 10, 5),
            f(m.ddep[k], 10, 5),
            f(m.distance[k], 10, 5),
            f(m.rms[k], 7, 2),
            f(m.rmed[k], 7, 2)
        ));
    }
    let sm = &out.summary;
    w(" **************************************************************************************************".into());
    w("  ".into());
    w(" ************************************  GROWCLUST Run Summary  *************************************".into());
    w("  ".into());
    let int_line = |label: &str, v: usize| format!("{label:>55}{}", i(v as i64, 10));
    let real_line = |label: &str, v: f64| format!("{label:>55}{}", f(v, 10, 4));
    w(int_line("Number of catalog events: ", sm.n_events));
    w(int_line("Number of relocated events: ", sm.n_relocated));
    w(int_line("Number of input event pairs: ", sm.n_pairs));
    w(int_line("Number of event pairs used: ", sm.n_pairs_used));
    w(int_line(
        "Number of xcor data used (total, P+S): ",
        sm.n_dt_p + sm.n_dt_s,
    ));
    w(int_line("Number of xcor data used (P-phase): ", sm.n_dt_p));
    w(real_line(
        "RMS differential time residual (P-phase): ",
        sm.rms_p,
    ));
    w(real_line(
        "Mean (signed) differential time residual (P-phase): ",
        sm.mean_res_p,
    ));
    w(int_line("Number of xcor data used (S-phase): ", sm.n_dt_s));
    w(real_line(
        "RMS differential time residual (S-phase): ",
        sm.rms_s,
    ));
    w(real_line(
        "Mean (signed) differential time residual (S-phase): ",
        sm.mean_res_s,
    ));
    w("  ".into());
    for (k, lim) in [2, 5, 10, 20, 50, 100].iter().enumerate() {
        w(format!(
            "{:>55}{}",
            format!("Number of clusters with >= {lim:>3} events: "),
            i(sm.n_clusters_min[k] as i64, 9)
        ));
    }
    s
}

/// Format a travel-time table in the original's text layout.
pub fn format_table(t: &TravelTimeTable, model_name: &str) -> String {
    let mut s = String::new();
    let name: String = model_name.chars().take(20).collect();
    let _ = writeln!(
        s,
        "From deptable, file= {name:<20} iw ={} pmin={} pmax={} nray={}",
        i(t.phase.code(), 2),
        f(0.0, 8, 5),
        f(t.pmax, 8, 5),
        i(t.n_rays as i64, 6)
    );
    let _ = writeln!(s, "{}{}", i(t.n_del() as i64, 5), i(t.n_dep() as i64, 5));
    s.push_str("        ");
    for d in &t.depth {
        s.push_str(&f_sep(*d, 9, 1));
    }
    s.push('\n');
    for ix in 0..t.n_del() {
        s.push_str(&f_sep(t.distance[ix], 9, 4));
        for iz in 0..t.n_dep() {
            s.push_str(&f_sep(t.at(ix, iz), 9, 4));
        }
        s.push('\n');
    }
    s
}

/// Parse a travel-time table written by [`format_table`] or the original.
pub fn parse_table(text: &str, path: &str) -> Result<TravelTimeTable> {
    let lines: Vec<&str> = lines(text).collect();
    let bad = |ln: usize, why: &str| GrowClustError::parse(path, ln, why.to_string());
    if lines.len() < 3 {
        return Err(bad(0, "too short for a travel-time table"));
    }
    let head = lines[0];
    let after = |key: &str| {
        head.find(key)
            .map(|p| &head[p + key.len()..])
            .and_then(|r| items(r).first().map(|s| s.to_string()))
    };
    let phase = match after("iw =").as_deref().and_then(parse_int) {
        Some(2) => Phase::S,
        _ => Phase::P,
    };
    let pmax = after("pmax=")
        .as_deref()
        .and_then(constant)
        .unwrap_or(f64::NAN);
    let n_rays = after("nray=").as_deref().and_then(parse_int).unwrap_or(0) as usize;
    let dims: Vec<usize> = items(lines[1])
        .iter()
        .filter_map(|s| parse_int(s))
        .map(|v| v.max(0) as usize)
        .collect();
    if dims.len() < 2 {
        return Err(bad(2, "missing table dimensions"));
    }
    let (ndel, ndep) = (dims[0], dims[1]);
    let depth: Vec<f64> = items(lines[2]).iter().filter_map(|s| constant(s)).collect();
    if depth.len() != ndep || lines.len() < 3 + ndel {
        return Err(bad(3, "table size does not match its header"));
    }
    let mut distance = Vec::with_capacity(ndel);
    let mut time = Vec::with_capacity(ndel * ndep);
    for (k, l) in lines[3..3 + ndel].iter().enumerate() {
        let v: Vec<f64> = items(l)
            .iter()
            .map(|s| constant(s).ok_or_else(|| bad(k + 4, "bad number")))
            .collect::<Result<_>>()?;
        if v.len() != ndep + 1 {
            return Err(bad(k + 4, "wrong number of columns"));
        }
        distance.push(v[0]);
        time.extend_from_slice(&v[1..]);
    }
    let t = TravelTimeTable {
        distance,
        depth,
        time,
        phase,
        pmax,
        n_rays,
    };
    t.validate()?;
    Ok(t)
}

/// Format the interpolated velocity model (`fout_vzfine`), `(f10.3, 2f8.4)`.
pub fn format_fine_model(m: &FineModel) -> String {
    let mut s = String::new();
    for k in 0..m.depth.len() {
        let _ = writeln!(
            s,
            "{}{}{}",
            f_sep(m.depth[k], 10, 3),
            f_sep(m.vp[k], 8, 4),
            f_sep(m.vs[k], 8, 4)
        );
    }
    s
}

/// Parse an interpolated velocity model (`depth vp vs` per line), e.g. the
/// `fout_vzfine` file written by the original.
pub fn parse_fine_model(text: &str, path: &str) -> Result<FineModel> {
    let mut m = FineModel {
        depth: Vec::new(),
        vp: Vec::new(),
        vs: Vec::new(),
        zmin: 0.0,
        zmax: 0.0,
    };
    for r in records(text) {
        if r.is_blank() {
            continue;
        }
        let v: Vec<f64> = items(r.line()).iter().filter_map(|s| constant(s)).collect();
        if v.len() < 3 {
            return Err(GrowClustError::parse(
                path,
                r.number(),
                "expected depth, vp and vs",
            ));
        }
        m.depth.push(v[0]);
        m.vp.push(v[1]);
        m.vs.push(v[2]);
    }
    if m.depth.is_empty() {
        return Err(GrowClustError::parse(path, 0, "empty model"));
    }
    m.zmin = m.depth[0];
    m.zmax = m.depth[m.depth.len() - 1];
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::{Bootstrap, Clusters, Merges, RelocatedEvents, Summary};
    use crate::time::epoch_seconds;

    fn cfg(nbranch_min: usize) -> Config {
        Config {
            nbranch_min,
            ..Config::default()
        }
    }

    /// Each descriptor's decimals are implied in digits without a point,
    /// as gfortran reads the original's formats, and an error names the
    /// columns.
    #[test]
    fn implied_decimals() {
        let record = |fields: &[Descriptor], text: &dyn Fn(Descriptor) -> String| {
            fields
                .iter()
                .map(|&f| format!("{:>w$}", text(f), w = f.0))
                .collect::<String>()
        };
        // 1 in an integer field, 1234 in a real one, or 12D2 (the same).
        let plain = |f: Descriptor| match f {
            (w, 0) => if w > 2 { "1" } else { "" }.to_string(),
            _ => "1234".to_string(),
        };
        let exponent = |f: Descriptor| plain(f).replace("1234", "12D2");
        let real = |d: i32| 1234.0 / 10f64.powi(d);
        let c = parse_catalog(&record(&CAT, &plain), "c").unwrap();
        assert_eq!(
            (c.lat[0], c.depth[0], c.mag[0]),
            (real(5), real(3), real(2))
        );
        assert_eq!(
            (c.rms_p[0], c.mad_t[0], c.lon_cat[0]),
            (real(2), real(3), real(5))
        );
        let c = parse_catalog(&record(&CAT, &exponent), "c").unwrap();
        assert_eq!((c.lat[0], c.mag[0]), (1200.0 / 1e5, 12.0));
        let text = format!(
            "{}\n{}\n",
            record(&CLUST_HEAD, &plain),
            record(&CLUST_EVENT, &plain)
        );
        let c = parse_clusters(&text, "c").unwrap();
        assert_eq!(
            (c.clusters[0].lon, c.clusters[0].time_offset),
            (real(5), real(3))
        );
        assert_eq!((c.members[0].lat, c.members[0].xyz[0]), (real(5), real(4)));
        let text = format!(
            "       1     1\n{}\n{}\n",
            record(&BOOT_EVENT, &plain),
            record(&BOOT_SAMPLE, &plain)
        );
        let b = parse_bootstrap(&text, "b").unwrap();
        assert_eq!((b.size_mean[0], b.errors[0][5]), (real(2), real(3)));
        assert_eq!(b.samples[0], [real(5); 3]);
        let bad = record(&CAT, &plain).replacen("   1234", "   12x4", 1);
        let e = parse_catalog(&bad, "c").unwrap_err().to_string();
        assert!(e.contains("columns 17-23: bad number \"   12x4\""), "{e}");
    }

    fn catalog() -> EventList {
        let t0 = epoch_seconds(2019, 12, 31, 23, 59, 58.5);
        EventList {
            id: vec![11, 22, 33],
            time: vec![t0, t0 + 10.0, t0 + 20.25],
            lat: vec![39.6, 39.61, 39.62],
            lon: vec![-119.6, -119.61, -119.62],
            depth: vec![5.0, 6.0, 7.0],
            mag: vec![1.0, 2.5, 0.3],
        }
    }

    fn output(nboot: usize) -> Output {
        let c = catalog();
        let n = 3;
        let v = |a: f64| (0..n).map(|k| a + 0.001 * k as f64).collect::<Vec<f64>>();
        let events = RelocatedEvents {
            event_index: vec![0, 1, 2],
            lat: c.lat.iter().map(|x| x + 0.001).collect(),
            lon: c.lon.clone(),
            depth: c.depth.iter().map(|x| x + 0.5).collect(),
            time: c.time.iter().map(|t| t + 0.012).collect(),
            time_offset: vec![0.012; n],
            cluster: vec![1, 1, 2],
            cluster_size: vec![2, 2, 1],
            x_km: v(0.1),
            y_km: v(-0.2),
            z_km: v(0.3),
            n_pairs: vec![1, 1, 0],
            n_dt_p: vec![5, 5, 0],
            n_dt_s: vec![4, 4, 0],
            rms: v(0.01),
            rms_p: v(0.02),
            rms_s: v(0.03),
            mad_h: v(0.004),
            mad_z: v(0.005),
            mad_t: v(0.006),
            se_h: v(0.007),
            se_z: v(0.008),
            se_t: v(0.009),
        };
        let bootstrap = (nboot > 0).then(|| Bootstrap {
            nboot,
            lat: (0..n * nboot).map(|k| 39.6 + 1e-4 * k as f64).collect(),
            lon: vec![-119.6; n * nboot],
            depth: vec![5.5; n * nboot],
            time_offset: vec![0.0; n * nboot],
            cluster: vec![1; n * nboot],
            cluster_size: (0..n * nboot).map(|k| (k % 3) as i64 + 1).collect(),
            size_mean: vec![1.5; n],
            size_min: vec![1; n],
            size_max: vec![2; n],
            lat_mean: c.lat.clone(),
            lon_mean: c.lon.clone(),
            depth_mean: c.depth.clone(),
        });
        Output {
            events,
            clusters: Clusters {
                size: vec![2, 1],
                lat: vec![39.605, 39.62],
                lon: vec![-119.605, -119.62],
                depth: vec![6.0, 7.5],
                time_offset: vec![0.0, 0.0],
            },
            merges: Merges {
                event1: vec![0],
                event2: vec![1],
                cluster: vec![1],
                size1: vec![1],
                size2: vec![1],
                n_pairs: vec![1],
                n_dt: vec![9],
                dlat: vec![0.001],
                dlon: vec![-0.002],
                ddep: vec![0.3],
                distance: vec![1.2],
                rms: vec![0.02],
                rmed: vec![0.01],
            },
            summary: Summary {
                n_events: 3,
                n_relocated: 2,
                n_pairs: 1,
                n_pairs_used: 1,
                n_dt_p: 5,
                n_dt_s: 4,
                rms_p: 0.02,
                rms_s: 0.03,
                mean_res_p: 0.0,
                mean_res_s: 0.001,
                n_clusters_min: [1, 0, 0, 0, 0, 0],
            },
            bootstrap,
            datum_km: 0.0,
            warnings: Vec::new(),
        }
    }

    #[test]
    fn catalog_round_trip() {
        let (c, o) = (catalog(), output(0));
        let text = format_catalog(&c, &o, &cfg(1)).unwrap();
        // fixed columns: 4+4*3+7+10+10+11+8+6+3*8+3*6+2*6+3*8+2+10+11+8
        assert_eq!(text.lines().next().unwrap().len(), 177);
        let p = parse_catalog(&format!("{text}\n"), "cat").unwrap();
        assert_eq!(p.id, c.id);
        assert_eq!(p.cluster, o.events.cluster);
        assert_eq!(p.n_dt_s, o.events.n_dt_s);
        assert_eq!(p.qid, vec![1, 2, 3]);
        for k in 0..3 {
            assert!((p.time[k] - o.events.time[k]).abs() < 6e-4);
            assert!((p.lat[k] - o.events.lat[k]).abs() < 6e-6);
            assert!((p.depth_cat[k] - c.depth[k]).abs() < 6e-4);
            assert!((p.mad_t[k] - o.events.mad_t[k]).abs() < 6e-4);
        }
        // the date rolls over the year correctly
        assert!(text.starts_with("2019 12 31 23 59 58.512"));
        assert!(
            text.lines()
                .nth(1)
                .unwrap()
                .starts_with("2020  1  1  0  0  8.512")
        );
        let mut bad = text.clone();
        bad.replace_range(30..34, "abcd");
        assert!(matches!(
            parse_catalog(&bad, "cat"),
            Err(GrowClustError::Parse { .. })
        ));
        // a line cut off inside its last field (whose missing columns
        // would read as zeros)
        let first = text.lines().next().unwrap();
        assert_eq!(first.len(), 177);
        let err = parse_catalog(&first[..176], "cat").unwrap_err().to_string();
        assert!(
            err.contains("line ends at column 176, before column 177"),
            "{err}"
        );
        assert_eq!(parse_catalog(first, "cat").unwrap().id, [c.id[0]]);
        // gfortran's NaN in a real field (a missing magnitude)
        let nan = format!("{}   NaN{}", &first[..62], &first[68..]);
        assert!(parse_catalog(&nan, "cat").unwrap().mag[0].is_nan());
        assert!(parse_catalog("2015  3 29\n", "cat").is_err());
        let mut short = o.clone();
        short.events.se_t.pop();
        assert!(matches!(
            format_catalog(&c, &short, &cfg(1)),
            Err(GrowClustError::LengthMismatch { name: "se_t", .. })
        ));
        assert!(format_catalog(&EventList::default(), &o, &cfg(1)).is_err());
    }

    #[test]
    fn writers_use_sentinels_and_reject_wide_ids() {
        let (mut c, mut o) = (catalog(), output(3));
        o.events.rms_s[2] = f64::NAN;
        o.events.mad_z[1] = f64::NAN;
        o.events.se_t[0] = f64::NAN;
        let k = Config {
            rms_nan: -9.0,
            mad_nan: -8.0,
            se_nan: -7.0,
            ..Config::default()
        };
        let cat = parse_catalog(&format_catalog(&c, &o, &k).unwrap(), "cat").unwrap();
        assert_eq!((cat.rms_s[2], cat.mad_z[1]), (-9.0, -8.0));
        let boot = parse_bootstrap(&format_bootstrap(&c, &o, &k).unwrap().unwrap(), "b").unwrap();
        assert_eq!((boot.errors[1][1], boot.errors[0][5]), (-8.0, -7.0));
        let cl = format_clusters(&c, &o, &k).unwrap();
        assert!(cl.contains("  -8.000"));
        // IDs: 10 characters at most (the original's i10 fields)
        c.id[1] = 9_999_999_999;
        assert!(format_catalog(&c, &o, &k).is_ok());
        c.id[1] = 10_000_000_000;
        for r in [
            format_catalog(&c, &o, &k).err(),
            format_clusters(&c, &o, &k).err(),
            format_bootstrap(&c, &o, &k).err(),
        ] {
            assert!(
                matches!(r, Some(GrowClustError::InvalidInput { index: 1, .. })),
                "{r:?}"
            );
        }
        c.id[1] = -1_000_000_000;
        assert!(format_catalog(&c, &o, &k).is_err());
        // a date beyond year 9999 does not read back
        let mut late = o.clone();
        late.events.time[0] = epoch_seconds(10_000, 1, 1, 0, 0, 0.0);
        c.id[1] = 1;
        let text = format_catalog(&c, &late, &k).unwrap();
        assert!(parse_catalog(&text, "cat").is_err());
    }

    #[test]
    fn cluster_file_round_trip() {
        let (c, o) = (catalog(), output(0));
        let all = parse_clusters(&format_clusters(&c, &o, &cfg(1)).unwrap(), "cl").unwrap();
        assert_eq!(all.clusters.len(), 2);
        assert_eq!(all.members.len(), 3);
        assert_eq!((all.clusters[0].cluster, all.clusters[0].size), (1, 2));
        assert_eq!(
            (
                all.members[2].cluster,
                all.members[2].qid,
                all.members[2].id
            ),
            (2, 3, 33)
        );
        assert!((all.members[1].xyz[2] - 0.301).abs() < 1e-9);
        assert!((all.members[1].depth_cat - 6.0).abs() < 1e-9);
        assert!((all.clusters[1].depth - 7.5).abs() < 1e-9);
        // clusters smaller than nbranch_min are left out
        let big = parse_clusters(&format_clusters(&c, &o, &cfg(2)).unwrap(), "cl").unwrap();
        assert_eq!(big.clusters.len(), 1);
        assert_eq!(big.members.len(), 2);
        let mut bad = o.clone();
        bad.events.cluster[2] = 3;
        assert!(matches!(
            format_clusters(&c, &bad, &cfg(1)),
            Err(GrowClustError::Inconsistent(_))
        ));
        bad.events.cluster[2] = 0;
        assert!(format_clusters(&c, &bad, &cfg(1)).is_err());
        let mut bad = o.clone();
        bad.clusters.lat.pop();
        assert!(format_clusters(&c, &bad, &cfg(1)).is_err());
        assert!(parse_clusters("       1       x\n", "cl").is_err());
        // cut-off header and event lines
        let text = format_clusters(&c, &o, &cfg(1)).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        let (head, event) = (lines[0], lines[1]);
        let size = parse_clusters(&text, "cl").unwrap().clusters[0].size as usize;
        let first = lines[..=size].join("\n");
        assert_eq!(parse_clusters(&first, "cl").unwrap().members.len(), size);
        let cut = |k: usize| {
            let mut l = lines[..=size].to_vec();
            let short = &l[k][..l[k].len() - 1];
            l[k] = short;
            parse_clusters(&l.join("\n"), "cl").unwrap_err().to_string()
        };
        assert!(cut(0).contains("before column 53"), "{}", cut(0));
        assert!(cut(1).contains("before column 171"), "{}", cut(1));
        // headers out of place: one without its events, events before any
        // header or beyond the header's size, under another cluster
        let err = parse_clusters(head, "cl").unwrap_err().to_string();
        assert!(
            err.contains(&format!("has {size} events but 0 event lines")),
            "{err}"
        );
        let err = parse_clusters(&[head, head].join("\n"), "cl").unwrap_err();
        assert!(err.to_string().contains("but 0 event lines"), "{err}");
        let err = parse_clusters(event, "cl").unwrap_err().to_string();
        assert!(err.contains("before any header"), "{err}");
        let extra = [&lines[..=size], &[event]].concat().join("\n");
        assert!(parse_clusters(&extra, "cl").is_err());
        let other = format!("{:>8}{}", 99, &event[8..]);
        let err = parse_clusters(&[head, &other].join("\n"), "cl").unwrap_err();
        assert!(err.to_string().contains("of cluster 99 under"), "{err}");
        let negative = format!("{}{:>8}{}", &head[..8], -1, &head[16..]);
        let err = parse_clusters(&negative, "cl").unwrap_err();
        assert!(err.to_string().contains("negative cluster size"), "{err}");
        let text = format_clusters(&c, &o, &cfg(1)).unwrap();
        let line = text.lines().nth(1).unwrap().replace("33", "xx");
        let line = line.replacen("11", "x1", 1);
        assert!(parse_clusters(&line, "cl").is_err());
    }

    #[test]
    fn bootstrap_file_round_trip() {
        let c = catalog();
        let k = cfg(1);
        assert_eq!(format_bootstrap(&c, &output(0), &k).unwrap(), None);
        let o = output(4);
        let text = format_bootstrap(&c, &o, &k).unwrap().unwrap();
        assert_eq!(text.lines().count(), 1 + 3 * 5);
        let b = parse_bootstrap(&text, "boot").unwrap();
        assert_eq!((b.nq, b.nboot), (3, 4));
        assert_eq!(b.sizes.len(), 12);
        // the file is grouped by event; the arrays are row-major (nboot, nq)
        assert_eq!(b.sizes[..8], [1, 1, 1, 1, 2, 2, 2, 2]);
        assert_eq!(b.sample_cluster, vec![1; 12]);
        assert!((b.samples[1][0] - 39.6003).abs() < 1e-9);
        assert!((b.errors[2][5] - 0.011).abs() < 1e-9);
        assert!((b.mean[1][2] - 6.0).abs() < 1e-9);
        assert_eq!(
            (b.id[2], b.cluster[2], b.size_range[0]),
            (33, [2, 1], [1, 2])
        );
        assert_eq!(b.size_mean, vec![1.5; 3]);
        assert!((b.location[0][2] - 5.5).abs() < 1e-9);
        let mut bad = o.clone();
        bad.bootstrap.as_mut().unwrap().lat.pop();
        assert!(matches!(
            format_bootstrap(&c, &bad, &k),
            Err(GrowClustError::Inconsistent(_))
        ));
        let mut bad = o.clone();
        bad.bootstrap.as_mut().unwrap().depth_mean.pop();
        assert!(format_bootstrap(&c, &bad, &k).is_err());
        // malformed files
        let event = format!("{}\n", text.lines().nth(1).unwrap());
        for t in [
            "".to_string(),
            "       x     3\n".to_string(),
            "      -1     3\n".to_string(),
            "       1     1\n".to_string(),
            format!("       1     1\n{event}"),
            format!("       1     1\n{}", event.replacen("33", "3x", 1)),
            format!("       1     0\n{}", event.replace(" 0.009", " 0.0x9")),
            format!("       1     1\n{event}  39.60000 -119.60000 5.50000        x        1\n"),
        ] {
            assert!(parse_bootstrap(&t, "boot").is_err(), "{t:?}");
        }
    }

    #[test]
    fn bootstrap_file_with_full_width_fields() {
        // values that fill their fields: no blank separates them
        let (mut c, mut o) = (catalog(), output(1));
        c.id[0] = 1_234_567_890;
        o.events.cluster_size[0] = 1500;
        o.events.mad_h[0] = 1234.5;
        let b = o.bootstrap.as_mut().unwrap();
        b.size_mean[0] = 1500.0;
        b.size_max[0] = 12_345_678;
        b.depth[0] = 123.0;
        let text = format_bootstrap(&c, &o, &cfg(1)).unwrap().unwrap();
        assert!(text.contains("    15001500.00"), "{text}");
        let p = parse_bootstrap(&text, "boot").unwrap();
        assert_eq!(
            (p.id[0], p.cluster[0][1], p.size_range[0][1]),
            (1_234_567_890, 1500, 12_345_678)
        );
        assert_eq!((p.size_mean[0], p.errors[0][0]), (1500.0, 1234.5));
        // a resampled depth of 100 km or more does not fit f8.5
        assert!(p.samples[0][2].is_nan());
        assert!((p.samples[0][1] + 119.6).abs() < 1e-9);
    }

    #[test]
    fn log_lists_merges_and_summary() {
        let names = LogNames {
            files: std::array::from_fn(|k| format!("file{k}")),
        };
        let log = format_log(&names, &Config::default(), &output(0));
        assert!(!output(0).merges.is_empty());
        assert!(log.contains("   control file:   file0"));
        assert!(log.contains("bootstrap file:   file10"));
        assert!(log.contains("      1      2     1     1      1     2  1   9   0.00100  -0.00200   0.30000   1.20000   0.02   0.01"));
        assert!(log.contains("Number of relocated events:          2"));
        assert!(log.contains("RMS differential time residual (S-phase):     0.0300"));
        assert!(log.contains("Number of clusters with >=   2 events:         1"));
        assert!(log.contains("(max rms residual to join clusters): rmsmax =  0.20"));
    }

    #[test]
    fn table_round_trip_and_errors() {
        let t = TravelTimeTable {
            distance: vec![0.0, 2.0, 4.0],
            depth: vec![0.0, 1.0],
            time: vec![0.0, 0.2, 0.4, 0.45, 0.8, 0.82],
            phase: Phase::S,
            pmax: 0.31,
            n_rays: 10001,
        };
        let text = format_table(&t, "a_rather_long_model_file_name.txt");
        assert!(text.starts_with("From deptable, file= a_rather_long_model_ iw = 2 pmin= 0.00000 pmax= 0.31000 nray= 10001"));
        assert_eq!(parse_table(&text, "tt").unwrap(), t);
        let p = parse_table(&text.replace("iw = 2", "iw = 1"), "tt").unwrap();
        assert_eq!(p.phase, Phase::P);
        let lines: Vec<&str> = text.lines().collect();
        assert!(parse_table(&lines[..2].join("\n"), "tt").is_err());
        assert!(
            parse_table(
                &format!("{}\n   3\n{}", lines[0], lines[2..].join("\n")),
                "tt"
            )
            .is_err()
        );
        assert!(parse_table(&lines[..4].join("\n"), "tt").is_err());
        assert!(parse_table(&text.replace("0.8000", "0.8x00"), "tt").is_err());
        assert!(parse_table(&text.replace("   0.8200", ""), "tt").is_err());
    }

    #[test]
    fn fine_model_round_trip_and_errors() {
        let m = FineModel {
            depth: vec![0.0, 1.0, 2.5],
            vp: vec![4.0, 5.0, 6.0],
            vs: vec![2.3, 2.9, 3.5],
            zmin: 0.0,
            zmax: 2.5,
        };
        let text = format_fine_model(&m);
        assert_eq!(text.lines().next().unwrap(), "     0.000  4.0000  2.3000");
        let p = parse_fine_model(&format!("{text}\n"), "vz").unwrap();
        assert_eq!(
            (p.depth, p.vp, p.vs, p.zmin, p.zmax),
            (m.depth, m.vp, m.vs, 0.0, 2.5)
        );
        assert!(parse_fine_model("1 2\n", "vz").is_err());
        assert!(parse_fine_model("\n", "vz").is_err());
        // A full-width velocity stays separated (fuzz/growclust outputs).
        let wide = parse_fine_model("1 111 1\n", "vz").unwrap();
        let again = parse_fine_model(&format_fine_model(&wide), "vz").unwrap();
        assert_eq!(again.vp, vec![111.0]);
    }

    #[test]
    fn fine_model_file_rounds_interfaces_to_whole_metres() {
        // PORTING.md deviation 2: the original traces its rays from this
        // file, so interfaces 661.25 m and 2501.25 m below the datum are
        // traced at 661 m and 2501 m; the port traces the model in memory.
        use crate::velocity::{TravelTimeTables, VelocityModel};
        let depth = [0.0, 0.66125, 0.66125, 2.50125, 2.50125, 30.0];
        let vp = [4.3, 4.3, 4.4, 4.4, 6.2, 6.2];
        let vs = [2.19, 2.19, 2.53, 2.53, 3.56, 3.56];
        let config = Config {
            tt_dep1: 20.0,
            tt_ddep: 0.5,
            tt_del1: 100.0,
            tt_ddel: 1.0,
            ..Config::default()
        };
        let model = VelocityModel::from_slices(&depth, &vp, &vs);
        let port = TravelTimeTables::build(&model, &config).unwrap();
        assert!(port.fine_model.depth.contains(&0.66125));
        let text = format_fine_model(&port.fine_model);
        for line in ["     0.661  4.3000  2.1900", "     2.501  6.2000  3.5600"] {
            assert!(text.lines().any(|l| l == line), "{line}");
        }
        let rounded = parse_fine_model(&text, "vzfine").unwrap();
        assert!(rounded.depth.contains(&0.661) && !rounded.depth.contains(&0.66125));
        let original = TravelTimeTables::from_fine(rounded, &config).unwrap();
        // Velocities are exact at four decimals, so the depths alone move
        // the times: by up to 8.4e-5 s (P) and 1.8e-4 s (S), the order of
        // twice the shift times the head waves' slowness contrasts.
        let mut largest = [0.0f64; 2];
        for (k, phase) in [Phase::P, Phase::S].into_iter().enumerate() {
            let (a, b) = (port.table(phase), original.table(phase));
            for ix in 0..a.n_del() {
                for iz in 0..a.n_dep() {
                    if a.at(ix, iz) > 0.0 && b.at(ix, iz) > 0.0 {
                        largest[k] = largest[k].max((a.at(ix, iz) - b.at(ix, iz)).abs());
                    }
                }
            }
        }
        let [p, s] = largest;
        assert!(
            (5e-5..1.5e-4).contains(&p) && (1e-4..3e-4).contains(&s),
            "{largest:?}"
        );
    }
}
