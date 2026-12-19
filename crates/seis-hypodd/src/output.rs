//! The output files hypoDD.reloc, hypoDD.loc, hypoDD.res and hypoDD.sta
//! (user guide, appendix B.4): writers from a [`Relocation`] and readers
//! that return the columns as written.
//!
//! Writers write unknown values (NaN, e.g. LSQR errors) as 0, except the
//! RMS columns of hypoDD.reloc, which are -9 without data as in the
//! original. Readers return times in s since
//! 1970, residuals in s and distances in km, the units of [`Relocation`];
//! the files hold ms and m.

use std::fmt::Write as _;

use crate::data::{Col, EventsRef, MAX_DIFF_TIMES, MAX_EVENTS, StationsRef};
use crate::error::{Error, Result};
use crate::io::{epoch, float, num, optional, records, required};
use crate::relocate::{DataResiduals, EventResults, EventStatus, StationResiduals};
use seis_check::{Rows, check_indices, require_len};
use seis_core::time::CivilTime;

/// Borrowed per-event result columns ([`EventResults`]) for the
/// hypoDD.reloc and hypoDD.loc writers.
#[derive(Clone, Copy, Debug)]
pub struct EventColumns<'a> {
    /// See [`EventResults::status`].
    pub status: Col<'a, i64>,
    /// See [`EventResults::cluster`].
    pub cluster: Col<'a, i64>,
    /// See [`EventResults::n_cc_p`].
    pub n_cc_p: Col<'a, i64>,
    /// See [`EventResults::n_cc_s`].
    pub n_cc_s: Col<'a, i64>,
    /// See [`EventResults::n_ct_p`].
    pub n_ct_p: Col<'a, i64>,
    /// See [`EventResults::n_ct_s`].
    pub n_ct_s: Col<'a, i64>,
    /// See [`EventResults::lat`].
    pub lat: Col<'a, f64>,
    /// See [`EventResults::lon`].
    pub lon: Col<'a, f64>,
    /// See [`EventResults::depth`].
    pub depth: Col<'a, f64>,
    /// See [`EventResults::time`].
    pub time: Col<'a, f64>,
    /// See [`EventResults::x`].
    pub x: Col<'a, f64>,
    /// See [`EventResults::y`].
    pub y: Col<'a, f64>,
    /// See [`EventResults::z`].
    pub z: Col<'a, f64>,
    /// See [`EventResults::ex`].
    pub ex: Col<'a, f64>,
    /// See [`EventResults::ey`].
    pub ey: Col<'a, f64>,
    /// See [`EventResults::ez`].
    pub ez: Col<'a, f64>,
    /// See [`EventResults::initial_x`].
    pub initial_x: Col<'a, f64>,
    /// See [`EventResults::initial_y`].
    pub initial_y: Col<'a, f64>,
    /// See [`EventResults::initial_z`].
    pub initial_z: Col<'a, f64>,
    /// See [`EventResults::rms_cc`].
    pub rms_cc: Col<'a, f64>,
    /// See [`EventResults::rms_ct`].
    pub rms_ct: Col<'a, f64>,
}

impl EventResults {
    /// Borrowed columns for the writers.
    pub fn columns(&self) -> EventColumns<'_> {
        EventColumns {
            status: Col::from(&self.status[..]),
            cluster: Col::from(&self.cluster[..]),
            n_cc_p: Col::from(&self.n_cc_p[..]),
            n_cc_s: Col::from(&self.n_cc_s[..]),
            n_ct_p: Col::from(&self.n_ct_p[..]),
            n_ct_s: Col::from(&self.n_ct_s[..]),
            lat: Col::from(&self.lat[..]),
            lon: Col::from(&self.lon[..]),
            depth: Col::from(&self.depth[..]),
            time: Col::from(&self.time[..]),
            x: Col::from(&self.x[..]),
            y: Col::from(&self.y[..]),
            z: Col::from(&self.z[..]),
            ex: Col::from(&self.ex[..]),
            ey: Col::from(&self.ey[..]),
            ez: Col::from(&self.ez[..]),
            initial_x: Col::from(&self.initial_x[..]),
            initial_y: Col::from(&self.initial_y[..]),
            initial_z: Col::from(&self.initial_z[..]),
            rms_cc: Col::from(&self.rms_cc[..]),
            rms_ct: Col::from(&self.rms_ct[..]),
        }
    }
}

impl EventColumns<'_> {
    /// Check that every column has one row per event of `events`.
    fn validate(&self, events: &EventsRef<'_>) -> Result<()> {
        const T: &str = "results";
        events.validate()?;
        let rows = Rows::checked(T, events.len(), MAX_EVENTS)?;
        for (c, len) in [
            ("status", self.status.len()),
            ("cluster", self.cluster.len()),
            ("n_cc_p", self.n_cc_p.len()),
            ("n_cc_s", self.n_cc_s.len()),
            ("n_ct_p", self.n_ct_p.len()),
            ("n_ct_s", self.n_ct_s.len()),
            ("latitude", self.lat.len()),
            ("longitude", self.lon.len()),
            ("depth", self.depth.len()),
            ("time", self.time.len()),
            ("x", self.x.len()),
            ("y", self.y.len()),
            ("z", self.z.len()),
            ("ex", self.ex.len()),
            ("ey", self.ey.len()),
            ("ez", self.ez.len()),
            ("initial_x", self.initial_x.len()),
            ("initial_y", self.initial_y.len()),
            ("initial_z", self.initial_z.len()),
            ("rms_cc", self.rms_cc.len()),
            ("rms_ct", self.rms_ct.len()),
        ] {
            rows.column(c, len)?;
        }
        Ok(())
    }

    /// Rows of the relocated events, in the order of the original's output
    /// (by cluster, then by row).
    pub fn relocated_rows(&self) -> Vec<usize> {
        let mut rows: Vec<usize> = (0..self.status.len())
            .filter(|&i| self.status[i] == EventStatus::Relocated.code())
            .collect();
        rows.sort_by_key(|&i| (self.cluster[i], i));
        rows
    }
}

/// Write hypoDD.reloc: the relocated events, by cluster and row. Origin
/// times are written to the millisecond (the original prints hundredths).
pub fn format_reloc(r: &EventColumns<'_>, events: EventsRef<'_>) -> Result<String> {
    const T: &str = "results";
    r.validate(&events)?;
    let mut out = String::new();
    for i in r.relocated_rows() {
        let c = CivilTime::from_epoch_round_seconds(required(T, "time", i, r.time[i])?, 3);
        let (y, mo, d, h, mi, s) = (c.year, c.month, c.day, c.hour, c.minute, c.second);
        let _ = writeln!(
            out,
            "{:9} {:10.6} {:11.6} {:9.3} {:10.1} {:10.1} {:10.1} {:8.1} {:8.1} {:8.1} {y:4} {mo:2} {d:2} {h:2} {mi:2} {s:6.3} {:5.2} {:5} {:5} {:5} {:5} {:6.3} {:6.3} {:3}",
            events.id[i],
            required(T, "latitude", i, r.lat[i])?,
            required(T, "longitude", i, r.lon[i])?,
            required(T, "depth", i, r.depth[i])?,
            optional(r.x[i]),
            optional(r.y[i]),
            optional(r.z[i]),
            optional(r.ex[i]),
            optional(r.ey[i]),
            optional(r.ez[i]),
            optional(events.mag_at(i)),
            r.n_cc_p[i],
            r.n_cc_s[i],
            r.n_ct_p[i],
            r.n_ct_s[i],
            or_missing(r.rms_cc[i]),
            or_missing(r.rms_ct[i]),
            r.cluster[i]
        );
    }
    Ok(out)
}

/// An RMS residual of hypoDD.reloc: -9 when there are no data, as the
/// original writes it.
fn or_missing(v: f64) -> f64 {
    if v.is_finite() { v } else { -9.0 }
}

/// Write hypoDD.loc: the initial locations of the events of the clusters
/// whose relocation ran (whether or not any of their events relocated; not
/// those that failed numerically or were not selected), by cluster and row
/// (errors are the catalog EH, EH and EZ in m).
pub fn format_loc(r: &EventColumns<'_>, events: EventsRef<'_>) -> Result<String> {
    const T: &str = "events";
    r.validate(&events)?;
    let mut rows: Vec<usize> = (0..r.status.len())
        .filter(|&i| r.cluster[i] > 0 && r.initial_x[i].is_finite())
        .collect();
    rows.sort_by_key(|&i| (r.cluster[i], i));
    let mut out = String::new();
    for i in rows {
        let c = CivilTime::from_epoch_round_seconds(required(T, "time", i, events.time[i])?, 2);
        let (y, mo, d, h, mi, s) = (c.year, c.month, c.day, c.hour, c.minute, c.second);
        let eh = optional(events.eh_at(i)) * 1000.0;
        let _ = writeln!(
            out,
            "{:9} {:10.6} {:11.6} {:9.3} {:10.1} {:10.1} {:10.1} {:8.1} {:8.1} {:8.1} {y:4} {mo:2} {d:2} {h:2} {mi:2} {s:5.2} {:5.2} {:3}",
            events.id[i],
            required(T, "latitude", i, events.lat[i])?,
            required(T, "longitude", i, events.lon[i])?,
            required(T, "depth", i, events.depth[i])?,
            r.initial_x[i],
            optional(r.initial_y[i]),
            optional(r.initial_z[i]),
            eh,
            eh,
            optional(events.ez_at(i)) * 1000.0,
            optional(events.mag_at(i)),
            r.cluster[i]
        );
    }
    Ok(out)
}

/// Borrowed data residual columns ([`DataResiduals`]) for the hypoDD.res
/// writer.
#[derive(Clone, Copy, Debug)]
pub struct ResidualColumns<'a> {
    /// See [`DataResiduals::station`].
    pub station: Col<'a, i64>,
    /// See [`DataResiduals::ev1`].
    pub ev1: Col<'a, i64>,
    /// See [`DataResiduals::ev2`].
    pub ev2: Col<'a, i64>,
    /// See [`DataResiduals::kind`].
    pub kind: Col<'a, i64>,
    /// See [`DataResiduals::dt`].
    pub dt: Col<'a, f64>,
    /// See [`DataResiduals::weight_apriori`].
    pub weight_apriori: Col<'a, f64>,
    /// See [`DataResiduals::residual`].
    pub residual: Col<'a, f64>,
    /// See [`DataResiduals::weight`].
    pub weight: Col<'a, f64>,
    /// See [`DataResiduals::separation`].
    pub separation: Col<'a, f64>,
}

impl DataResiduals {
    /// Borrowed columns for the writer.
    pub fn columns(&self) -> ResidualColumns<'_> {
        ResidualColumns {
            station: Col::from(&self.station[..]),
            ev1: Col::from(&self.ev1[..]),
            ev2: Col::from(&self.ev2[..]),
            kind: Col::from(&self.kind[..]),
            dt: Col::from(&self.dt[..]),
            weight_apriori: Col::from(&self.weight_apriori[..]),
            residual: Col::from(&self.residual[..]),
            weight: Col::from(&self.weight[..]),
            separation: Col::from(&self.separation[..]),
        }
    }
}

/// Write hypoDD.res (residuals in ms, distances in m); `ids` are the event
/// ids and `codes` the station codes the rows refer to.
pub fn format_res(r: &ResidualColumns<'_>, ids: Col<'_, i64>, codes: &[String]) -> Result<String> {
    const T: &str = "residuals";
    let rows = Rows::checked(T, r.station.len(), MAX_DIFF_TIMES)?;
    let n = rows.count();
    for (c, len) in [
        ("event_1", r.ev1.len()),
        ("event_2", r.ev2.len()),
        ("kind", r.kind.len()),
        ("dt", r.dt.len()),
        ("weight_apriori", r.weight_apriori.len()),
        ("residual", r.residual.len()),
        ("weight", r.weight.len()),
        ("separation", r.separation.len()),
    ] {
        rows.column(c, len)?;
    }
    check_indices("residuals.station", r.station, codes.len())?;
    check_indices("residuals.event_1", r.ev1, ids.len())?;
    check_indices("residuals.event_2", r.ev2, ids.len())?;
    let mut out = String::new();
    for k in 0..n {
        let _ = writeln!(
            out,
            "{:<7} {:12.7} {:9} {:9} {:1} {:9.4} {:12.6} {:11.6} {:8.1}",
            codes[r.station[k] as usize],
            optional(r.dt[k]),
            ids[r.ev1[k] as usize],
            ids[r.ev2[k] as usize],
            r.kind[k],
            optional(r.weight_apriori[k]),
            optional(r.residual[k]) * 1000.0,
            optional(r.weight[k]),
            optional(r.separation[k]) * 1000.0
        );
    }
    Ok(out)
}

/// Borrowed station residual columns ([`StationResiduals`]) for the
/// hypoDD.sta writer.
#[derive(Clone, Copy, Debug)]
pub struct StationColumns<'a> {
    /// See [`StationResiduals::station`].
    pub station: Col<'a, i64>,
    /// See [`StationResiduals::n_cc_p`].
    pub n_cc_p: Col<'a, i64>,
    /// See [`StationResiduals::n_cc_s`].
    pub n_cc_s: Col<'a, i64>,
    /// See [`StationResiduals::n_ct_p`].
    pub n_ct_p: Col<'a, i64>,
    /// See [`StationResiduals::n_ct_s`].
    pub n_ct_s: Col<'a, i64>,
    /// See [`StationResiduals::rms_cc`].
    pub rms_cc: Col<'a, f64>,
    /// See [`StationResiduals::rms_ct`].
    pub rms_ct: Col<'a, f64>,
    /// See [`StationResiduals::cluster`].
    pub cluster: Col<'a, i64>,
}

impl StationResiduals {
    /// Borrowed columns for the writer.
    pub fn columns(&self) -> StationColumns<'_> {
        StationColumns {
            station: Col::from(&self.station[..]),
            n_cc_p: Col::from(&self.n_cc_p[..]),
            n_cc_s: Col::from(&self.n_cc_s[..]),
            n_ct_p: Col::from(&self.n_ct_p[..]),
            n_ct_s: Col::from(&self.n_ct_s[..]),
            rms_cc: Col::from(&self.rms_cc[..]),
            rms_ct: Col::from(&self.rms_ct[..]),
            cluster: Col::from(&self.cluster[..]),
        }
    }
}

/// Write hypoDD.sta, with the station `codes` and coordinates. DIST and
/// AZ are written as 0, as in the original.
pub fn format_sta(
    r: &StationColumns<'_>,
    codes: &[String],
    stations: StationsRef<'_>,
) -> Result<String> {
    const T: &str = "station_residuals";
    stations.validate()?;
    require_len("stations.code", codes.len(), stations.len())?;
    let rows = Rows::checked(T, r.station.len(), MAX_DIFF_TIMES)?;
    let n = rows.count();
    for (c, len) in [
        ("n_cc_p", r.n_cc_p.len()),
        ("n_cc_s", r.n_cc_s.len()),
        ("n_ct_p", r.n_ct_p.len()),
        ("n_ct_s", r.n_ct_s.len()),
        ("rms_cc", r.rms_cc.len()),
        ("rms_ct", r.rms_ct.len()),
        ("cluster", r.cluster.len()),
    ] {
        rows.column(c, len)?;
    }
    check_indices("station_residuals.station", r.station, stations.len())?;
    let mut out = String::new();
    for k in 0..n {
        let s = r.station[k] as usize;
        let _ = writeln!(
            out,
            "{:<7} {:9.4} {:9.4} {:9.4} {:9.4} {:7} {:7} {:7} {:7} {:9.4} {:9.4} {:3}",
            codes[s],
            optional(stations.lat[s]),
            optional(stations.lon[s]),
            0.0,
            0.0,
            r.n_cc_p[k],
            r.n_cc_s[k],
            r.n_ct_p[k],
            r.n_ct_s[k],
            optional(r.rms_cc[k]),
            optional(r.rms_ct[k]),
            r.cluster[k]
        );
    }
    Ok(out)
}

/// Columns of hypoDD.reloc or hypoDD.loc (whose missing columns are 0 for
/// counts and NaN for residuals).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RelocTable {
    /// Event id.
    pub id: Vec<i64>,
    /// Latitude.
    pub lat: Vec<f64>,
    /// Longitude.
    pub lon: Vec<f64>,
    /// Depth (km).
    pub depth: Vec<f64>,
    /// East offset (m).
    pub x: Vec<f64>,
    /// North offset (m).
    pub y: Vec<f64>,
    /// Depth offset (m).
    pub z: Vec<f64>,
    /// East error (m).
    pub ex: Vec<f64>,
    /// North error (m).
    pub ey: Vec<f64>,
    /// Depth error (m).
    pub ez: Vec<f64>,
    /// Origin time (s since 1970).
    pub time: Vec<f64>,
    /// Magnitude.
    pub mag: Vec<f64>,
    /// NCCP.
    pub n_cc_p: Vec<i64>,
    /// NCCS.
    pub n_cc_s: Vec<i64>,
    /// NCTP.
    pub n_ct_p: Vec<i64>,
    /// NCTS.
    pub n_ct_s: Vec<i64>,
    /// RCC (s).
    pub rms_cc: Vec<f64>,
    /// RCT (s).
    pub rms_ct: Vec<f64>,
    /// Cluster number.
    pub cluster: Vec<i64>,
}

/// Read hypoDD.reloc (24 columns) or hypoDD.loc (18 columns).
pub fn parse_reloc(text: &str) -> Result<RelocTable> {
    let mut t = RelocTable::default();
    for (ln, f) in records(text) {
        if f.len() != 24 && f.len() != 18 {
            return Err(Error::parse(
                "hypoDD.reloc",
                ln,
                format!("expected 24 or 18 columns, found {}", f.len()),
            ));
        }
        let full = f.len() == 24;
        let file = if full { "hypoDD.reloc" } else { "hypoDD.loc" };
        let v = |i: usize| float(file, ln, f[i], "value");
        let time = epoch(
            file,
            ln,
            (
                num(file, ln, f[10], "year")?,
                num(file, ln, f[11], "month")?,
                num(file, ln, f[12], "day")?,
            ),
            (
                num(file, ln, f[13], "hour")?,
                num(file, ln, f[14], "minute")?,
                v(15)?,
            ),
        )?;
        t.id.push(num(file, ln, f[0], "id")?);
        for (col, i) in [
            (&mut t.lat, 1),
            (&mut t.lon, 2),
            (&mut t.depth, 3),
            (&mut t.x, 4),
            (&mut t.y, 5),
            (&mut t.z, 6),
            (&mut t.ex, 7),
            (&mut t.ey, 8),
            (&mut t.ez, 9),
            (&mut t.mag, 16),
        ] {
            col.push(v(i)?);
        }
        t.time.push(time);
        for (col, i) in [
            (&mut t.n_cc_p, 17),
            (&mut t.n_cc_s, 18),
            (&mut t.n_ct_p, 19),
            (&mut t.n_ct_s, 20),
        ] {
            col.push(if full {
                num(file, ln, f[i], "count")?
            } else {
                0
            });
        }
        t.rms_cc.push(if full { v(21)? } else { f64::NAN });
        t.rms_ct.push(if full { v(22)? } else { f64::NAN });
        t.cluster
            .push(num(file, ln, f[if full { 23 } else { 17 }], "cluster")?);
    }
    Ok(t)
}

/// Columns of hypoDD.res.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResTable {
    /// Station code.
    pub station: Vec<String>,
    /// Differential time (s).
    pub dt: Vec<f64>,
    /// First event id.
    pub id1: Vec<i64>,
    /// Second event id.
    pub id2: Vec<i64>,
    /// Data type (1 = cc P, 2 = cc S, 3 = ct P, 4 = ct S).
    pub kind: Vec<i64>,
    /// A priori weight.
    pub weight_apriori: Vec<f64>,
    /// Residual (s).
    pub residual: Vec<f64>,
    /// Final weight.
    pub weight: Vec<f64>,
    /// Inter-event distance (km).
    pub separation: Vec<f64>,
}

/// Read hypoDD.res (a header line starting with `STA` is skipped).
pub fn parse_res(text: &str) -> Result<ResTable> {
    const F: &str = "hypoDD.res";
    let mut t = ResTable::default();
    for (ln, f) in records(text) {
        if f[0] == "STA" {
            continue;
        }
        if f.len() < 9 {
            return Err(Error::parse(F, ln, "expected 9 columns"));
        }
        t.station.push(f[0].to_string());
        t.dt.push(float(F, ln, f[1], "DT")?);
        t.id1.push(num(F, ln, f[2], "ID1")?);
        t.id2.push(num(F, ln, f[3], "ID2")?);
        t.kind.push(num(F, ln, f[4], "IDX")?);
        t.weight_apriori.push(float(F, ln, f[5], "WGHT")?);
        t.residual.push(float(F, ln, f[6], "RES")? / 1000.0);
        t.weight.push(float(F, ln, f[7], "WT")?);
        t.separation.push(float(F, ln, f[8], "DIST")? / 1000.0);
    }
    Ok(t)
}

/// Columns of hypoDD.sta.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StaTable {
    /// Station code.
    pub station: Vec<String>,
    /// Latitude.
    pub lat: Vec<f64>,
    /// Longitude.
    pub lon: Vec<f64>,
    /// NCCP.
    pub n_cc_p: Vec<i64>,
    /// NCCS.
    pub n_cc_s: Vec<i64>,
    /// NCTP.
    pub n_ct_p: Vec<i64>,
    /// NCTS.
    pub n_ct_s: Vec<i64>,
    /// RCC (s).
    pub rms_cc: Vec<f64>,
    /// RCT (s).
    pub rms_ct: Vec<f64>,
    /// Cluster number.
    pub cluster: Vec<i64>,
}

/// Read hypoDD.sta.
pub fn parse_sta(text: &str) -> Result<StaTable> {
    const F: &str = "hypoDD.sta";
    let mut t = StaTable::default();
    for (ln, f) in records(text) {
        if f.len() < 12 {
            return Err(Error::parse(F, ln, "expected 12 columns"));
        }
        t.station.push(f[0].to_string());
        t.lat.push(float(F, ln, f[1], "LAT")?);
        t.lon.push(float(F, ln, f[2], "LON")?);
        for (col, i) in [
            (&mut t.n_cc_p, 5),
            (&mut t.n_cc_s, 6),
            (&mut t.n_ct_p, 7),
            (&mut t.n_ct_s, 8),
        ] {
            col.push(num(F, ln, f[i], "count")?);
        }
        t.rms_cc.push(float(F, ln, f[9], "RCC")?);
        t.rms_ct.push(float(F, ln, f[10], "RCT")?);
        t.cluster.push(num(F, ln, f[11], "CID")?);
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relocate::*;
    use crate::synthetic::{SyntheticConfig, generate};
    use seis_core::time::epoch_seconds;

    #[test]
    fn reference_lines_parse() {
        let reloc = "    38542  37.878642 -122.244507     9.251      -48.7       62.3      -57.2      3.2      3.2     14.0 1985  1 24  2 19 58.740  1.4   106   103   177     0  0.006  0.047   1\n";
        let r = parse_reloc(reloc).unwrap();
        assert_eq!(r.id, vec![38542]);
        assert_eq!(
            (r.n_cc_p[0], r.n_cc_s[0], r.n_ct_p[0], r.n_ct_s[0]),
            (106, 103, 177, 0)
        );
        assert_eq!(r.cluster, vec![1]);
        assert!((CivilTime::from_epoch(r.time[0]).second - 58.74).abs() < 1e-6);
        let loc = "    38542  37.883202 -122.241501     9.800      215.8      568.4      491.9    150.0    150.0    510.0 1985  1 24  2 19 58.71  1.4   1\n";
        let l = parse_reloc(loc).unwrap();
        assert_eq!(l.cluster, vec![1]);
        assert_eq!(l.n_ct_p, vec![0]);
        assert!(l.rms_ct[0].is_nan());
        assert!(parse_reloc("1 2 3\n").is_err());
        assert!(parse_reloc(&loc.replace("1985  1 24", "1985 13 24")).is_err());
        // The original writes an impossible date of event.dat into
        // hypoDD.loc unchanged (hypoDD.reloc rolls it over).
        let e = parse_reloc(&loc.replace("1985  1 24", "2024  4 31")).unwrap_err();
        assert_eq!(
            e.to_string(),
            "hypoDD.loc, line 1: invalid date 2024-04-31: day 31 is outside 1..=30 for 2024-04"
        );
        let e = parse_reloc(&reloc.replace("1985  1 24", "1985  2 29")).unwrap_err();
        assert!(
            e.to_string()
                .starts_with("hypoDD.reloc, line 1: invalid date 1985-02-29")
        );
        let res = "NCCAI      0.0151391     38542     38520 1    0.9600     1.394783    0.958846     58.5\n";
        let s = parse_res(res).unwrap();
        assert_eq!(s.kind, vec![1]);
        assert!((s.residual[0] - 1.394783e-3).abs() < 1e-12);
        assert!((s.separation[0] - 0.0585).abs() < 1e-12);
        assert!(parse_res("NCCAI 0.1 1 2\n").is_err());
        let sta = "NCCAI     37.8613 -122.4300    0.0000    0.0000      65      42      91       0    0.0052    0.0137   1\n";
        let t = parse_sta(sta).unwrap();
        assert_eq!((t.n_cc_p[0], t.n_cc_s[0], t.n_ct_p[0]), (65, 42, 91));
        assert!(parse_sta("NCCAI 1 2\n").is_err());
    }

    /// Lines of the original's hypoDD.reloc, .loc, .res and .sta (example 3)
    /// written back from their values reproduce the lines byte for byte:
    /// this pins the column order and units of the writers.
    #[test]
    fn writers_reproduce_oracle_lines() {
        let reloc = concat!(
            " 10085435  35.974699 -120.534131    10.188    -1492.3     1585.2     2276.9      1.0      1.1      1.1 1987 11 17  4 11 58.750  2.10    96    98   544    31  0.006  0.039   1\n",
            "   111422  35.968424 -120.524137     2.805     -590.9      889.0    -5105.4      0.7      0.6      1.3 1988  1 26 16 33 40.330  1.00   106   100   187     0  0.003  0.041   1\n",
        );
        let t = parse_reloc(reloc).unwrap();
        let mut events = crate::data::Events::default();
        for i in 0..2 {
            let v = [t.lat[i], t.lon[i], t.depth[i], t.mag[i], 0.0, 0.0, 0.0];
            events.push(t.id[i], t.time[i], v);
        }
        let status = [EventStatus::Relocated.code(); 2];
        let nan = [f64::NAN; 2];
        fn c(v: &[f64]) -> Col<'_, f64> {
            Col::from(v)
        }
        let cols = EventColumns {
            status: Col::from(&status[..]),
            cluster: Col::from(&t.cluster[..]),
            n_cc_p: Col::from(&t.n_cc_p[..]),
            n_cc_s: Col::from(&t.n_cc_s[..]),
            n_ct_p: Col::from(&t.n_ct_p[..]),
            n_ct_s: Col::from(&t.n_ct_s[..]),
            lat: c(&t.lat),
            lon: c(&t.lon),
            depth: c(&t.depth),
            time: c(&t.time),
            x: c(&t.x),
            y: c(&t.y),
            z: c(&t.z),
            ex: c(&t.ex),
            ey: c(&t.ey),
            ez: c(&t.ez),
            initial_x: c(&nan),
            initial_y: c(&nan),
            initial_z: c(&nan),
            rms_cc: c(&t.rms_cc),
            rms_ct: c(&t.rms_ct),
        };
        assert_eq!(format_reloc(&cols, events.view()).unwrap(), reloc);

        // hypoDD.loc: catalog locations, offsets and errors (EH twice, EZ;
        // m).
        let loc = concat!(
            " 10085435  35.972698 -120.535301    10.150    -1597.9     1363.2     2239.4    190.0    190.0    280.0 1987 11 17  4 11 58.72  2.10   1\n",
            "   110568  35.963001 -120.530701     9.680    -1183.0      287.2     1769.4    690.0    690.0    510.0 1988  1  6  7  3 37.12  1.00   1\n",
        );
        let t = parse_reloc(loc).unwrap();
        let mut events = crate::data::Events::default();
        for i in 0..2 {
            let v = [
                t.lat[i],
                t.lon[i],
                t.depth[i],
                t.mag[i],
                t.ex[i] / 1000.0,
                t.ez[i] / 1000.0,
                0.0,
            ];
            events.push(t.id[i], t.time[i], v);
        }
        let zero = [0; 2];
        let cols = EventColumns {
            n_cc_p: Col::from(&zero[..]),
            n_cc_s: Col::from(&zero[..]),
            n_ct_p: Col::from(&zero[..]),
            n_ct_s: Col::from(&zero[..]),
            cluster: Col::from(&t.cluster[..]),
            lat: c(&nan),
            lon: c(&nan),
            depth: c(&nan),
            time: c(&nan),
            x: c(&nan),
            y: c(&nan),
            z: c(&nan),
            ex: c(&nan),
            ey: c(&nan),
            ez: c(&nan),
            initial_x: c(&t.x),
            initial_y: c(&t.y),
            initial_z: c(&t.z),
            rms_cc: c(&nan),
            rms_ct: c(&nan),
            ..cols
        };
        assert_eq!(format_loc(&cols, events.view()).unwrap(), loc);

        // hypoDD.res: residuals in ms, distances in m.
        let res = concat!(
            "NCPMM     -0.0366980    113195    113507 2    0.9700    -0.355339    0.484853     28.2\n",
            "NCPHP     -0.0443980    113195    113507 1    0.8600     1.085424    0.858581     28.2\n",
            "NCBAP      0.1200000    113507    113195 3    0.0100    12.500000    0.004000   1234.5\n",
        );
        let t = parse_res(res).unwrap();
        let ids = [113195i64, 113507];
        let codes: Vec<String> = ["NCPMM", "NCPHP", "NCBAP"].map(String::from).to_vec();
        let row = |id: &i64| ids.iter().position(|v| v == id).unwrap() as i64;
        let (ev1, ev2): (Vec<i64>, Vec<i64>) = (
            t.id1.iter().map(row).collect(),
            t.id2.iter().map(row).collect(),
        );
        let station = [0, 1, 2];
        let cols = ResidualColumns {
            station: Col::from(&station[..]),
            ev1: Col::from(&ev1[..]),
            ev2: Col::from(&ev2[..]),
            kind: Col::from(&t.kind[..]),
            dt: c(&t.dt),
            weight_apriori: c(&t.weight_apriori),
            residual: c(&t.residual),
            weight: c(&t.weight),
            separation: c(&t.separation),
        };
        assert_eq!(format_res(&cols, Col::from(&ids[..]), &codes).unwrap(), res);

        // hypoDD.sta: station coordinates, counts and RMS residuals (s).
        let sta = concat!(
            "NCBAP     36.1804 -121.6444    0.0000    0.0000     126      23     220       0    0.0053    0.0615   1\n",
            "NCBAV     36.6460 -121.0302    0.0000    0.0000      45      52       4       0    0.0056    0.0546   1\n",
        );
        let t = parse_sta(sta).unwrap();
        let stations = crate::data::Stations {
            code: t.station.clone(),
            lat: t.lat.clone(),
            lon: t.lon.clone(),
            elev: vec![0.0; 2],
        };
        let station = [0, 1];
        let cols = StationColumns {
            station: Col::from(&station[..]),
            n_cc_p: Col::from(&t.n_cc_p[..]),
            n_cc_s: Col::from(&t.n_cc_s[..]),
            n_ct_p: Col::from(&t.n_ct_p[..]),
            n_ct_s: Col::from(&t.n_ct_s[..]),
            rms_cc: c(&t.rms_cc),
            rms_ct: c(&t.rms_ct),
            cluster: Col::from(&t.cluster[..]),
        };
        assert_eq!(format_sta(&cols, &t.station, stations.view()).unwrap(), sta);
    }

    #[test]
    fn writers_round_trip() {
        let cfg = SyntheticConfig {
            n_events: 5,
            n_stations: 8,
            ..Default::default()
        };
        let s = generate(&cfg).unwrap();
        let ct = s.catalog_dt();
        let config = HypoddConfig {
            data: crate::cluster::DataTypes::Catalog,
            obs_ct: 4,
            max_dist: 500.0,
            solver: Solver::Svd,
            iterations: vec![IterationSet {
                niter: 3,
                ..Default::default()
            }],
            ..HypoddConfig::new(cfg.model.clone())
        };
        let mut catalog = s.catalog.clone();
        // A time just before midnight, as written to the files.
        catalog.time[0] = epoch_seconds(2000, 12, 31, 23, 59, 59.9999);
        let r = relocate(
            catalog.view(),
            s.stations.view(),
            Some(ct.view()),
            None,
            &config,
        )
        .unwrap();
        let ev = &r.events;
        let text = format_reloc(&ev.columns(), catalog.view()).unwrap();
        let reloc = parse_reloc(&text).unwrap();
        assert_eq!(reloc.id.len(), 5);
        for (k, &i) in ev.columns().relocated_rows().iter().enumerate() {
            assert_eq!(reloc.id[k], catalog.id[i]);
            assert!((reloc.lat[k] - ev.lat[i]).abs() < 1e-6);
            assert!((reloc.depth[k] - ev.depth[i]).abs() < 1e-3);
            assert!((reloc.time[k] - ev.time[i]).abs() < 1e-3);
            assert_eq!(reloc.n_ct_p[k], ev.n_ct_p[i]);
        }
        // No cross-correlation data: RCC is written as -9.
        assert!(reloc.rms_cc.iter().all(|&v| v == -9.0));
        let loc = parse_reloc(&format_loc(&ev.columns(), catalog.view()).unwrap()).unwrap();
        assert_eq!(loc.id.len(), 5);
        assert!((loc.ez[0] - catalog.ez[0] * 1000.0).abs() < 0.1);
        assert!((loc.time[0] - catalog.time[0]).abs() < 0.01);
        let ids = Col::from(&catalog.id[..]);
        let res = parse_res(&format!(
            "STA DT ID1 ID2 IDX WGHT RES WT DIST\n{}",
            format_res(&r.residuals.columns(), ids, &s.stations.code).unwrap()
        ))
        .unwrap();
        assert_eq!(res.station.len(), r.residuals.station.len());
        assert!(res.kind.iter().all(|&k| k == 3 || k == 4));
        assert!(res.residual.iter().all(|v| v.abs() < 1e-6));
        let sta = parse_sta(
            &format_sta(&r.stations.columns(), &s.stations.code, s.stations.view()).unwrap(),
        )
        .unwrap();
        assert_eq!(sta.station.len(), 8);
        assert_eq!(
            sta.station[0],
            s.stations.code[r.stations.station[0] as usize]
        );
        assert_eq!(sta.n_ct_p[0], r.stations.n_ct_p[0]);
        assert_eq!(sta.rms_cc[0], 0.0);
        assert!(
            parse_res("\n").unwrap().station.is_empty()
                && parse_sta("\n").unwrap().station.is_empty()
                && parse_reloc("\n").unwrap().id.is_empty()
        );
        // Writers check that the tables fit together.
        let mut short = catalog.clone();
        short.id.pop();
        assert!(format_reloc(&ev.columns(), short.view()).is_err());
        assert!(format_loc(&ev.columns(), short.view()).is_err());
        let mut cut = ev.clone();
        cut.rms_ct.pop();
        assert!(format_reloc(&cut.columns(), catalog.view()).is_err());
        let mut bad = r.residuals.clone();
        bad.ev1[0] = 99;
        assert!(format_res(&bad.columns(), ids, &s.stations.code).is_err());
        let mut cut = r.residuals.clone();
        cut.weight.pop();
        assert!(format_res(&cut.columns(), ids, &s.stations.code).is_err());
        let mut bad = r.stations.clone();
        bad.station[0] = -1;
        let sv = s.stations.view();
        assert!(format_sta(&bad.columns(), &s.stations.code, sv).is_err());
        let mut cut = r.stations.clone();
        cut.cluster.pop();
        assert!(format_sta(&cut.columns(), &s.stations.code, sv).is_err());
        assert!(format_sta(&r.stations.columns(), &s.stations.code[1..], sv).is_err());
        let mut bad = ev.clone();
        bad.lat[0] = f64::NAN;
        assert!(format_reloc(&bad.columns(), catalog.view()).is_err());
    }
}
