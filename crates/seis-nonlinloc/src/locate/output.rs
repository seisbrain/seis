//! Columnar location results.

use ndarray::{Array2, Array3};

use super::stats::qml_confidence_ellipsoid;
use super::{EventLocation, SearchInfo};

/// Results of [`super::locate`] as columns. Per-event columns have one row
/// per event; arrival, dropped-pick, scatter and pdf rows carry the index
/// of their event (and arrivals and dropped picks the index of their input
/// pick). "No value" is NaN.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Locations {
    /// [`super::Status`] code.
    pub status: Vec<i64>,
    /// [`super::Reason`] code.
    pub reason: Vec<i64>,
    /// Offending input pick of an invalid event (-1 if none).
    pub failure_index: Vec<i64>,
    /// Maximum-likelihood hypocenter `(n, 3)` (km).
    pub hypocenter: Array2<f64>,
    /// Origin time (s since 1970-01-01).
    pub origin_time: Vec<f64>,
    /// Standard deviation of the origin time (s), NaN without samples.
    pub origin_time_uncertainty: Vec<f64>,
    /// Latitude (deg).
    pub latitude: Vec<f64>,
    /// Longitude (deg).
    pub longitude: Vec<f64>,
    /// Maximum pdf value.
    pub prob_max: Vec<f64>,
    /// Misfit at the maximum-likelihood point.
    pub misfit: Vec<f64>,
    /// Largest misfit.
    pub misfit_max: Vec<f64>,
    /// RMS residual (s).
    pub rms: Vec<f64>,
    /// Number of arrivals used.
    pub n_phases: Vec<i64>,
    /// Primary azimuthal gap (deg).
    pub gap: Vec<f64>,
    /// Secondary azimuthal gap (deg).
    pub gap_secondary: Vec<f64>,
    /// Picks after `$` phases and duplicates.
    pub associated_phase_count: Vec<i64>,
    /// Distinct stations used.
    pub used_station_count: Vec<i64>,
    /// Nearest used station (km).
    pub min_distance: Vec<f64>,
    /// Farthest used station (km).
    pub max_distance: Vec<f64>,
    /// Median station distance (km).
    pub median_distance: Vec<f64>,
    /// Vp/Vs estimate from S-P pairs (NaN with fewer than two).
    pub vp_vs: Vec<f64>,
    /// Number of S-P pairs.
    pub vp_vs_pairs: Vec<i64>,
    /// Expectation hypocenter `(n, 3)` (km).
    pub expectation: Array2<f64>,
    /// Expectation latitude and longitude `(n, 2)` (deg).
    pub expectation_latlon: Array2<f64>,
    /// Covariance `(n, 3, 3)` (km^2).
    pub covariance: Array3<f64>,
    /// 68% ellipsoid `(n, 9)`: az1, dip1, len1, az2, dip2, len2, az3,
    /// dip3, len3 (deg, km; axis 1 shortest).
    pub ellipsoid: Array2<f64>,
    /// 68% horizontal ellipse `(n, 3)`: azimuth of the short axis, short
    /// and long semi-axis.
    pub ellipse: Array2<f64>,
    /// QuakeML confidence ellipsoid `(n, 6)`: semi-major, semi-minor,
    /// semi-intermediate axis length, major axis plunge, azimuth, rotation.
    pub confidence_ellipsoid: Array2<f64>,
    /// Search summary (the hyp `SEARCH` line).
    pub search: Vec<SearchInfo>,
    /// Event of each arrival.
    pub arrival_event: Vec<i64>,
    /// Input pick of each arrival.
    pub arrival_pick: Vec<i64>,
    /// [`super::IgnoreReason`] code (0: used).
    pub arrival_ignored: Vec<i64>,
    /// Predicted travel time (s).
    pub arrival_travel_time: Vec<f64>,
    /// Residual (s).
    pub arrival_residual: Vec<f64>,
    /// Weight.
    pub arrival_weight: Vec<f64>,
    /// Station coordinates `(m, 3)` (km).
    pub arrival_station: Array2<f64>,
    /// Epicentral distance (km).
    pub arrival_distance: Vec<f64>,
    /// Azimuth to the station (deg).
    pub arrival_azimuth: Vec<f64>,
    /// Take-off azimuth (deg).
    pub arrival_ray_azimuth: Vec<f64>,
    /// Take-off dip (deg, 0 down).
    pub arrival_ray_dip: Vec<f64>,
    /// Take-off quality 0-10.
    pub arrival_ray_quality: Vec<i64>,
    /// Travel-time error (s).
    pub arrival_tt_error: Vec<f64>,
    /// Station correction (s).
    pub arrival_delay: Vec<f64>,
    /// Event of each dropped pick.
    pub dropped_event: Vec<i64>,
    /// Dropped input pick.
    pub dropped_pick: Vec<i64>,
    /// [`super::DropReason`] code.
    pub dropped_reason: Vec<i64>,
    /// Event of each scatter sample.
    pub scatter_event: Vec<i64>,
    /// Scatter samples `(k, 4)`: x, y, z, value.
    pub scatter: Array2<f64>,
    /// Event of each pdf cell.
    pub pdf_event: Vec<i64>,
    /// Pdf cells `(k, 7)`: x, y, z, dx, dy, dz, ln pdf.
    pub pdf: Array2<f64>,
}

fn rows<const N: usize>(v: Vec<[f64; N]>) -> Array2<f64> {
    let n = v.len();
    Array2::from_shape_vec((n, N), v.into_flattened()).expect("row length")
}

impl Locations {
    /// Columns of per-event results (event `e` is `events[e]`).
    pub fn from_events(events: &[EventLocation], legacy: bool) -> Self {
        let mut o = Locations::default();
        let (mut hypo, mut expect, mut latlon, mut cov) = (vec![], vec![], vec![], vec![]);
        let (mut ell, mut hor, mut qml) = (vec![], vec![], vec![]);
        let (mut sta, mut scat, mut pdf) = (vec![], vec![], vec![]);
        for (e, l) in events.iter().enumerate() {
            let e = e as i64;
            o.status.push(l.status as i64);
            o.reason.push(l.reason as i64);
            o.failure_index
                .push(l.failure_index.map_or(-1, |i| i as i64));
            hypo.push(l.hypocenter);
            o.origin_time.push(l.origin_time);
            o.origin_time_uncertainty.push(l.origin_time_uncertainty);
            o.latitude.push(l.latitude);
            o.longitude.push(l.longitude);
            o.prob_max.push(l.prob_max);
            o.misfit.push(l.misfit);
            o.misfit_max.push(l.misfit_max);
            o.rms.push(l.rms);
            o.n_phases.push(l.nphs as i64);
            o.gap.push(l.gap);
            o.gap_secondary.push(l.gap_secondary);
            o.associated_phase_count
                .push(l.associated_phase_count as i64);
            o.used_station_count.push(l.used_station_count as i64);
            o.min_distance.push(l.min_distance);
            o.max_distance.push(l.max_distance);
            o.median_distance.push(l.median_distance);
            o.vp_vs.push(l.vp_vs);
            o.vp_vs_pairs.push(l.vp_vs_pairs as i64);
            expect.push(l.expectation);
            latlon.push(l.expectation_latlon);
            cov.extend(l.covariance.iter().flatten());
            let el = &l.ellipsoid;
            ell.push([
                el.az1, el.dip1, el.len1, el.az2, el.dip2, el.len2, el.az3, el.dip3, el.len3,
            ]);
            let h = &l.ellipse;
            hor.push([h.az1, h.len1, h.len2]);
            qml.push(qml_confidence_ellipsoid(&l.ellipsoid, legacy).unwrap_or([f64::NAN; 6]));
            o.search.push(l.search.clone());
            for a in &l.arrivals {
                o.arrival_event.push(e);
                o.arrival_pick.push(a.pick as i64);
                o.arrival_ignored.push(a.ignored as i64);
                o.arrival_travel_time.push(a.travel_time);
                o.arrival_residual.push(a.residual);
                o.arrival_weight.push(a.weight);
                sta.push(a.station);
                o.arrival_distance.push(a.distance);
                o.arrival_azimuth.push(a.azimuth);
                o.arrival_ray_azimuth.push(a.ray_azimuth);
                o.arrival_ray_dip.push(a.ray_dip);
                o.arrival_ray_quality.push(a.ray_quality);
                o.arrival_tt_error.push(a.tt_error);
                o.arrival_delay.push(a.delay);
            }
            for &(pick, reason) in &l.dropped {
                o.dropped_event.push(e);
                o.dropped_pick.push(pick as i64);
                o.dropped_reason.push(reason as i64);
            }
            o.scatter_event
                .extend(std::iter::repeat_n(e, l.scatter.len()));
            scat.extend_from_slice(&l.scatter);
            o.pdf_event.extend(std::iter::repeat_n(e, l.pdf.len()));
            pdf.extend_from_slice(&l.pdf);
        }
        let n = events.len();
        o.hypocenter = rows(hypo);
        o.expectation = rows(expect);
        o.expectation_latlon = rows(latlon);
        o.covariance = Array3::from_shape_vec((n, 3, 3), cov).expect("9 per event");
        o.ellipsoid = rows(ell);
        o.ellipse = rows(hor);
        o.confidence_ellipsoid = rows(qml);
        o.arrival_station = rows(sta);
        o.scatter = rows(scat);
        o.pdf = rows(pdf);
        o
    }
}
