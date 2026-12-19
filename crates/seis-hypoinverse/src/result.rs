//! Location results as columns.

use ndarray::{Array2, Array3};

/// Outcome of locating one event ([`Locations::status`] holds the codes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Located with at least `min_stations` weighted readings (code 0).
    Located = 0,
    /// Located, but with fewer weighted readings than `min_stations`
    /// (Hypoinverse does not output such events) (code 1).
    TooFewReadings = 1,
    /// Not enough usable readings to solve (fewer than 3 stations, fewer
    /// than 4 readings, or fewer than 4 weighted readings left after
    /// weighting) (code 2).
    Insufficient = 2,
    /// A travel time could not be computed (code 3).
    TravelTimeFailure = 3,
    /// A pick of the event (see [`Locations::invalid_pick`]) or its trial
    /// is invalid (code 4).
    InvalidData = 4,
}

impl Status {
    /// Decode a status code.
    pub fn from_code(code: i64) -> Option<Self> {
        [
            Self::Located,
            Self::TooFewReadings,
            Self::Insufficient,
            Self::TravelTimeFailure,
            Self::InvalidData,
        ]
        .into_iter()
        .find(|s| *s as i64 == code)
    }
}

/// Remark on how the solution was obtained (column 82 of the summary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Remark {
    /// Converged normally.
    None,
    /// Convergence problems: iteration limit reached, steps damped or
    /// moved back on the last iteration, or weighting cancelled (`#`).
    Convergence,
    /// Depth fixed, or fewer than 4 resolved parameters (`-`).
    DepthFixed,
    /// Hypocenter fixed (`X`).
    HypocenterFixed,
    /// Hypocenter and origin time fixed (`O`).
    AllFixed,
}

impl Remark {
    /// The one-letter (ASCII) code of the summary record.
    pub fn code(self) -> u8 {
        match self {
            Self::None => b' ',
            Self::Convergence => b'#',
            Self::DepthFixed => b'-',
            Self::HypocenterFixed => b'X',
            Self::AllFixed => b'O',
        }
    }
}

/// One principal axis of the error ellipsoid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorAxis {
    /// Standard error along the axis (km), at most 99.
    pub length: f64,
    /// Azimuth, degrees clockwise from north.
    pub azimuth: f64,
    /// Dip, degrees down from horizontal.
    pub dip: f64,
}

impl ErrorAxis {
    /// An axis without values.
    pub const NAN: Self = Self {
        length: f64::NAN,
        azimuth: f64::NAN,
        dip: f64::NAN,
    };
}

/// Location of one event: a row of [`Locations`] (see there for the
/// meaning of each field).
#[derive(Debug, Clone, PartialEq)]
pub struct Location {
    pub status: Status,
    pub invalid_pick: i64,
    pub origin_time: f64,
    pub latitude: f64,
    pub longitude: f64,
    pub depth: f64,
    pub model_depth: f64,
    pub depth_datum: f64,
    pub datum_stations: i64,
    pub rms: f64,
    pub erh: f64,
    pub erz: f64,
    pub error_axes: [ErrorAxis; 3],
    pub covariance: [[f64; 4]; 4],
    pub singular_values: [f64; 4],
    pub n_weighted: i64,
    pub n_s_weighted: i64,
    pub n_valid: i64,
    pub gap: f64,
    pub min_distance: f64,
    pub iterations: i64,
    pub n_free: i64,
    pub remark: Remark,
    pub quality: u8,
    pub stopped_far: bool,
    pub trial_depth: f64,
}

impl Location {
    pub(crate) fn failed(status: Status, trial_depth: f64, iterations: i64) -> Self {
        Self {
            status,
            invalid_pick: -1,
            origin_time: f64::NAN,
            latitude: f64::NAN,
            longitude: f64::NAN,
            depth: f64::NAN,
            model_depth: f64::NAN,
            depth_datum: f64::NAN,
            datum_stations: 0,
            rms: f64::NAN,
            erh: f64::NAN,
            erz: f64::NAN,
            error_axes: [ErrorAxis::NAN; 3],
            covariance: [[f64::NAN; 4]; 4],
            singular_values: [f64::NAN; 4],
            n_weighted: 0,
            n_s_weighted: 0,
            n_valid: 0,
            gap: f64::NAN,
            min_distance: f64::NAN,
            iterations,
            n_free: 0,
            remark: Remark::None,
            quality: b' ',
            stopped_far: false,
            trial_depth,
        }
    }
}

/// Results of one pick (see [`Locations`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PickRow {
    pub residual: f64,
    pub weight: f64,
    pub distance: f64,
    pub azimuth: f64,
    pub takeoff: f64,
    pub travel_time: f64,
    pub delay: f64,
    pub importance: f64,
    pub skipped: bool,
}

impl PickRow {
    pub(crate) const NAN: Self = Self {
        residual: f64::NAN,
        weight: f64::NAN,
        distance: f64::NAN,
        azimuth: f64::NAN,
        takeoff: f64::NAN,
        travel_time: f64::NAN,
        delay: f64::NAN,
        importance: f64::NAN,
        skipped: false,
    };

    /// A pick left out by the time window (see [`Locations::pick_skipped`]).
    pub(crate) const SKIPPED: Self = Self {
        skipped: true,
        ..Self::NAN
    };
}

/// Results of [`crate::locate`] as columns: one row per event, and one
/// `pick_*` row per input pick in input order (row `i` belongs to input
/// pick `i`). Values that do not exist (a failed event, the picks of a
/// failed event, an error ellipse without a final inversion) are NaN.
#[derive(Debug, Clone, PartialEq)]
pub struct Locations {
    /// [`Status`] code of each event (0 located).
    pub status: Vec<i64>,
    /// For [`Status::InvalidData`]: the first invalid pick (input index),
    /// or -1 if the event's trial is invalid. -1 otherwise.
    pub invalid_pick: Vec<i64>,
    /// Origin time on the time scale of the picks.
    pub origin_time: Vec<f64>,
    /// Latitude, degrees north.
    pub latitude: Vec<f64>,
    /// Longitude, degrees east, in (-180, 180].
    pub longitude: Vec<f64>,
    /// Depth below sea level (km): `model_depth` minus the depth datum
    /// (Hypoinverse's geoid depth, archive columns 175-179). This is the
    /// depth the reference wrapper reports.
    pub depth: Vec<f64>,
    /// Depth in the model's convention (km): below the model surface, which
    /// the stations are on, for CRH and CRT models; below sea level for CRL
    /// and CRV models.
    pub model_depth: Vec<f64>,
    /// Depth datum (m above sea level): for CRH and CRT models the mean
    /// elevation of up to 5 close stations (`hydatum.for`), else 0.
    pub depth_datum: Vec<f64>,
    /// Number of stations averaged for the depth datum.
    pub datum_stations: Vec<i64>,
    /// Weighted RMS travel time residual (s).
    pub rms: Vec<f64>,
    /// Horizontal error (km), largest horizontal projection of the principal
    /// standard errors.
    pub erh: Vec<f64>,
    /// Depth error (km), largest vertical projection.
    pub erz: Vec<f64>,
    /// Principal standard errors (km) of the error ellipsoid, largest
    /// first, shape `(n_events, 3)`.
    pub error_axis_length: Array2<f64>,
    /// Azimuths (degrees clockwise from north) of the principal axes.
    pub error_axis_azimuth: Array2<f64>,
    /// Dips (degrees down from horizontal) of the principal axes.
    pub error_axis_dip: Array2<f64>,
    /// Covariance of (origin time, north, east, depth) in s and km, shape
    /// `(n_events, 4, 4)`.
    pub covariance: Array3<f64>,
    /// Singular values of the final weighted derivative matrix (an
    /// origin-time column with no unit, spatial columns in s/km, so no
    /// single unit applies), shape `(n_events, 4)`.
    pub singular_values: Array2<f64>,
    /// Number of readings with final weight above 0.1.
    pub n_weighted: Vec<i64>,
    /// Number of S readings with final weight above 0.1.
    pub n_s_weighted: Vec<i64>,
    /// Number of readings with weight codes below 4.
    pub n_valid: Vec<i64>,
    /// Largest azimuthal gap between stations with weights of 0.1 or more
    /// (degrees).
    pub gap: Vec<f64>,
    /// Distance to the closest station with a weight of 0.1 or more (km).
    pub min_distance: Vec<f64>,
    /// Number of iterations.
    pub iterations: Vec<i64>,
    /// Number of resolved parameters in the last inversion.
    pub n_free: Vec<i64>,
    /// [`Remark`] code (ASCII) of each event.
    pub remark: Vec<u8>,
    /// HYPO71 quality letter (ASCII `A`-`D`, blank for failed events).
    pub quality: Vec<u8>,
    /// Iterations stopped because the second closest station was beyond
    /// `damping.d2far`.
    pub stopped_far: Vec<bool>,
    /// Trial depth (km, model depth) of the solution, as given: near a layer
    /// top the iterations start elsewhere (see `Config::trial_depths`).
    pub trial_depth: Vec<f64>,

    /// Observed minus calculated arrival time (s), including delays.
    pub pick_residual: Vec<f64>,
    /// Final normalized weight.
    pub pick_weight: Vec<f64>,
    /// Epicentral distance (km).
    pub pick_distance: Vec<f64>,
    /// Azimuth from the epicenter to the station (degrees, 0-360).
    pub pick_azimuth: Vec<f64>,
    /// Takeoff angle at the source (degrees from down).
    pub pick_takeoff: Vec<f64>,
    /// Calculated travel time without the station delay (s).
    pub pick_travel_time: Vec<f64>,
    /// Station delay applied (s).
    pub pick_delay: Vec<f64>,
    /// Importance (diagonal of the data resolution matrix).
    pub pick_importance: Vec<f64>,
    /// Pick left out because its minute is more than
    /// [`crate::PHASE_WINDOW_MINUTES`] from the event's reference minute
    /// (its other `pick_*` values are NaN).
    pub pick_skipped: Vec<bool>,
}

impl Locations {
    /// Gather per-event results into columns.
    pub(crate) fn collect(results: Vec<(Location, Vec<PickRow>)>) -> Self {
        let n = results.len();
        let m: usize = results.iter().map(|r| r.1.len()).sum();
        let mut out = Self {
            status: Vec::with_capacity(n),
            invalid_pick: Vec::with_capacity(n),
            origin_time: Vec::with_capacity(n),
            latitude: Vec::with_capacity(n),
            longitude: Vec::with_capacity(n),
            depth: Vec::with_capacity(n),
            model_depth: Vec::with_capacity(n),
            depth_datum: Vec::with_capacity(n),
            datum_stations: Vec::with_capacity(n),
            rms: Vec::with_capacity(n),
            erh: Vec::with_capacity(n),
            erz: Vec::with_capacity(n),
            error_axis_length: Array2::zeros((n, 3)),
            error_axis_azimuth: Array2::zeros((n, 3)),
            error_axis_dip: Array2::zeros((n, 3)),
            covariance: Array3::zeros((n, 4, 4)),
            singular_values: Array2::zeros((n, 4)),
            n_weighted: Vec::with_capacity(n),
            n_s_weighted: Vec::with_capacity(n),
            n_valid: Vec::with_capacity(n),
            gap: Vec::with_capacity(n),
            min_distance: Vec::with_capacity(n),
            iterations: Vec::with_capacity(n),
            n_free: Vec::with_capacity(n),
            remark: Vec::with_capacity(n),
            quality: Vec::with_capacity(n),
            stopped_far: Vec::with_capacity(n),
            trial_depth: Vec::with_capacity(n),
            pick_residual: Vec::with_capacity(m),
            pick_weight: Vec::with_capacity(m),
            pick_distance: Vec::with_capacity(m),
            pick_azimuth: Vec::with_capacity(m),
            pick_takeoff: Vec::with_capacity(m),
            pick_travel_time: Vec::with_capacity(m),
            pick_delay: Vec::with_capacity(m),
            pick_importance: Vec::with_capacity(m),
            pick_skipped: Vec::with_capacity(m),
        };
        for (e, (loc, picks)) in results.into_iter().enumerate() {
            out.status.push(loc.status as i64);
            out.invalid_pick.push(loc.invalid_pick);
            out.origin_time.push(loc.origin_time);
            out.latitude.push(loc.latitude);
            out.longitude.push(loc.longitude);
            out.depth.push(loc.depth);
            out.model_depth.push(loc.model_depth);
            out.depth_datum.push(loc.depth_datum);
            out.datum_stations.push(loc.datum_stations);
            out.rms.push(loc.rms);
            out.erh.push(loc.erh);
            out.erz.push(loc.erz);
            for (k, a) in loc.error_axes.iter().enumerate() {
                out.error_axis_length[[e, k]] = a.length;
                out.error_axis_azimuth[[e, k]] = a.azimuth;
                out.error_axis_dip[[e, k]] = a.dip;
            }
            for (i, row) in loc.covariance.iter().enumerate() {
                for (j, c) in row.iter().enumerate() {
                    out.covariance[[e, i, j]] = *c;
                }
            }
            for (k, s) in loc.singular_values.iter().enumerate() {
                out.singular_values[[e, k]] = *s;
            }
            out.n_weighted.push(loc.n_weighted);
            out.n_s_weighted.push(loc.n_s_weighted);
            out.n_valid.push(loc.n_valid);
            out.gap.push(loc.gap);
            out.min_distance.push(loc.min_distance);
            out.iterations.push(loc.iterations);
            out.n_free.push(loc.n_free);
            out.remark.push(loc.remark.code());
            out.quality.push(loc.quality);
            out.stopped_far.push(loc.stopped_far);
            out.trial_depth.push(loc.trial_depth);
            for p in picks {
                out.pick_residual.push(p.residual);
                out.pick_weight.push(p.weight);
                out.pick_distance.push(p.distance);
                out.pick_azimuth.push(p.azimuth);
                out.pick_takeoff.push(p.takeoff);
                out.pick_travel_time.push(p.travel_time);
                out.pick_delay.push(p.delay);
                out.pick_importance.push(p.importance);
                out.pick_skipped.push(p.skipped);
            }
        }
        out
    }

    /// Number of events.
    pub fn len(&self) -> usize {
        self.status.len()
    }

    /// Whether there are no events.
    pub fn is_empty(&self) -> bool {
        self.status.is_empty()
    }

    /// Event `e` as a [`Location`]. Panics if `e` is out of range.
    pub fn event(&self, e: usize) -> Location {
        let remark = match self.remark[e] {
            b'#' => Remark::Convergence,
            b'-' => Remark::DepthFixed,
            b'X' => Remark::HypocenterFixed,
            b'O' => Remark::AllFixed,
            _ => Remark::None,
        };
        Location {
            status: Status::from_code(self.status[e]).unwrap_or(Status::InvalidData),
            invalid_pick: self.invalid_pick[e],
            origin_time: self.origin_time[e],
            latitude: self.latitude[e],
            longitude: self.longitude[e],
            depth: self.depth[e],
            model_depth: self.model_depth[e],
            depth_datum: self.depth_datum[e],
            datum_stations: self.datum_stations[e],
            rms: self.rms[e],
            erh: self.erh[e],
            erz: self.erz[e],
            error_axes: [0, 1, 2].map(|k| ErrorAxis {
                length: self.error_axis_length[[e, k]],
                azimuth: self.error_axis_azimuth[[e, k]],
                dip: self.error_axis_dip[[e, k]],
            }),
            covariance: [0, 1, 2, 3].map(|i| [0, 1, 2, 3].map(|j| self.covariance[[e, i, j]])),
            singular_values: [0, 1, 2, 3].map(|k| self.singular_values[[e, k]]),
            n_weighted: self.n_weighted[e],
            n_s_weighted: self.n_s_weighted[e],
            n_valid: self.n_valid[e],
            gap: self.gap[e],
            min_distance: self.min_distance[e],
            iterations: self.iterations[e],
            n_free: self.n_free[e],
            remark,
            quality: self.quality[e],
            stopped_far: self.stopped_far[e],
            trial_depth: self.trial_depth[e],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes() {
        let remarks = [
            Remark::None,
            Remark::Convergence,
            Remark::DepthFixed,
            Remark::HypocenterFixed,
            Remark::AllFixed,
        ];
        let codes: Vec<u8> = remarks.iter().map(|r| r.code()).collect();
        assert_eq!(codes, b" #-XO");
        for code in 0..5 {
            assert_eq!(Status::from_code(code).unwrap() as i64, code);
        }
        assert_eq!(Status::from_code(5), None);
    }

    #[test]
    fn rows_and_columns() {
        let mut a = Location::failed(Status::Insufficient, 5.0, 2);
        a.covariance[1][2] = 3.0;
        a.error_axes[2].dip = 4.0;
        let mut b = Location::failed(Status::Located, 3.0, 7);
        b.invalid_pick = 1;
        let out = Locations::collect(vec![
            (a.clone(), vec![PickRow::NAN; 2]),
            (b.clone(), vec![]),
        ]);
        assert_eq!((out.len(), out.is_empty()), (2, false));
        assert_eq!(out.pick_residual.len(), 2);
        assert_eq!(out.status, vec![2, 0]);
        for (e, loc) in [a, b].iter().enumerate() {
            let back = out.event(e);
            // NaN fields compare unequal; compare their debug text.
            assert_eq!(format!("{back:?}"), format!("{loc:?}"));
        }
        for (code, remark) in b" #-XO".iter().zip([
            Remark::None,
            Remark::Convergence,
            Remark::DepthFixed,
            Remark::HypocenterFixed,
            Remark::AllFixed,
        ]) {
            let mut o = out.clone();
            o.remark[0] = *code;
            assert_eq!(o.event(0).remark, remark);
        }
    }
}
