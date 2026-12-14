//! Algorithm parameters: the numeric lines of the control file plus the
//! auxiliary parameters of `grow_params.f90` (the namelist).

use crate::error::{GrowClustError, Result};

/// Misfit norm of the shrinking-box grid search (`irelonorm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    /// Sum of absolute residuals about their median (`irelonorm = 1`).
    L1,
    /// Sum of squared residuals about their mean (`irelonorm = 2`).
    L2,
    /// Iteratively reweighted L1/L2 hybrid, `ROBOMEAN2` (`irelonorm = 3`).
    RobustL2,
}

impl Norm {
    /// The `irelonorm` code.
    pub fn code(self) -> i64 {
        match self {
            Norm::L1 => 1,
            Norm::L2 => 2,
            Norm::RobustL2 => 3,
        }
    }

    /// Norm from its `irelonorm` code.
    pub fn from_code(code: i64) -> Result<Self> {
        match code {
            1 => Ok(Norm::L1),
            2 => Ok(Norm::L2),
            3 => Ok(Norm::RobustL2),
            _ => Err(GrowClustError::param(
                "irelonorm",
                format!("must be 1, 2 or 3, got {code}"),
            )),
        }
    }
}

/// Bootstrap resampling scheme (`samp_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleType {
    /// Resample the differential times of each event pair independently, so
    /// every pair keeps its number of observations (`samp_type = 1`).
    PerPair,
    /// Resample the whole differential-time vector at once, so the number of
    /// observations per pair varies (`samp_type = 2`, the default).
    Global,
}

impl SampleType {
    /// The `samp_type` code.
    pub fn code(self) -> i64 {
        match self {
            SampleType::PerPair => 1,
            SampleType::Global => 2,
        }
    }

    /// Sample type from its `samp_type` code.
    pub fn from_code(code: i64) -> Result<Self> {
        match code {
            1 => Ok(SampleType::PerPair),
            2 => Ok(SampleType::Global),
            _ => Err(GrowClustError::param(
                "samp_type",
                format!("must be 1 or 2, got {code}"),
            )),
        }
    }
}

/// Meaning of the first column of the velocity model (`vzmodel_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VzModelType {
    /// Depth below the surface in km (`vzmodel_type = 1`; 3 is an alias).
    Depth,
    /// Radius from the Earth's center in km (`vzmodel_type = 2`).
    Radius,
}

impl VzModelType {
    /// The `vzmodel_type` code.
    pub fn code(self) -> i64 {
        match self {
            VzModelType::Depth => 1,
            VzModelType::Radius => 2,
        }
    }

    /// Model type from its `vzmodel_type` code.
    pub fn from_code(code: i64) -> Result<Self> {
        match code {
            1 | 3 => Ok(VzModelType::Depth),
            2 => Ok(VzModelType::Radius),
            _ => Err(GrowClustError::param(
                "vzmodel_type",
                format!("must be 1, 2 or 3, got {code}"),
            )),
        }
    }
}

/// Sign convention of differential times (`tdif_fmt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TdifFormat {
    /// dt = t(event 1) - t(event 2) (`tdif_fmt = 12`): the HypoDD dt.cc and
    /// aseis convention, and the default.
    T1MinusT2,
    /// dt = t(event 2) - t(event 1) (`tdif_fmt = 21`).
    T2MinusT1,
}

impl TdifFormat {
    /// The `tdif_fmt` code.
    pub fn code(self) -> i64 {
        match self {
            TdifFormat::T1MinusT2 => 12,
            TdifFormat::T2MinusT1 => 21,
        }
    }

    /// Convention from its `tdif_fmt` code.
    pub fn from_code(code: i64) -> Result<Self> {
        match code {
            12 => Ok(TdifFormat::T1MinusT2),
            21 => Ok(TdifFormat::T2MinusT1),
            _ => Err(GrowClustError::param(
                "tdif_fmt",
                format!("must be 12 or 21, got {code}"),
            )),
        }
    }

    /// Factor turning a differential time into t(event 2) - t(event 1), the
    /// convention used internally (as in the original).
    pub(crate) fn sign(self) -> f64 {
        match self {
            TdifFormat::T1MinusT2 => -1.0,
            TdifFormat::T2MinusT1 => 1.0,
        }
    }
}

/// Elevation of the top of the velocity model. Event depths, given and
/// returned, stay below elevation 0; the datum is added to them internally.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Datum {
    /// Elevation 0 (the original with station formats 0 and 1).
    Zero,
    /// The mean elevation of the stations referenced by the differential
    /// times (the original with station format 2, whose station lists hold
    /// only the stations used).
    MeanStationElevation,
    /// This elevation (km).
    Km(f64),
}

/// All GrowClust parameters. [`Config::default`] gives the values of the
/// example control file (`ssprings.inp`) and of `grow_params.f90`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    // ---- control file, line 11 ----
    /// Vp/Vs ratio used where the model's Vs is 0 (values below 0.01 select
    /// sqrt(3)).
    pub vpvs_factor: f64,
    /// Minimum P ray parameter (s/km) of the travel-time tables: negative
    /// selects the original's fixed 0.133 (P) and 0.238 (S), documented
    /// there as 1/7.5 and sqrt(3)/7.5 although sqrt(3)/7.5 is 0.231; 0
    /// keeps all first arrivals.
    pub rayparam_min: f64,
    // ---- control file, lines 12-13 ----
    /// Minimum depth of the travel-time tables (km).
    pub tt_dep0: f64,
    /// Maximum depth of the travel-time tables (km).
    pub tt_dep1: f64,
    /// Depth spacing of the travel-time tables (km); also the velocity model
    /// interpolation interval.
    pub tt_ddep: f64,
    /// Minimum distance of the travel-time tables (km).
    pub tt_del0: f64,
    /// Maximum distance of the travel-time tables (km).
    pub tt_del1: f64,
    /// Distance spacing of the travel-time tables (km).
    pub tt_ddel: f64,
    // ---- control file, line 14 ----
    /// Minimum correlation coefficient of a "good" observation (similarity
    /// coefficient and pair selection).
    pub rmin: f64,
    /// Maximum station distance of a "good" observation (km).
    pub delmax: f64,
    /// Maximum RMS differential-time residual to join clusters (s).
    pub rmsmax: f64,
    // ---- control file, line 15 ----
    /// Minimum average correlation coefficient to keep an event pair.
    pub rpsavgmin: f64,
    /// Minimum correlation coefficient to keep an observation.
    pub rmincut: f64,
    /// Minimum number of good observations to keep an event pair.
    pub ngoodmin: usize,
    /// Keep only P-phase differential times (`iponly = 1`).
    pub p_only: bool,
    // ---- control file, line 16 ----
    /// Number of bootstrap resamples (0 disables the bootstrap; uncertainty
    /// statistics need at least 3; at most [`MAX_BOOT`], and `nboot` times
    /// the number of events at most [`MAX_BOOT_VALUES`]).
    pub nboot: usize,
    /// Minimum cluster size written to the cluster file.
    pub nbranch_min: usize,
    // ---- grow_params ----
    /// Maximum catalog distance between cluster centroids to join them (km).
    pub distmax: f64,
    /// Maximum relocated distance between cluster centroids to join them (km).
    pub distmax2: f64,
    /// Minimum cluster size for the centroid shift tests.
    pub nclustshiftmin: usize,
    /// Maximum horizontal centroid shift when joining clusters (km).
    pub hshiftmax: f64,
    /// Maximum vertical centroid shift when joining clusters (km).
    pub vshiftmax: f64,
    /// Maximum median absolute residual to join clusters (s).
    pub rmedmax: f64,
    /// Initial width of the shrinking search box (km).
    pub boxwid: f64,
    /// Number of shrinking-box iterations.
    pub nit: usize,
    /// Misfit norm.
    pub norm: Norm,
    /// Maximum absolute differential time accepted (s).
    pub tdifmax: f64,
    /// Bootstrap random seed.
    pub seed: u64,
    /// RMS value written to files for events without residuals (the
    /// in-memory results use NaN).
    pub rms_nan: f64,
    /// MAD value written to files for events without bootstrap errors.
    pub mad_nan: f64,
    /// Standard-error value written to files for events without bootstrap
    /// errors.
    pub se_nan: f64,
    /// Bootstrap resampling scheme.
    pub samp_type: SampleType,
    /// Meaning of the velocity model's first column.
    pub vzmodel_type: VzModelType,
    // ---- inputs ----
    /// Reference level of depths (the original uses the mean station
    /// elevation for station list format 2, else zero).
    pub datum: Datum,
    /// Sign convention of the differential times (`tdif_fmt` of the control
    /// file).
    pub tdif_fmt: TdifFormat,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            vpvs_factor: 1.732,
            rayparam_min: 0.0,
            tt_dep0: 0.0,
            tt_dep1: 26.0,
            tt_ddep: 1.0,
            tt_del0: 0.0,
            tt_del1: 200.0,
            tt_ddel: 2.0,
            rmin: 0.6,
            delmax: 80.0,
            rmsmax: 0.2,
            rpsavgmin: 0.0,
            rmincut: 0.0,
            ngoodmin: 0,
            p_only: false,
            nboot: 0,
            nbranch_min: 1,
            distmax: 8.0,
            distmax2: 6.0,
            nclustshiftmin: 1,
            hshiftmax: 2.0,
            vshiftmax: 2.0,
            rmedmax: 0.10,
            boxwid: 3.0,
            nit: 15,
            norm: Norm::L1,
            tdifmax: 30.0,
            seed: 0,
            rms_nan: 0.0,
            mad_nan: -1.0,
            se_nan: -1.0,
            samp_type: SampleType::Global,
            vzmodel_type: VzModelType::Depth,
            datum: Datum::Zero,
            tdif_fmt: TdifFormat::T1MinusT2,
        }
    }
}

/// Largest number of bootstrap resamples.
pub const MAX_BOOT: usize = 100_000;
/// Largest `nboot` times the number of events: the bootstrap keeps six
/// `nboot x n_events` arrays (8 bytes per value, about 1 GB at the limit).
pub const MAX_BOOT_VALUES: usize = 20_000_000;
/// Largest number of nodes along one travel-time table axis.
pub(crate) const MAX_GRID_NODES: usize = 10_000_000;

/// Number of grid nodes from `lo` to `hi` with spacing `step`, as the
/// original computes it (`floor((hi + step/10 - lo)/step) + 1`); `None`
/// unless it is between 1 and [`MAX_GRID_NODES`].
pub(crate) fn grid_count(lo: f64, hi: f64, step: f64) -> Option<usize> {
    let n = ((hi + step / 10.0 - lo) / step).floor();
    (n >= 0.0 && n < MAX_GRID_NODES as f64).then(|| n as usize + 1)
}

impl Config {
    /// Effective Vp/Vs ratio (values below 0.01 mean sqrt(3)).
    pub fn effective_vpvs(&self) -> f64 {
        if self.vpvs_factor < 0.01 {
            3f64.sqrt()
        } else {
            self.vpvs_factor
        }
    }

    /// Minimum ray parameters (P, S) of the travel-time tables.
    pub fn ray_parameter_cuts(&self) -> (f64, f64) {
        if self.rayparam_min < 0.0 {
            (0.133, 0.238)
        } else {
            (self.rayparam_min, self.rayparam_min * self.effective_vpvs())
        }
    }

    /// Check the parameters (`INPUT_CHECK` and `PARAM_CHECK` of the
    /// original, without its array-size limits, plus checks for values that
    /// would make the original divide by zero or loop forever).
    pub fn validate(&self) -> Result<()> {
        let finite: [(&'static str, f64); 22] = [
            ("vpvs_factor", self.vpvs_factor),
            ("rayparam_min", self.rayparam_min),
            ("tt_dep0", self.tt_dep0),
            ("tt_dep1", self.tt_dep1),
            ("tt_ddep", self.tt_ddep),
            ("tt_del0", self.tt_del0),
            ("tt_del1", self.tt_del1),
            ("tt_ddel", self.tt_ddel),
            ("rmin", self.rmin),
            ("delmax", self.delmax),
            ("rmsmax", self.rmsmax),
            ("rpsavgmin", self.rpsavgmin),
            ("rmincut", self.rmincut),
            ("distmax", self.distmax),
            ("distmax2", self.distmax2),
            ("hshiftmax", self.hshiftmax),
            ("vshiftmax", self.vshiftmax),
            ("rmedmax", self.rmedmax),
            ("boxwid", self.boxwid),
            ("tdifmax", self.tdifmax),
            ("rms_nan", self.rms_nan),
            ("mad_nan", self.mad_nan),
        ];
        for (name, v) in finite {
            if !v.is_finite() {
                return Err(GrowClustError::param(
                    name,
                    format!("must be finite, got {v}"),
                ));
            }
        }
        if !self.se_nan.is_finite() {
            return Err(GrowClustError::param("SE_nan", "must be finite"));
        }
        if let Datum::Km(d) = self.datum
            && !d.is_finite()
        {
            return Err(GrowClustError::param("datum", "must be finite"));
        }
        if self.nboot > MAX_BOOT {
            return Err(GrowClustError::param(
                "nboot",
                format!("must be at most {MAX_BOOT}, got {}", self.nboot),
            ));
        }
        if self.tt_dep0 < 0.0 || self.tt_dep1 < self.tt_dep0 || self.tt_ddep > self.tt_dep1 {
            return Err(GrowClustError::param(
                "tt_dep0, tt_dep1, tt_ddep",
                "need 0 <= tt_dep0 <= tt_dep1 and tt_ddep <= tt_dep1",
            ));
        }
        if self.tt_del0 < 0.0 || self.tt_del1 < self.tt_del0 || self.tt_ddel > self.tt_del1 {
            return Err(GrowClustError::param(
                "tt_del0, tt_del1, tt_ddel",
                "need 0 <= tt_del0 <= tt_del1 and tt_ddel <= tt_del1",
            ));
        }
        if self.tt_ddep <= 0.0 {
            return Err(GrowClustError::param("tt_ddep", "must be positive"));
        }
        if self.tt_ddel <= 0.0 {
            return Err(GrowClustError::param("tt_ddel", "must be positive"));
        }
        // GET_TT_FAST takes the spacing from the first two nodes.
        let nodes = |n: Option<usize>| n.is_some_and(|n| n >= 2);
        if !nodes(grid_count(self.tt_dep0, self.tt_dep1, self.tt_ddep)) {
            return Err(GrowClustError::param(
                "tt_dep0, tt_dep1, tt_ddep",
                format!("table needs 2 to {MAX_GRID_NODES} depths"),
            ));
        }
        if !nodes(grid_count(self.tt_del0, self.tt_del1, self.tt_ddel)) {
            return Err(GrowClustError::param(
                "tt_del0, tt_del1, tt_ddel",
                format!("table needs 2 to {MAX_GRID_NODES} distances"),
            ));
        }
        if self.rmsmax <= 0.0 {
            return Err(GrowClustError::param("rmsmax", "must be positive"));
        }
        if self.delmax <= 0.0 {
            return Err(GrowClustError::param("delmax", "must be positive"));
        }
        if self.hshiftmax <= 0.0 {
            return Err(GrowClustError::param("hshiftmax", "must be positive"));
        }
        if self.vshiftmax <= 0.0 {
            return Err(GrowClustError::param("vshiftmax", "must be positive"));
        }
        if self.rmedmax < 0.0 {
            return Err(GrowClustError::param("rmedmax", "must not be negative"));
        }
        if self.boxwid <= 0.0 {
            return Err(GrowClustError::param("boxwid", "must be positive"));
        }
        if self.nit == 0 {
            return Err(GrowClustError::param("nit", "must be at least 1"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid_and_match_grow_params() {
        let c = Config::default();
        c.validate().unwrap();
        assert_eq!(c.nit, 15);
        assert_eq!(c.norm, Norm::L1);
        assert_eq!(c.samp_type, SampleType::Global);
        assert_eq!(c.effective_vpvs(), 1.732);
        assert_eq!(c.ray_parameter_cuts(), (0.0, 0.0));
    }

    #[test]
    fn vpvs_and_ray_parameter_defaults() {
        let c = Config {
            vpvs_factor: 0.0,
            rayparam_min: -1.0,
            ..Config::default()
        };
        assert_eq!(c.effective_vpvs(), 3f64.sqrt());
        assert_eq!(c.ray_parameter_cuts(), (0.133, 0.238));
        let c = Config {
            rayparam_min: 0.1,
            vpvs_factor: 2.0,
            ..Config::default()
        };
        assert_eq!(c.ray_parameter_cuts(), (0.1, 0.2));
    }

    #[test]
    fn codes_round_trip() {
        for n in [Norm::L1, Norm::L2, Norm::RobustL2] {
            assert_eq!(Norm::from_code(n.code()).unwrap(), n);
        }
        for s in [SampleType::PerPair, SampleType::Global] {
            assert_eq!(SampleType::from_code(s.code()).unwrap(), s);
        }
        for v in [VzModelType::Depth, VzModelType::Radius] {
            assert_eq!(VzModelType::from_code(v.code()).unwrap(), v);
        }
        assert_eq!(VzModelType::from_code(3).unwrap(), VzModelType::Depth);
        assert!(Norm::from_code(0).is_err());
        assert!(SampleType::from_code(3).is_err());
        assert!(VzModelType::from_code(4).is_err());
        for t in [TdifFormat::T1MinusT2, TdifFormat::T2MinusT1] {
            assert_eq!(TdifFormat::from_code(t.code()).unwrap(), t);
        }
        assert!(TdifFormat::from_code(11).is_err());
        assert_eq!(TdifFormat::T1MinusT2.sign(), -1.0);
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        let bad: Vec<Config> = vec![
            Config {
                vpvs_factor: f64::NAN,
                ..Config::default()
            },
            Config {
                se_nan: f64::INFINITY,
                ..Config::default()
            },
            Config {
                tt_dep0: -1.0,
                ..Config::default()
            },
            Config {
                tt_del1: -1.0,
                ..Config::default()
            },
            Config {
                tt_ddep: 0.0,
                ..Config::default()
            },
            Config {
                tt_ddel: -1.0,
                tt_del0: 0.0,
                ..Config::default()
            },
            Config {
                tt_dep1: 0.0,
                tt_ddep: 0.0,
                ..Config::default()
            },
            Config {
                tt_dep0: 5.0,
                tt_dep1: 5.0,
                tt_ddep: 5.0,
                ..Config::default()
            },
            Config {
                tt_del0: 5.0,
                tt_del1: 5.0,
                tt_ddel: 5.0,
                ..Config::default()
            },
            Config {
                rmsmax: 0.0,
                ..Config::default()
            },
            Config {
                delmax: 0.0,
                ..Config::default()
            },
            Config {
                hshiftmax: 0.0,
                ..Config::default()
            },
            Config {
                vshiftmax: 0.0,
                ..Config::default()
            },
            Config {
                rmedmax: -0.1,
                ..Config::default()
            },
            Config {
                boxwid: 0.0,
                ..Config::default()
            },
            Config {
                nit: 0,
                ..Config::default()
            },
            Config {
                tt_ddep: 1e-20,
                ..Config::default()
            },
            Config {
                tt_ddel: 1e-300,
                ..Config::default()
            },
            Config {
                nboot: MAX_BOOT + 1,
                ..Config::default()
            },
            Config {
                datum: Datum::Km(f64::NAN),
                ..Config::default()
            },
        ];
        for c in bad {
            assert!(c.validate().is_err(), "{c:?}");
        }
    }

    #[test]
    fn grid_count_matches_original() {
        assert_eq!(grid_count(0.0, 26.0, 1.0), Some(27));
        assert_eq!(grid_count(0.0, 200.0, 2.0), Some(101));
        assert_eq!(grid_count(0.0, 0.95, 0.1), Some(10));
        // sizes that would overflow, NaN, and negative counts
        assert_eq!(grid_count(0.0, 1.0, 1e-300), None);
        assert_eq!(grid_count(0.0, f64::NAN, 1.0), None);
        assert_eq!(grid_count(5.0, 1.0, 1.0), None);
    }
}
