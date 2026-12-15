//! HASH: first-motion and S/P amplitude ratio focal mechanisms.
//!
//! A Rust rewrite of HASH v1.2 by Jeanne L. Hardebeck and Peter M. Shearer
//! (U.S. Geological Survey and Scripps Institution of Oceanography), a US
//! Government public domain work distributed by the USGS:
//!
//! * Hardebeck, J. L. & Shearer, P. M. (2002). A new method for determining
//!   first-motion focal mechanisms. *BSSA* 92(6), 2264-2276.
//! * Hardebeck, J. L. & Shearer, P. M. (2003). Using S/P amplitude ratios to
//!   constrain the focal mechanisms of small earthquakes. *BSSA* 93(6),
//!   2434-2444.
//!
//! The original Fortran 77 sources are in ``vendor/hash``; differences from
//! them are listed in ``PORTING.md``.
//!
//! Layout of the API, each function taking ``ndarray`` views (any strides)
//! of ``f64``, ``i64`` and ``bool`` and returning owned results:
//!
//! * [`driver::focal_mechanisms`]: the complete per-event procedure for many
//!   events (flat per-observation arrays plus per-event offsets), with
//!   results as columns ([`FocalMechanisms`]).
//! * [`search`]: grid searches over Monte-Carlo trials of the rays
//!   (FOCALMC, FOCALAMP_MC) and the random subset of acceptable mechanisms.
//! * [`prob`]: preferred mechanism and its uncertainty (MECH_PROB).
//! * [`misfit`]: misfit, station distribution ratio and gaps (GET_MISF,
//!   GET_MISF_AMP, GET_GAP).
//! * [`table`]: takeoff angles from 1D velocity models (MK_TABLE, GET_TTS).
//! * [`grid`]: the grid of trial mechanisms.
//! * [`files`]: readers of HASH's own input files (phase cards,
//!   amplitudes, S/P corrections, polarity reversals, stations, velocity
//!   profiles).
//!
//! Angles are in degrees. Takeoff angles of [`driver::focal_mechanisms`]
//! (input and output) are measured from the downward vertical, as in QuakeML
//! and the rest of aseis. The ported modules ([`search`], [`misfit`],
//! [`table`]) keep HASH's convention, measured from the upward vertical
//! (``180`` minus the former), so below 90 is upgoing there. Polarities are
//! +1 (up) and -1 (down); 0 marks an S/P ratio observation.

mod amp;
pub mod driver;
pub mod error;
pub mod files;
pub mod grid;
mod kernel;
pub mod misfit;
pub mod prob;
pub mod search;
pub mod table;

pub use driver::{
    DEFAULT_DEPTH_SIGMA, EventResult, Events, Failure, FocalMechanisms, HashParams, MAX_EVENTS,
    MAX_OUTPUT_ROWS, MAX_TRIAL_RAYS, Mechanism, Observations, Quality, RaySource, focal_mechanisms,
};
pub use error::HashError;
pub use grid::RotationGrid;
pub use kernel::fit_kernel;
pub use table::{Lookup, MAX_TABLE_CELLS, TableGrid, TakeoffTable};

#[cfg(test)]
mod testutil {
    use crate::{
        Events, FocalMechanisms, HashError, HashParams, Observations, RaySource, TakeoffTable,
        focal_mechanisms,
    };

    #[path = "columns.rs"]
    mod columns;
    pub(crate) use columns::Columns;

    use crate::grid::RotationGrid;
    use crate::misfit::predicted_polarity;
    use aseis_core::geom::{dot, ray_vector};
    use ndarray::Array1;

    /// Polarities predicted by a mechanism (GET_MISF convention).
    pub(crate) fn polarities(azi: &[f64], the: &[f64], mech: [f64; 3]) -> Array1<i64> {
        azi.iter()
            .zip(the)
            .map(|(&a, &t)| predicted_polarity(t, a, mech))
            .collect()
    }

    /// Polarities predicted by grid orientation ``irot`` (FOCALMC
    /// convention).
    pub(crate) fn grid_polarities(
        grid: &RotationGrid,
        irot: usize,
        azi: &[f64],
        the: &[f64],
    ) -> Array1<i64> {
        let (b1, b3) = (grid.slip(irot), grid.normal(irot));
        azi.iter()
            .zip(the)
            .map(|(&a, &t)| {
                let r = ray_vector(t, a);
                if dot(&b1, &r) * dot(&b3, &r) > 0.0 {
                    1
                } else {
                    -1
                }
            })
            .collect()
    }

    /// A view of a slice.
    pub(crate) fn v(x: &[f64]) -> ndarray::ArrayView1<'_, f64> {
        ndarray::aview1(x)
    }
}
