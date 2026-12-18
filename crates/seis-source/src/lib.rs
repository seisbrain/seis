//! Earthquake source parameters and magnitudes: displacement spectra of
//! P or S waves, fits of the Brune (1970) source model (or a general
//! spectral shape) with whole-path attenuation, seismic moment, corner
//! frequency, source radius, stress drop, radiated energy, apparent
//! stress, moment and energy magnitudes, peak ground motion and local
//! magnitude. All quantities are in SI base units (m, s, Hz, m/s, kg/m³,
//! N·m, J, Pa); angles in degrees.
//!
//! The spectral method follows SourceSpec (Satriano, C., 2025, SourceSpec
//! – Earthquake source parameters from P- or S-wave displacement spectra,
//! doi:10.5281/zenodo.3688587; <https://github.com/SeismicSource/sourcespec>),
//! Copyright 2012-2025 Claudio Satriano, with Emanuela Matrullo and Agnes
//! Chounet (2013-2014), licensed under the CeCILL Free Software License
//! Agreement v2.1, which is GPL-compatible (its Article 5.3.4). This crate
//! is written from the published method and the papers SourceSpec cites,
//! following SourceSpec's choices (see `PORTING.md`); it is distributed
//! under the repository's GPL-3.0-only license. The Wood-Anderson poles
//! and zeros and the seismometer simulation are those of ObsPy 1.5.2
//! (``obspy.signal.invsim``), Copyright The ObsPy Development Team, LGPL-3.0.
//!
//! # Modules
//!
//! * [`model`]: the Brune model and general spectral shapes in magnitude
//!   units, Mw (IASPEI 2013) and Me (Choy & Boatwright 1995), source
//!   radius, stress drop, radiation pattern, geometric spreading and the
//!   moment coefficient.
//! * [`spectrum`]: signal and noise displacement spectra with SourceSpec's
//!   windowing, tapering, frequency-domain integration, log-frequency
//!   smoothing and noise weights.
//! * [`fit`]: the weighted bounded fit of each spectrum and the parameters
//!   derived from it, radiated energy included.
//! * [`stats`]: event averages with outlier rejection.
//! * [`peaks`]: peak ground motion and horizontal combinations.
//! * [`local`]: Wood-Anderson simulation and local magnitude.
//! * [`tensor`]: moment tensors: scalar moment, ISO, CLVD and DC parts
//!   (Vavryčuk, 2001), nodal planes and principal axes.
//!
//! Every batch function processes its rows in parallel on the current
//! rayon pool; each row depends only on its own inputs, so results do not
//! depend on the number of threads. Nothing is random.

pub mod error;
pub mod fit;
pub mod local;
pub mod model;
pub mod peaks;
pub mod spectrum;
pub mod stats;
pub mod tensor;

pub use error::{Result, SourceError};
