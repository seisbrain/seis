//! Instrument responses in Rust: evaluating responses (ObsPy's
//! ``Response.get_evalresp_response``) and removing them from traces
//! (``Trace.remove_response``), many traces at once in parallel, each
//! distinct response evaluated once.
//!
//! Response evaluation reproduces evalresp as ObsPy 1.5.2 calls it. Its
//! rules were established by black-box probes through ObsPy's public API
//! only; evalresp's source code was not read or ported. The deconvolution
//! pipeline (``Trace.remove_response``, ``invert_spectrum``,
//! ``cosine_sac_taper``, ``cosine_taper``, ``_npts2nfft``), the unit table
//! and the response-list interpolation follow ObsPy 1.5.2
//! (``obspy.core.trace``, ``obspy.core.inventory.response``,
//! ``obspy.signal.invsim``, ``obspy.signal.util``), Copyright The ObsPy
//! Development Team, licensed under the GNU Lesser General Public License
//! v3 (LGPL-3.0); see Krischer, L., et al. (2015), ObsPy: a bridge for
//! seismology into the scientific Python ecosystem, Computational Science
//! & Discovery, 8, 014003, doi:10.1088/1749-4699/8/1/014003. The response
//! list's phase unwrapping follows ObsPy PR #3803. The cubic spline
//! matches SciPy's ``InterpolatedUnivariateSpline`` (FITPACK, P. Dierckx;
//! SciPy, BSD 3-Clause License). This crate is distributed under the
//! repository's GPL-3.0-only license.
//!
//! # Overview
//!
//! * [`model`]: the response model (stages, gains, decimation, units),
//!   independent of ObsPy.
//! * [`plan`]: each stage as a scalar times a frequency-dependent shape,
//!   with evalresp's normalization rules.
//! * [`spectrum::spectrum`]: a response on any frequency grid.
//! * [`deconvolve::remove_response`] and [`deconvolve::Removal`]: the
//!   ``remove_response`` pipeline over many traces.
//!
//! See `PORTING.md` for the rules and for the differences from ObsPy.

pub mod deconvolve;
pub mod error;
pub mod fir;
pub mod grid;
pub mod model;
pub mod plan;
pub mod shape;
pub mod spectrum;
pub mod spline;
pub mod units;

pub use error::{ResponseError, Result};
