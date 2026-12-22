//! What seis's programs take from ObsPy's waveform processing: Butterworth
//! filters, windows, ``Stream.merge`` and the times it compares, and
//! resampling; and what several of them add to a kernel of dasrust
//! (`butterworth`, `level`). Patches are processed by the crate ``dasrust``.
//!
//! Ported from ObsPy 1.5.2 (``obspy.core.trace``, ``obspy.core.stream``,
//! ``obspy.signal.filter``, ``obspy.signal.invsim.cosine_taper``,
//! ``obspy.signal.util._npts2nfft``, ``obspy.core.utcdatetime``),
//! Copyright The ObsPy Development Team, licensed under the GNU Lesser
//! General Public License v3 (LGPL-3.0); see Krischer, L., et al. (2015),
//! ObsPy: a bridge for seismology into the scientific Python ecosystem,
//! Computational Science & Discovery, 8, 014003,
//! doi:10.1088/1749-4699/8/1/014003. The filter design, windows,
//! ``sosfilt`` and the summation order of ``np.sum`` follow SciPy 1.18 and
//! NumPy 2, Copyright their developers, licensed under the BSD 3-Clause
//! License; see Virtanen, P., et al. (2020), SciPy 1.0: fundamental
//! algorithms for scientific computing in Python, Nature Methods, 17,
//! 261-272, doi:10.1038/s41592-019-0686-2. This crate is distributed under
//! the repository's GPL-3.0-only license.
//!
//! See `PORTING.md` for the differences from ObsPy.

pub mod butterworth;
pub mod complex;
pub mod error;
pub mod filter;
pub mod level;
pub mod merge;
pub mod nfft;
pub mod pyslice;
pub mod resample;
pub mod sum;
pub mod time;
pub mod trim;
pub mod window;

pub use error::{Result, WaveformError};
