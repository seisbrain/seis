//! Deep-learning phase pickers without PyTorch: SeisBench's ``annotate``
//! and ``classify`` for PhaseNet and EQTransformer, with the networks as
//! ONNX graphs run by tract (pure Rust, CPU).
//!
//! # Sources and licences
//!
//! **The pipeline** ([`stream`], [`resample`], [`group`], [`annotate`],
//! [`classify`]) is a translation of SeisBench 0.13.0 (``WaveformModel``,
//! ``GroupingHelper``, ``stream_slice``, the C extension's
//! ``stack_windows`` and ``get_edge_indices``, and the ``annotate_batch_pre``
//! and ``annotate_batch_post`` of ``PhaseNet`` and ``EQTransformer``) by
//! Jannes Münchmeyer, Jack Woollam and the SeisBench contributors
//! (<https://github.com/seisbench/seisbench>), licensed under the GNU
//! General Public License, version 3; the translation is distributed under
//! the same licence, that of seis. Woollam, J., Münchmeyer, J., Tilmann,
//! F., Rietbrock, A., Lange, D., Bornstein, T., Diehl, T., Giunchi, C.,
//! Haslinger, F., Jozinović, D., Michelini, A., Saul, J. & Soto, H.
//! (2022), SeisBench - A toolbox for machine learning in seismology,
//! *Seismological Research Letters* 93(3), 1695-1709,
//! doi:10.1785/0220210324.
//!
//! What SeisBench takes from ObsPy (``Stream.merge(-1)``, ``Trace.filter``,
//! ``Trace.decimate``, ``Trace.resample``, ``trigger_onset``,
//! ``UTCDateTime`` arithmetic) is ObsPy 1.5.2's by the ObsPy Development
//! Team, licensed under the GNU Lesser General Public License, version 3,
//! here under the GPL as its section 2 permits; part of it comes from the
//! crate ``seis-waveform``.
//!
//! **The graph templates** (``templates/*.onnx``, [`template`]) are the
//! networks of SeisBench's ``PhaseNet`` and ``EQTransformer`` classes
//! exported without their weights by ``templates/make_templates.py``.
//! The networks are those of Zhu, W. & Beroza, G. C. (2019), PhaseNet: a
//! deep-neural-network-based seismic arrival-time picking method,
//! *Geophysical Journal International* 216(1), 261-273,
//! doi:10.1093/gji/ggy423, and Mousavi, S. M., Ellsworth, W. L., Zhu, W.,
//! Chuang, L. Y. & Beroza, G. C. (2020), Earthquake transformer - an
//! attentive deep-learning model for simultaneous earthquake detection and
//! phase picking, *Nature Communications* 11, 3952,
//! doi:10.1038/s41467-020-17591-w. No weights are part of this crate:
//! they are downloaded by seis on first use and filled into a template
//! ([`template::fill`]).
//!
//! Deliberate differences from SeisBench are listed in ``PORTING.md``.
//!
//! # Layout
//!
//! [`annotate::annotate`] takes traces ([`stream::Trace`]) with their ids
//! and a [`network::Network`]; [`classify::classify`] turns annotations
//! into picks and detections. [`pieces::Picker`] does both for recordings
//! of any length, whose samples it asks for piece by piece. Of several
//! instruments at a station one is annotated at each time (`PORTING.md`, 16).
//! [`network::TractNetwork`] runs an ONNX
//! network; the trait leaves room for other engines (a GPU), which run
//! batches instead of single windows. Results do not depend on the number
//! of threads: windows run in parallel and are stacked in order.

pub mod annotate;
mod choice;
pub mod classify;
pub mod error;
pub mod group;
pub mod network;
mod npsort;
pub mod pieces;
pub mod resample;
pub mod spec;
pub mod stream;
pub mod template;

pub use annotate::{Annotated, Annotation, annotate};
pub use error::{MlError, Result};
pub use network::{Network, TractNetwork};
pub use spec::{AnnotateParams, Bandpass, ModelSpec, Norm, NormAxes, Stacking};

/// Largest window of a network (samples).
pub const MAX_WINDOW: usize = 1 << 20;

/// Largest trace (samples).
pub const MAX_SAMPLES: usize = 1 << 31;

#[cfg(test)]
pub(crate) mod tests {
    use crate::spec::{ModelSpec, Norm, NormAxes};

    /// PhaseNet's original weights' needs.
    pub(crate) fn phasenet_spec() -> ModelSpec {
        ModelSpec {
            component_order: "ZNE".into(),
            in_samples: 3001,
            sampling_rate: 100.0,
            norm: Norm::Std,
            norm_axes: NormAxes::Channel,
            taper: false,
            filter: None,
        }
    }
}
