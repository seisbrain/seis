//! What a model needs around its network, and the arguments of SeisBench's
//! ``annotate``.

use crate::error::{MlError, Result};

/// The amplitude normalisation of a window (``annotate_batch_pre``).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    /// Divide by the sample standard deviation (``ddof=1``) plus 1e-10.
    Std,
    /// Divide by the largest absolute value of each component plus 1e-10.
    Peak,
}

/// Over what the standard deviation of [`Norm::Std`] is taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormAxes {
    /// Each component on its own (PhaseNet).
    Channel,
    /// All components of a window together (EQTransformer).
    Window,
}

/// How the predictions of overlapping windows are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stacking {
    /// The mean of the windows covering a sample (NaN ignored).
    Avg,
    /// Their maximum (NaN ignored).
    Max,
}

impl Stacking {
    /// The stacking named `name` (``"avg"`` or ``"max"``, any case, as
    /// SeisBench lower-cases it).
    pub fn from_name(name: &str) -> Result<Self> {
        match name.to_lowercase().as_str() {
            "avg" => Ok(Self::Avg),
            "max" => Ok(Self::Max),
            _ => Err(MlError::param(
                "stacking",
                format!("must be \"avg\" or \"max\", got {name:?}"),
            )),
        }
    }

    /// The name SeisBench uses.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Avg => "avg",
            Self::Max => "max",
        }
    }
}

/// ObsPy's ``bandpass`` (Butterworth, ``corners`` poles), applied to every
/// trace before resampling, as SeisBench's ``filter_args`` and
/// ``filter_kwargs`` of EQTransformer's original weights ask.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bandpass {
    /// Lower corner (Hz).
    pub freqmin: f64,
    /// Upper corner (Hz).
    pub freqmax: f64,
    /// Filter order.
    pub corners: usize,
    /// Filter forwards and backwards.
    pub zerophase: bool,
}

/// What one model and weight need around the network: SeisBench's class
/// attributes and the weight's ``model_args``.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    /// The input components in network order, such as ``"ZNE"`` (one
    /// letter each, matched to the last letter of channel codes).
    pub component_order: String,
    /// Samples per window (``in_samples``).
    pub in_samples: usize,
    /// The model's sampling rate (Hz); traces are resampled to it.
    pub sampling_rate: f64,
    /// The normalisation.
    pub norm: Norm,
    /// The axes of [`Norm::Std`].
    pub norm_axes: NormAxes,
    /// EQTransformer's 6-sample cosine taper at both ends of a window.
    pub taper: bool,
    /// A band-pass applied before resampling.
    pub filter: Option<Bandpass>,
}

impl ModelSpec {
    /// Checks the fields.
    pub fn validate(&self) -> Result<()> {
        let n = self.component_order.chars().count();
        if n == 0 || n != self.component_order.len() {
            return Err(MlError::param(
                "component_order",
                format!(
                    "must be one ASCII letter per component, got {:?}",
                    self.component_order
                ),
            ));
        }
        let mut seen = self.component_order.as_bytes().to_vec();
        seen.sort_unstable();
        seen.dedup();
        if seen.len() != n {
            return Err(MlError::param(
                "component_order",
                format!("repeats a component: {:?}", self.component_order),
            ));
        }
        if !(2..=crate::MAX_WINDOW).contains(&self.in_samples) {
            return Err(MlError::param(
                "in_samples",
                format!(
                    "must be 2 to {}, got {}",
                    crate::MAX_WINDOW,
                    self.in_samples
                ),
            ));
        }
        if !(self.sampling_rate.is_finite() && self.sampling_rate > 0.0) {
            return Err(MlError::param(
                "sampling_rate",
                format!("must be finite and positive, got {}", self.sampling_rate),
            ));
        }
        if self.taper && self.in_samples < 2 * crate::annotate::TAPER.len() {
            return Err(MlError::param(
                "taper",
                format!(
                    "needs windows of at least {} samples, not {}",
                    2 * crate::annotate::TAPER.len(),
                    self.in_samples
                ),
            ));
        }
        if let Some(f) = self.filter {
            let ok = f.freqmin.is_finite()
                && f.freqmax.is_finite()
                && f.freqmin > 0.0
                && f.freqmax > f.freqmin
                && (1..=seis_waveform::butterworth::MAX_CORNERS).contains(&f.corners);
            if !ok {
                return Err(MlError::param(
                    "filter",
                    format!(
                        "needs 0 < freqmin < freqmax and 1 to {} corners, got {f:?}",
                        seis_waveform::butterworth::MAX_CORNERS
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The number of input components.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.component_order.len()
    }
}

/// The arguments of SeisBench's ``annotate`` that change the result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnnotateParams {
    /// Samples shared by consecutive windows.
    pub overlap: usize,
    /// Prediction samples set to NaN at the start and end of each window.
    pub blinding: (usize, usize),
    /// How overlapping windows are combined.
    pub stacking: Stacking,
    /// Annotate only where every component has data (else missing
    /// components are zeros).
    pub strict: bool,
    /// Take components 1 and 2 for N and E (and the reverse).
    pub flexible_horizontal_components: bool,
    /// The anti-alias filter before decimation is zero-phase.
    pub zerophase_resample: bool,
    /// Windows held in memory at once per instrument (no effect on the
    /// result).
    pub batch_size: usize,
}

impl AnnotateParams {
    /// SeisBench's ``overlap`` argument as samples: a value below 1 is a
    /// fraction of the window (``int(overlap * in_samples)``), any other a
    /// whole number of samples.
    pub fn overlap_samples(overlap: f64, in_samples: usize) -> Result<usize> {
        let samples = if overlap < 1.0 {
            (overlap * in_samples as f64).trunc()
        } else {
            overlap
        };
        if !(overlap >= 0.0 && samples.fract() == 0.0 && samples < in_samples as f64) {
            return Err(MlError::param(
                "overlap",
                format!(
                    "must be a fraction from 0 to 1 or whole samples below the window's {in_samples}, got {overlap}"
                ),
            ));
        }
        Ok(samples as usize)
    }

    /// Checks the fields for windows of `in_samples`.
    pub fn validate(&self, in_samples: usize) -> Result<()> {
        if self.overlap >= in_samples {
            return Err(MlError::param(
                "overlap",
                format!(
                    "must be below the window's {in_samples} samples, got {}",
                    self.overlap
                ),
            ));
        }
        let (pre, post) = self.blinding;
        if pre > in_samples || post > in_samples {
            return Err(MlError::param(
                "blinding",
                format!("must be 0 to {in_samples} samples each, got {pre} and {post}"),
            ));
        }
        if self.batch_size == 0 {
            return Err(MlError::param("batch_size", "must be positive"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn phasenet() -> ModelSpec {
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

    #[test]
    fn validates_specs() {
        let s = phasenet();
        s.validate().unwrap();
        assert_eq!(s.channels(), 3);
        let bad = |f: &dyn Fn(&mut ModelSpec)| {
            let mut s = phasenet();
            f(&mut s);
            s.validate().unwrap_err().to_string()
        };
        assert!(bad(&|s| s.component_order = String::new()).contains("one ASCII"));
        assert!(bad(&|s| s.component_order = "ZÑE".into()).contains("one ASCII"));
        assert!(bad(&|s| s.component_order = "ZZE".into()).contains("repeats"));
        assert!(bad(&|s| s.in_samples = 1).contains("in_samples"));
        assert!(bad(&|s| s.sampling_rate = 0.0).contains("sampling_rate"));
        assert!(
            bad(&|s| {
                s.taper = true;
                s.in_samples = 10;
            })
            .contains("taper")
        );
        assert!(
            bad(&|s| {
                s.filter = Some(Bandpass {
                    freqmin: 5.0,
                    freqmax: 1.0,
                    corners: 2,
                    zerophase: true,
                });
            })
            .contains("freqmin")
        );
        let mut s = phasenet();
        s.filter = Some(Bandpass {
            freqmin: 1.0,
            freqmax: 45.0,
            corners: 2,
            zerophase: true,
        });
        s.validate().unwrap();
    }

    #[test]
    fn stacking_names() {
        assert_eq!(Stacking::from_name("AVG").unwrap(), Stacking::Avg);
        assert_eq!(Stacking::from_name("max").unwrap().name(), "max");
        assert_eq!(Stacking::Avg.name(), "avg");
        assert!(Stacking::from_name("mean").is_err());
    }

    #[test]
    fn overlap_and_params() {
        assert_eq!(AnnotateParams::overlap_samples(0.5, 3001).unwrap(), 1500);
        assert_eq!(AnnotateParams::overlap_samples(1500.0, 3001).unwrap(), 1500);
        assert_eq!(AnnotateParams::overlap_samples(0.0, 3001).unwrap(), 0);
        assert!(AnnotateParams::overlap_samples(-0.1, 3001).is_err());
        assert!(AnnotateParams::overlap_samples(3001.0, 3001).is_err());
        assert!(AnnotateParams::overlap_samples(1.5, 3001).is_err());
        assert!(AnnotateParams::overlap_samples(f64::NAN, 3001).is_err());
        let p = AnnotateParams {
            overlap: 1500,
            blinding: (250, 250),
            stacking: Stacking::Avg,
            strict: false,
            flexible_horizontal_components: true,
            zerophase_resample: true,
            batch_size: 256,
        };
        p.validate(3001).unwrap();
        assert!(
            AnnotateParams { overlap: 3001, ..p }
                .validate(3001)
                .is_err()
        );
        assert!(
            AnnotateParams {
                blinding: (0, 4000),
                ..p
            }
            .validate(3001)
            .is_err()
        );
        assert!(
            AnnotateParams { batch_size: 0, ..p }
                .validate(3001)
                .is_err()
        );
    }
}
