//! The choice between the two solvers, by name.

use crate::error::{EikonalError, Result};

/// Choice of a solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Solver {
    /// Podvin & Lecomte's finite differences ([`crate::plfd`]), the
    /// method of NonLinLoc's Grid2Time (`GT_PLFD`, with `hs_eps_init`
    /// [`crate::plfd::HOMOGENEITY`]); the default.
    #[default]
    PodvinLecomte,
    /// Factored second-order fast marching ([`crate::fmm`]).
    FastMarching,
}

impl Solver {
    /// Solver named `name`: `"plfd"` (Podvin-Lecomte) or `"fmm"` (fast
    /// marching).
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "plfd" => Ok(Self::PodvinLecomte),
            "fmm" => Ok(Self::FastMarching),
            _ => Err(EikonalError::InvalidParameter(format!(
                "solver {name:?} is not \"plfd\" or \"fmm\""
            ))),
        }
    }

    /// The name [`Solver::parse`] reads.
    pub fn name(self) -> &'static str {
        match self {
            Self::PodvinLecomte => "plfd",
            Self::FastMarching => "fmm",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solver_names() {
        for s in [Solver::PodvinLecomte, Solver::FastMarching] {
            assert_eq!(Solver::parse(s.name()).unwrap(), s);
        }
        assert_eq!(Solver::default(), Solver::PodvinLecomte);
        for bad in ["", "PLFD", "podvin", "fmm "] {
            assert!(matches!(
                Solver::parse(bad),
                Err(EikonalError::InvalidParameter(_))
            ));
        }
    }
}
