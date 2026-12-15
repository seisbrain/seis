//! Owned per-observation columns of a set of events, shared by the unit
//! tests (``src/lib.rs``) and the integration tests (``tests/common``),
//! which include this file with ``#[path]``. The includer provides
//! ``Observations``, ``Events``, ``RaySource``, ``TakeoffTable``,
//! ``FocalMechanisms``, ``HashParams``, ``HashError`` and
//! ``focal_mechanisms`` in its parent module.

use super::{
    Events, FocalMechanisms, HashError, HashParams, Observations, RaySource, TakeoffTable,
    focal_mechanisms,
};
use ndarray::Array1;

/// Columns of [`focal_mechanisms`]'s input.
#[derive(Clone, Debug)]
pub struct Columns {
    pub azimuth: Array1<f64>,
    pub takeoff: Array1<f64>,
    pub azimuth_sigma: Array1<f64>,
    pub takeoff_sigma: Array1<f64>,
    pub distance: Array1<f64>,
    pub polarity: Array1<i64>,
    pub impulsive: Array1<bool>,
    pub log_sp_ratio: Array1<f64>,
    pub offsets: Array1<i64>,
    pub depth: Array1<f64>,
    pub depth_sigma: Array1<f64>,
}

impl Columns {
    pub fn observations(&self) -> Observations<'_> {
        Observations {
            azimuth: self.azimuth.view(),
            distance: self.distance.view(),
            polarity: self.polarity.view(),
            impulsive: self.impulsive.view(),
            log_sp_ratio: Some(self.log_sp_ratio.view()),
        }
    }

    pub fn events(&self) -> Events<'_> {
        Events {
            offsets: self.offsets.view(),
            stream: None,
        }
    }

    pub fn given(&self) -> RaySource<'_> {
        RaySource::Given {
            takeoff: self.takeoff.view(),
            azimuth_sigma: self.azimuth_sigma.view(),
            takeoff_sigma: self.takeoff_sigma.view(),
        }
    }

    pub fn tables<'a>(&'a self, tables: &'a [&'a TakeoffTable]) -> RaySource<'a> {
        RaySource::Tables {
            tables,
            depth: self.depth.view(),
            depth_sigma: self.depth_sigma.view(),
        }
    }

    /// [`focal_mechanisms`] with the given rays.
    pub fn run(&self, p: &HashParams) -> Result<FocalMechanisms, HashError> {
        focal_mechanisms(&self.observations(), &self.events(), &self.given(), p)
    }
}
