//! Flat-Earth geometry shared by all routines, from `seis_core::geo`.

pub use seis_core::geo::DEGKM;

/// Flat-Earth epicentral distance (km) of a latitude and longitude
/// difference (degrees), with longitude scaled by `coslat`: the original's
/// `sqrt(dx*dx + dy*dy)*degkm` ([`seis_core::geo::flat_km`] with
/// [`DEGKM`]).
#[inline]
pub(crate) fn flat_km(dlat: f64, dlon: f64, coslat: f64) -> f64 {
    seis_core::geo::flat_km(dlat, dlon, coslat, DEGKM)
}

/// Flat-Earth east and north offsets (km) of a latitude and longitude
/// difference (degrees): `(dlon * degkm * coslat, dlat * degkm)`
/// ([`seis_core::geo::flat_xy_km`] with [`DEGKM`]).
#[inline]
pub(crate) fn flat_xy_km(dlat: f64, dlon: f64, coslat: f64) -> (f64, f64) {
    seis_core::geo::flat_xy_km(dlat, dlon, coslat, DEGKM)
}
