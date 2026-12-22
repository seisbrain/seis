//! Which profiles the targets build models of.

use seis_taup::Profile;

/// Whether `profile` is no larger than 10,000 km, crosses its radius within
/// 20,000 s at each of its velocities (the Earth at 0.32 km/s) and has none
/// above 100 km/s. A larger or slower planet can take seconds until it is
/// refused for needing more than `slowness::MAX_LAYERS`, and one of 1e16
/// km/s takes minutes. Values that are no velocities are refused at once.
pub fn to_sample(profile: &Profile) -> bool {
    let radius = profile.depth.last().copied().unwrap_or(0.0);
    let slow = |v: &f64| *v > 0.0 && v.is_finite() && (*v > 100.0 || radius > 2e4 * v);
    radius <= 1e4 && !profile.vp.iter().chain(&profile.vs).any(slow)
}
