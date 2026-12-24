### Changed

- HASH leaves `preferred_plane` of its mechanisms empty, as polarities cannot tell which nodal plane is the fault. It named plane 1.
- `satsi.stress_tensor` and `satsi.stress_field` no longer take plane 1 for the fault where a mechanism has two nodal planes and no `preferred_plane`: a `fault_plane_probability` other than 0.5 is then an error. A mechanism with one plane means that plane, as before.
- SATSI's warning of mechanisms that are too alike comes where the `condition_number` is above 2.8, in `stress_field` that of all connected groups together. The `plane_spread` no longer has a part in it.

### Fixed

- `satsi.stress_tensor` and `satsi.stress_field`: a `confidence_level` of 1 or less is an error, as it is in per cent. 0.95 gave far too small uncertainties without a word.
- SATSI's guide: `condition_number` and `plane_spread` prove nothing for mechanisms with errors of 15° or more, as those of HASH's grades B to D.
- SATSI's guide: `phi` can be wrong by 0.1 either way, not only toward 0.5.
- HASH's guide: about 6 % of the mechanisms of grade A, 30 % of B, half of C and 70 % of D are more than 30° wrong, and a grade doesn't know of a wrong velocity model.
- HASH's guide: the search for a reversed station takes some 20 events with a mechanism, so it now has wide gap limits. With the default ones another station often came first where few events had one.
- HASH's guide: two runs are compared after a merge on `event_id`, as `source.kagan_angle` pairs its values by position.
