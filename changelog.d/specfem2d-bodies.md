### Changed

- `seis.simulate.specfem2d.mesh` refuses a body that has the wrong material in more than a quarter of its area ("bodies[0]: would be 7 elements, with more than a quarter of its area wrong; ..."). Those are bodies less than about two elements across, unless they are upright or level, and linings and rims of which a later body leaves less than that. They came out too thick, in pieces or not at all, without a word.
- The guide of `seis.simulate.specfem2d` says how far away to keep the edges where vp is more than twice vs. There the bottom returns P waves as S waves, and at the distance of the old rule they changed a record by up to 119 %.
- It gives the errors of surface waves with distance, two to four times those of a deep force at the default element size, and says for what size of bodies its errors hold.
- `seis.simulate.specfem2d.simulate` and `requirements` refuse a run that ends before the pulse of the first source begins, as with a `delay` in milliseconds. It gave a record of zeros.

### Fixed

- `seis.simulate.specfem2d.mesh` made a soft zone that dips up to twice as wide as its outline, without a word. In nine such zones 29 to 133 % of the area had the wrong material, and the records at one of them were 45 % off. It is 3 to 9 % now, and the records are 8 % off.
