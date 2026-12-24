### Fixed

- `seis.simulate.specfem2d.mesh` made a soft zone that dips up to twice as wide as its outline, without a word. In nine such zones 29 to 133 % of the area had the wrong material, and the records at one of them were 45 % off. It is 3 to 9 % now, and the records are 8 % off.
