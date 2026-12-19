### Fixed

- `seis.locate.hypodd.travel_times` finds the head wave along a deep layer between two points below a faster layer near the surface, or on its bottom (a borehole receiver under a fast lid). It asked for a layer faster than every layer above it, also those the ray does not cross. Relocation places every receiver at or above the top of the model and does not change.
