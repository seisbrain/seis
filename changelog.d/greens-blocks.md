### Changed

- The blocks of a Green's-function store are patches: `store[0]`, `len(store)` and `for block in store` replace `store.blocks()`, and `greens.layered_block` and `greens.Store` make and take `seis.Patch`. `block.sel(distance=1000.0)` becomes `block.select(distance=(1000.0, 1000.0))`, and `block["t0"]` becomes `block.get_array("t0")`. A block of a store on disk is read whole by `store[i]`; `seismograms` still reads only the traces it uses. Stores written before open as they did, and `store.to_xarray()` still gives a `DataArray`.
- `greens.basis_seismograms` gives a `seis.Patch`: `(basis * m).sum("element")` becomes `np.einsum("scet,e->sct", basis.data, m)`.

### Fixed

- `seis.Patch.to_xarray` keeps a coordinate that `seis.Patch.from_xarray` took from a single number, such as the depth of a slice. It was dropped.
