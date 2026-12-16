![seis](https://raw.githubusercontent.com/seisbrain/seis/main/docs/assets/logo-hero-light.svg)

# seis

[![PyPI](https://img.shields.io/pypi/v/seis)](https://pypi.org/project/seis/)
[![Python](https://img.shields.io/pypi/pyversions/seis)](https://pypi.org/project/seis/)
[![test](https://github.com/seisbrain/seis/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/seisbrain/seis/actions/workflows/test.yaml)
[![docs](https://github.com/seisbrain/seis/actions/workflows/docs.yaml/badge.svg?branch=main)](https://github.com/seisbrain/seis/actions/workflows/docs.yaml)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue)](https://github.com/seisbrain/seis/blob/main/LICENSE)
[![Documentation](https://img.shields.io/badge/docs-seisbrain.github.io%2Fseis-b4441f)](https://seisbrain.github.io/seis/)

**seis: the Seismic Environment of Integrated Software.**

Process waveforms, pick and associate phases, locate and relocate earthquakes and find focal mechanisms in Python, on ObsPy streams and catalogs, pandas tables or numpy arrays. The programs (Hypoinverse, NonLinLoc, GrowClust, HypoDD, HASH, PyOcto as Octo, FilterPicker and ObsPy's waveform processing) are rewritten in Rust.

**Documentation: <https://seisbrain.github.io/seis/>**

> [!WARNING]
> **Warning: Highly experimental software.** Validate before serious use. See [Validation and limits](https://seisbrain.github.io/seis/about/seis.html#validation-and-limits).

seis is the (S)eismic (E)nvironment with (I)ntegrated (S)oftware.

## Install

```bash
pip install "seis>=0.1"
```

Python 3.14 or newer. The wheels are self-contained: no compiler or original binaries needed.

## Example

```python
import seis.locate.hypoinverse as hypo
from seis import examples

ex = examples.load()  # 12 synthetic events, 16 stations, a 1D model
located = hypo.locate(ex.catalog, ex.inventory, ex.model)
depth = located[0].preferred_origin().depth  # m below sea level
print(f"depth {depth:.0f} m (true {ex.truth.depth[0]:.0f} m)")
```

## Steps

| Step | Program | Docs |
|---|---|---|
| Process | `Trace` and `Stream`: ObsPy's, with filter, detrend, taper, trim and merge in Rust | [seis.waveform](https://seisbrain.github.io/seis/user-guide/waveform.html) |
| Process | Inventories and instrument responses: `read_inventory` (StationXML), `remove_response`, `remove_sensitivity` and response spectra in Rust | [seis.inventory](https://seisbrain.github.io/seis/user-guide/inventory.html) |
| Pick | STA/LTA triggers, FilterPicker, Baer and AR-AIC | [seis.pick](https://seisbrain.github.io/seis/user-guide/pick.html) |
| Associate | Octo (based on PyOcto): octree search | [seis.associate.octo](https://seisbrain.github.io/seis/user-guide/octo.html) |
| Locate | Hypoinverse: damped least squares in 1D models | [seis.locate.hypoinverse](https://seisbrain.github.io/seis/user-guide/hypoinverse.html) |
| Locate | NonLinLoc: probabilistic, full uncertainty | [seis.locate.nonlinloc](https://seisbrain.github.io/seis/user-guide/nonlinloc.html) |
| Relocate | GrowClust: hierarchical clustering | [seis.locate.growclust](https://seisbrain.github.io/seis/user-guide/growclust.html) |
| Relocate | HypoDD: double difference | [seis.locate.hypodd](https://seisbrain.github.io/seis/user-guide/hypodd.html) |
| Focal mechanisms | HASH: P polarities and S/P ratios | [seis.source.hash](https://seisbrain.github.io/seis/user-guide/hash.html) |

## License

GNU General Public License v3.0; see [LICENSE](https://github.com/seisbrain/seis/blob/main/LICENSE).
