![aseis](https://raw.githubusercontent.com/seisbrain/aseis/main/docs/assets/logo-hero-light.svg)

# Aseis

[![PyPI](https://img.shields.io/pypi/v/aseis)](https://pypi.org/project/aseis/)
[![Python](https://img.shields.io/pypi/pyversions/aseis)](https://pypi.org/project/aseis/)
[![test](https://github.com/seisbrain/aseis/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/seisbrain/aseis/actions/workflows/test.yaml)
[![docs](https://github.com/seisbrain/aseis/actions/workflows/docs.yaml/badge.svg?branch=main)](https://github.com/seisbrain/aseis/actions/workflows/docs.yaml)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue)](https://github.com/seisbrain/aseis/blob/main/LICENSE)
[![Documentation](https://img.shields.io/badge/docs-seisbrain.github.io%2Faseis-b4441f)](https://seisbrain.github.io/aseis/)

**A complete earthquake seismology environment.**

Process waveforms, pick and associate phases, locate and relocate earthquakes and find focal mechanisms in Python, on ObsPy streams and catalogs, pandas tables or numpy arrays. The programs (Hypoinverse, NonLinLoc, GrowClust, HypoDD, HASH, PyOcto, FilterPicker and ObsPy's waveform processing) are rewritten in Rust.

**Documentation: https://seisbrain.github.io/aseis/**

> [!WARNING]
> **Warning: Highly experimental software.** Validate before serious use. See [Validation and limits](https://seisbrain.github.io/aseis/user-guide/about/aseis.html#validation-and-limits).

`Aseis` is the (A)gentic (S)eismic (E)nvironment (I)ncluding (S)kills.

## Install

```bash
pip install "aseis>=0.1"
```

Python 3.14 or newer. The wheels are self-contained: no compiler or original binaries needed.

## Example

```python
import aseis.hypoinverse as hypo
from aseis import examples

ex = examples.load()  # 12 synthetic events, 16 stations, a 1D model
located = hypo.locate(ex.catalog, ex.inventory, ex.model)
depth = located[0].preferred_origin().depth  # m below sea level
print(f"depth {depth:.0f} m (true {ex.truth.depth[0]:.0f} m)")
```

## Steps

| Step | Program | Docs |
|---|---|---|
| Process | `Trace` and `Stream`: ObsPy's, with filter, detrend, taper, trim and merge in Rust | [aseis.waveform](https://seisbrain.github.io/aseis/user-guide/waveform.html) |
| Process | Inventories and instrument responses: `read_inventory` (StationXML), `remove_response`, `remove_sensitivity` and response spectra in Rust | [aseis.inventory](https://seisbrain.github.io/aseis/user-guide/inventory.html) |
| Pick | STA/LTA triggers, FilterPicker, Baer and AR-AIC | [aseis.pick](https://seisbrain.github.io/aseis/user-guide/pick.html) |
| Associate | PyOcto: octree search | [aseis.pyocto](https://seisbrain.github.io/aseis/user-guide/pyocto.html) |
| Locate | Hypoinverse: damped least squares in 1D models | [aseis.hypoinverse](https://seisbrain.github.io/aseis/user-guide/hypoinverse.html) |
| Locate | NonLinLoc: probabilistic, full uncertainty | [aseis.nonlinloc](https://seisbrain.github.io/aseis/user-guide/nonlinloc.html) |
| Relocate | GrowClust: hierarchical clustering | [aseis.growclust](https://seisbrain.github.io/aseis/user-guide/growclust.html) |
| Relocate | HypoDD: double difference | [aseis.hypodd](https://seisbrain.github.io/aseis/user-guide/hypodd.html) |
| Focal mechanisms | HASH: P polarities and S/P ratios | [aseis.hash](https://seisbrain.github.io/aseis/user-guide/hash.html) |

## License

GNU General Public License v3.0; see [LICENSE](https://github.com/seisbrain/aseis/blob/main/LICENSE).
