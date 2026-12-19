### Changed

- `seis.test.reference.hypoinverse` writes its CRH velocity models with three decimals wherever Hypoinverse's five-column fields hold them; it wrote two. It warns when a model it writes has two adjacent layers of the same velocity. For a source in the upper of such layers, or near their shared top, the original's layered travel times can be early and independent of depth.
- The About page of Hypoinverse states the convergence test in full. It explains how the reference inputs' precision and the default mode's exact times can move the iteration where a poorly resolved event stops, which explains case studies 08 and 10. It also records that seis merges adjacent CRH layers of equal velocity, in legacy mode too.
