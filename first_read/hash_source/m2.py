import warnings, seis, numpy as np
from seis import source, examples, core
d = examples.make_source(n_events=1, n_stations=8, mw=3.0, fc=5.0, noise=0.01)
one = d.waveforms.select(station="S000")
with warnings.catch_warnings(record=True) as c:
    warnings.simplefilter("always")
    fits = source.fit_spectra(d.catalog, d.inventory, d.model, source.spectra(d.catalog, one))
    p = source.source_parameters(fits)
    cat = source.spectral_magnitudes(d.catalog, fits, p)
    cat = source.local_magnitudes(cat, d.inventory, source.wood_anderson(one))
    print(cat.magnitudes[["magnitude_type", "mag", "mag_uncertainty", "station_count"]])
    print(fits[["mw", "mw_lower", "fc", "fc_lower"]].round(4)); print(p[["mw","mw_lower","mw_upper","fc","fc_lower","fc_upper"]])
    core.to_obspy(cat).write("one.xml", "QUAKEML")
    print({w.category.__name__ for w in c})
    only_p = d.catalog.replace(picks=d.catalog.picks.query("phase_hint == 'P'"))
    c.clear(); s = source.spectra(only_p, d.waveforms); print("P picks only:", s.shape, [w.category.__name__ for w in c])
    f = source.fit_spectra(only_p, d.inventory, d.model, s); print(len(f), len(source.source_parameters(f)), [w.category.__name__ for w in c])
    noise = seis.Spool(seis.Patch(np.random.default_rng(i).normal(0, 1e-7, p.data.shape), p.coords, p.dims, p.attrs) for i, p in enumerate(d.waveforms))
    c.clear(); m = source.local_magnitudes(d.catalog, d.inventory, source.wood_anderson(noise)).magnitudes
    print("noise only ML", m[["mag", "mag_uncertainty", "station_count"]].round(2).values, [w.category.__name__ for w in c])
    c.clear(); km = source.fit_spectra(d.catalog, d.inventory, d.model.assign(vp=d.model.vp / 1e3, vs=d.model.vs / 1e3), source.spectra(d.catalog, d.waveforms))
    print("model in km/s: Mw", source.source_parameters(km)[["mw", "mw_lower"]].round(3).values, [w.category.__name__ for w in c])
