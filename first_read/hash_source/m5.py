# white noise: the same 20 events of Mw 3, fc 8 Hz (corner well inside the 0.5-30 Hz band)
import numpy as np, warnings
from seis import source, examples
warnings.simplefilter("ignore")
for noise in (0.001, 0.003, 0.01, 0.03, 0.1):
    d = examples.make_source(n_events=20, n_stations=8, mw=3.0, fc=8.0, t_star=0.02, noise=noise)
    spec = source.spectra(d.catalog, d.waveforms)
    fits = source.fit_spectra(d.catalog, d.inventory, d.model, spec)
    p = source.source_parameters(fits); true = p.stress_drop * 0 + 1
    r = p.fc / 8.0; inside = ((p.fc - 2 * p.fc_lower <= 8) & (p.fc + 2 * p.fc_upper >= 8)).sum()
    ok = fits[fits.status == 0]
    print(f"noise {noise:5.3f} of peak: mean snr {fits.snr.median():6.0f}, fc {p.fc.median():.2f} Hz (-{p.fc_lower.median():.2f} +{p.fc_upper.median():.2f}), t* {p.t_star.median():.3f}, "
          f"stress drop x{(r**3).median():.2f}, Mw {p.mw.median():.2f}; truth within 2 intervals {inside}/20; t* at bound {(ok.t_star < .0011).sum()}/{len(ok)}")
