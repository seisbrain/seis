# the page's response-removal pre_filt, then source.spectra with its defaults
import numpy as np, seis, warnings
from seis import source, examples
from obspy.signal.invsim import cosine_sac_taper
warnings.simplefilter("ignore")
d = examples.make_source(n_events=2, n_stations=8, mw=[2.5, 3.5], fc=[8.0, 3.0], t_star=0.02, noise=0.003)
def pre_filt(patch, corners):  # the cosine taper remove_response(pre_filt=...) applies
    x = np.asarray(patch.data); f = np.fft.rfftfreq(x.shape[-1], 0.01)
    y = np.fft.irfft(np.fft.rfft(x) * cosine_sac_taper(f, corners), x.shape[-1])
    return seis.Patch(y, patch.coords, patch.dims, patch.attrs)
band = seis.Spool(pre_filt(p, (0.15, 0.3, 16, 19)) for p in d.waveforms)
for name, wf, kw in (("no pre_filt", d.waveforms, {}), ("page's pre_filt", band, {}), ("page's pre_filt, freqmax=16", band, {"freqmax": 16})):
    fits = source.fit_spectra(d.catalog, d.inventory, d.model, source.spectra(d.catalog, wf, **kw))
    p = source.source_parameters(fits)
    print(name); print(p[["mw", "mw_lower", "fc", "fc_lower", "fc_upper", "t_star", "stress_drop"]].round(3).to_string(index=False), "\nstatus", fits.status.value_counts().to_dict())
