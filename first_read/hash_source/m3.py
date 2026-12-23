# counts -> the page's remove_response line -> spectra -> Mw, fc, stress drop
import numpy as np, obspy, seis, warnings
from obspy.core.inventory import Inventory, Network, Station, Channel
from seis import source, examples
warnings.simplefilter("ignore")
d = examples.make_source(n_events=3, n_stations=8, mw=[2.5, 3.0, 3.5], fc=[8.0, 5.0, 3.0], t_star=0.02, noise=0.003)
resp = obspy.read_inventory()[0][0][0].response   # FUR HHZ of ObsPy's example
nfft = 16384; H, f = resp.get_evalresp_response(0.01, nfft, output="VEL")
def counts(p):
    x = np.asarray(p.data); n = x.shape[-1]
    return seis.Patch(np.fft.irfft(np.fft.rfft(x, nfft) * H, nfft)[..., :n], p.coords, p.dims, p.attrs)
raw = seis.Spool(counts(p) for p in d.waveforms)
st = d.inventory.to_obspy() if hasattr(d.inventory, "to_obspy") else d.inventory
for n in st:
    for s in n:
        for c in s: c.response = resp
for corners in ((0.15, 0.3, 16, 19), (0.15, 0.3, 40, 45)):
    vel = raw.remove_response(st, output="VEL", pre_filt=corners, water_level=60)
    fits = source.fit_spectra(d.catalog, d.inventory, d.model, source.spectra(d.catalog, vel))
    p = source.source_parameters(fits); p["stress_drop_MPa"] = p.stress_drop / 1e6
    print(corners); print(p[["mw", "mw_lower", "fc", "fc_lower", "t_star", "stress_drop_MPa", "mw_count"]].round(3).to_string(index=False))
