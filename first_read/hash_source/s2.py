from ssim import *
import functools
R=[]; go=functools.partial(go,R=R)
def scat(sig,seed=0):
    rng=np.random.default_rng(seed); return lambda x,p: x*10**rng.normal(0,sig)
for ns in(1,2,3,5,8,16):
    d=data(ns=ns,noise=.01); go(f"{ns} st, amplitude scatter 0.2",d,wf=apply(d.waveforms,scat(.2)))
d=data(noise=.01)
o=d.catalog.origins
go("depth +5 km",d,cat=d.catalog.replace(origins=o.assign(depth=o.depth+5000)))
go("depth 0",d,cat=d.catalog.replace(origins=o.assign(depth=0.)))
go("depth 0, model top 3 km/s Vp",d,cat=d.catalog.replace(origins=o.assign(depth=0.)),model=pd.concat([d.model.iloc[:1].assign(vp=3000.,vs=1700.),d.model.assign(depth=[500.,4000,15000,30000])],ignore_index=True))
go("density 2800 true 2500",d,fk=dict(density=2800))
go("anti-alias at 16 Hz of 40 Hz data",data(noise=.01),wf=None)
R.pop()
from scipy.signal import resample_poly
show(R)
# ML with noise records only at some stations
