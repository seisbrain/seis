from ssim import *
import time
d=data(n=2,ns=8,mw=(2.9,3.1),noise=.01)
T=d.truth; print(T)
def show(name,f):
    print("==",name)
    with warnings.catch_warnings(record=True) as c:
        warnings.simplefilter("always")
        try: r=f(); print(r if isinstance(r,str) else r.round(3).to_string(header=False))
        except Exception as e: print("ERR",type(e).__name__,str(e)[:300])
    for w in c: print("  W",w.category.__name__,str(w.message)[:350])
def src(cat=d.catalog,wf=d.waveforms,inv=d.inventory,m=d.model,sk={},fk={}):
    p=source.source_parameters(source.fit_spectra(cat,inv,m,source.spectra(cat,wf,**sk),**fk))
    p=p.assign(sdMPa=p.stress_drop/1e6)
    return p[["event_id","mw","mw_lower","fc","fc_lower","t_star","sdMPa","mw_count","n_stations"]].assign(event_id=p.event_id.str[-1])
def ml(cat=d.catalog,wf=d.waveforms,inv=d.inventory,**k):
    m=source.local_magnitudes(cat,inv,source.wood_anderson(wf),**k).magnitudes; return m[["mag","mag_uncertainty","station_count"]]
show("good",src); show("ml",ml)
o=d.catalog.origins; pk=d.catalog.picks
def cat(**k): return d.catalog.replace(**k)
show("depth km",lambda:src(cat(origins=o.assign(depth=o.depth/1000)))); show("depth km ML",lambda:ml(cat(origins=o.assign(depth=o.depth/1000))))
show("depth nan",lambda:src(cat(origins=o.assign(depth=np.nan)))); show("depth nan ml",lambda:ml(cat(origins=o.assign(depth=np.nan))))
show("model km/s",lambda:src(m=d.model.assign(vp=d.model.vp/1000,vs=d.model.vs/1000)))
show("no S picks",lambda:src(cat(picks=pk[pk.phase_hint=="P"]))); show("no S picks ML",lambda:ml(cat(picks=pk[pk.phase_hint=="P"])))
show("no P picks",lambda:src(cat(picks=pk[pk.phase_hint=="S"])))
show("P spectra",lambda:src(sk=dict(phase="P")))
sw=pk.assign(phase_hint=pk.phase_hint.map({"P":"S","S":"P"})); show("P/S swapped",lambda:src(cat(picks=sw)))
late=pk.copy(); late.loc[late.phase_hint=="S","time"]+=pd.Timedelta(seconds=3); show("S picks 3 s late",lambda:src(cat(picks=late)))
early=pk.copy(); early.loc[early.phase_hint=="S","time"]-=pd.Timedelta(seconds=4.5); show("S picks 4.5 s early",lambda:src(cat(picks=early)))
show("counts (gain 1e9) ",lambda:src(wf=apply(d.waveforms,lambda x,p:x*1e9))); show("counts ML",lambda:ml(wf=apply(d.waveforms,lambda x,p:x*1e9)))
show("displacement wf ML",lambda:ml(wf=apply(d.waveforms,lambda x,p:np.cumsum(x,-1)*.01)))
show("Z only",lambda:src(wf=d.waveforms.select(channel="*Z"))); show("N only",lambda:src(wf=d.waveforms.select(channel="*N")));show("Z only ML",lambda:ml(wf=d.waveforms.select(channel="*Z")))
show("1 station",lambda:src(wf=d.waveforms.select(station="S000"))); show("1 station ML",lambda:ml(wf=d.waveforms.select(station="S000")))
show("2 stations",lambda:src(wf=d.waveforms.select(station="S00[01]")))
show("lon first inventory",lambda:src(inv=pd.DataFrame(dict(network="XX",station=[f"S{k:03d}" for k in range(8)],latitude=-120.,longitude=40.,elevation=0.))))
rng=np.random.default_rng(0)
def dead(x,p):
    return rng.normal(0,1e-9,x.shape)
some=seis.Spool(seis.Patch(dead(np.asarray(p.data),p),p.coords,p.dims,p.attrs) if i<3 else p for i,p in enumerate(d.waveforms))
show("noise only at 3 patches",lambda:src(wf=some)); show("noise only ML",lambda:ml(wf=some))
al=apply(d.waveforms,lambda x,p:rng.normal(0,1e-7,x.shape)); show("only noise everywhere",lambda:src(wf=al)); show("only noise ML",lambda:ml(wf=al))
show("add offset ML",lambda:ml(wf=apply(d.waveforms,lambda x,p:x+1e-4))); show("add offset",lambda:src(wf=apply(d.waveforms,lambda x,p:x+1e-4)))
show("add drift",lambda:src(wf=apply(d.waveforms,lambda x,p:x+1e-4*np.linspace(-1,1,x.shape[-1]))))
