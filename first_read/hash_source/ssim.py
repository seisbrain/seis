import numpy as np, pandas as pd, warnings, seis
from seis import source, examples
from scipy import signal as sg
def data(n=24,ns=8,seed=3,mw=(2,4),sd=3e6,fc=None,t_star=.02,noise=.001,sr=100.,model=None):
    rng=np.random.default_rng(seed); m=rng.uniform(*mw,n)
    if fc is None:   # constant stress drop with scatter
        m0=10**(1.5*m+9.1); s=sd*10**rng.normal(0,.3,n); f=.3724*3428.571*(16*s/7/m0)**(1/3)
    else: f=np.broadcast_to(fc,n).astype(float)
    d=examples.make_source(n_events=n,n_stations=ns,mw=list(m),fc=list(f),t_star=t_star,noise=noise,sampling_rate=sr,seed=seed)
    return d
def apply(wf,fn):
    return seis.Spool(seis.Patch(fn(np.asarray(p.data),p),p.coords,p.dims,p.attrs) for p in wf)
def go(name,d,wf=None,cat=None,model=None,inv=None,sk={},fk={},beta=None,R=[]):
    with warnings.catch_warnings(record=True) as c:
        warnings.simplefilter("always")
        sp=source.spectra(cat or d.catalog,wf or d.waveforms,**sk)
        ft=source.fit_spectra(cat or d.catalog,inv if inv is not None else d.inventory,d.model if model is None else model,sp,**fk); pr=source.source_parameters(ft)
    tr=d.truth.copy()
    # S velocity at the catalog's depth, true model
    z=d.catalog.origins.set_index("event_id").depth.reindex(tr.event_id).to_numpy(); mo=d.model
    b=np.array([mo.vs[(mo.depth<=max(q,0))].iloc[-1] for q in z]); tr["stress_drop"]=7/16*tr.m0*(tr.fc/(.3724*b))**3
    o={"case":name,"n_ev":len(pr),"of":len(tr)}
    for lev,tab in(("ev",pr),("st",ft[ft.status==0])):
        j=tab.merge(tr,on="event_id",suffixes=("","_t"))
        for k in("mw","fc","t_star","stress_drop"):
            lo,hi=j[k]-j[k+"_lower"],j[k]+j[k+"_upper"]; t=j[k+"_t"]
            lo2,hi2=j[k]-2*j[k+"_lower"],j[k]+2*j[k+"_upper"]
            lg=k in("fc","stress_drop"); 
            if lg and lev=="ev": # log interval
                e=np.log10(j[k]/t); s=np.where(e>0,np.log10(j[k]/lo),np.log10(hi/j[k]))
            elif lg: e=j[k]-t; s=np.where(e>0,j[k+"_lower"],j[k+"_upper"])
            else: e=j[k]-t; s=np.where(e>0,j[k+"_lower"],j[k+"_upper"])
            o[f"{lev}_{k}_in1"]=np.mean(abs(e)<=s); o[f"{lev}_{k}_in2"]=np.mean(abs(e)<=2*s)
            if lev=="ev": o[f"{k}_bias"]=np.median(j[k]-t) if not lg else np.median(j[k]/t); o[f"{k}_sig"]=np.median(s)
    o["n_ok"]=(ft.status==0).sum(); o["n_fit"]=len(ft); o["warn"]=",".join(sorted({w.category.__name__ for w in c}))
    R.append(o); return ft,pr,c,j
def show(R):
    pd.set_option("display.width",300,"display.max_columns",60); d=pd.DataFrame(R)
    cols=["case","n_ev","of","n_ok","n_fit"]+[f"{k}_{x}" for k in("mw","fc","t_star","stress_drop") for x in("bias","sig")]+[f"ev_{k}_in{i}" for k in("mw","fc","stress_drop") for i in(1,2)]+[f"st_{k}_in{i}" for k in("mw","fc","stress_drop") for i in(1,2)]+["warn"]
    print(d[cols].round(3).to_string())
