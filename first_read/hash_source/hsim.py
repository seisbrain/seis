import numpy as np, pandas as pd, warnings, sys
import seis.source.hash as hash
from seis import source
from seis.core import velocity
from seis.core.tables import EventTables
from seis.core.traveltime import first_arrival
from obspy.geodetics import gps2dist_azimuth
V=np.array([5000.,6000,6600,8000]); TRUE=velocity.layered_model([0.,4000,15000,30000],V,V/1.75)
def nvec(s,d,r):
    s,d,r=map(np.radians,(s,d,r))
    n=np.array([-np.sin(d)*np.sin(s),np.sin(d)*np.cos(s),-np.cos(d)])
    u=np.array([np.cos(r)*np.cos(s)+np.cos(d)*np.sin(r)*np.sin(s),np.cos(r)*np.sin(s)-np.cos(d)*np.sin(r)*np.cos(s),-np.sin(r)*np.sin(d)])
    return n,u
def pamp(sdr,az,to):   # own formula, ned
    n,u=nvec(*sdr); a,i=np.radians(az),np.radians(to)
    g=np.array([np.sin(i)*np.cos(a),np.sin(i)*np.sin(a),np.cos(i)])
    return 2*(g@n)*(g@u)
def make(ne=40,ns=16,rmax=60e3,sector=360,depth=(5e3,14e3),bad=0,seed=1,model=TRUE,reverse=(),nodal=0.,fix_mech=None,onset="impulsive",net=None):
    rng=np.random.default_rng(seed); ev,og,pk,tr=[],[],[],[]; st=[]
    for e in range(ne):
        # stations of its own per event, unless net
        c=net if net is not None else None
        if c is None:
            az=rng.uniform(0,sector,ns); r=rmax*np.sqrt(rng.uniform(0.01,1,ns))
            x,y=r*np.sin(np.radians(az)),r*np.cos(np.radians(az))
            c=pd.DataFrame(dict(network="XX",station=[f"{e:02d}{k:02d}" for k in range(ns)],latitude=40+y/111190,longitude=-120+x/111190/np.cos(np.radians(40)),elevation=0.)); st.append(c)
        q,w=rng.normal(size=4),0
        # random orientation: strike uniform, cos dip uniform, rake uniform
        sdr=(rng.uniform(0,360),np.degrees(np.arccos(rng.uniform(0,1))),rng.uniform(-180,180)) if fix_mech is None else fix_mech
        z=rng.uniform(*depth); la,lo=40+rng.uniform(-.03,.03),-120+rng.uniform(-.03,.03)
        ev.append(dict(event_id=f"e{e}",preferred_origin_id=f"o{e}")); og.append(dict(event_id=f"e{e}",resource_id=f"o{e}",time=pd.Timestamp("2024-01-01")+pd.Timedelta(hours=e),latitude=la,longitude=lo,depth=z,preferred=True))
        for k,s in enumerate(c.itertuples()):
            d,a,_=gps2dist_azimuth(la,lo,s.latitude,s.longitude); tt,to=first_arrival(model,z,d,"P")
            amp=pamp(sdr,a,to); pos=amp>0
            if abs(amp)<nodal: pos=rng.uniform()<.5
            if rng.uniform()<bad: pos=not pos
            if s.station in reverse: pos=not pos
            pk.append(dict(event_id=f"e{e}",resource_id=f"p{e}_{k}",network="XX",station=s.station,channel="HHZ",phase_hint="P",time=og[-1]["time"]+pd.Timedelta(seconds=float(tt)),polarity="positive" if pos else "negative",onset=onset,amp=abs(amp)))
        tr.append((f"e{e}",*sdr,z))
    pk=pd.DataFrame(pk); amp=pk.pop("amp")
    t=EventTables(events=pd.DataFrame(ev),origins=pd.DataFrame(og),picks=pk)
    return t,(pd.concat(st) if st else net),pd.DataFrame(tr,columns=["event_id","s","d","r","z"]),amp
def run(t,st,tr,model=TRUE,**kw):
    with warnings.catch_warnings(record=True) as c:
        warnings.simplefilter("always"); inp=hash.focal_mechanism_inputs(t,st,model,**{k:v for k,v in kw.items() if k in("depth_uncertainty","sp_ratios")})
        o=hash.focal_mechanisms_arrays(**inp,**{k:v for k,v in kw.items() if k not in("depth_uncertainty","sp_ratios")})
    ev=pd.DataFrame(dict(event_id=list(np.asarray(o["event_id"])),q=list(np.asarray(o["quality"]).astype(str)),npol=o["n_polarities"],gap=o["azimuthal_gap"],nacc=o["n_acceptable"]))
    s=pd.DataFrame({k:o[k] for k in("solution_event","strike","dip","rake","fault_plane_uncertainty","aux_plane_uncertainty","probability","misfit_fraction","station_distribution_ratio")}).drop_duplicates("solution_event").set_index("solution_event")
    ev=ev.join(s).merge(tr,on="event_id"); ev["rot"]=source.kagan_angle(ev.strike,ev.dip,ev.rake,ev.s,ev.d,ev.r)
    # angle of the normal and slip to truth (closest equivalent form)
    f,x=[],[]
    for v in ev.itertuples():
        if not np.isfinite(v.strike): f.append(np.nan);x.append(np.nan);continue
        n,u=nvec(v.strike,v.dip,v.rake); N,U=nvec(v.s,v.d,v.r); best=None
        for A,B in((N,U),(-N,-U),(U,N),(-U,-N)):
            an,au=[np.degrees(np.arccos(np.clip(p,-1,1))) for p in(n@A,u@B)]
            if best is None or an**2+au**2<best[0]: best=(an**2+au**2,an,au)
        f.append(best[1]);x.append(best[2])
    ev["ef"],ev["ea"]=f,x; ev["sig"]=(ev.fault_plane_uncertainty+ev.aux_plane_uncertainty)/2
    ev["warn"]=len(c); return ev,c
def row(name,ev):
    g=ev[ev.q.isin(list("ABCD"))]; ab=g[g.q.isin(list("AB"))]
    cv=np.r_[g.ef/g.fault_plane_uncertainty,g.ea/g.aux_plane_uncertainty]
    out=dict(case=name,n=len(ev),A=(ev.q=="A").sum(),B=(ev.q=="B").sum(),C=(ev.q=="C").sum(),D=(ev.q=="D").sum(),EF=ev.q.isin(["E","F"]).sum(),rot_med=g.rot.median(),rot_AB=ab.rot.median(),AB_gt30=(ab.rot>30).sum(),A_gt30=(ab[ab.q=="A"].rot>30).sum(),sig=g.sig.median(),in1=(cv<=1).mean(),in2=(cv<=2).mean())
    return out
