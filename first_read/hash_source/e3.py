from hsim import *
# S/P ratios: right, as log10, as P/S, with emergent onsets; and an independent S amplitude
L=dict(max_azimuthal_gap=360,max_takeoff_gap=180)
t,st,tr,amp=make(ne=20,ns=16,seed=8)
i=hash.focal_mechanism_inputs(t,st,TRUE,); 
from seis.core.traveltime import first_arrival
rows=[]; rng=np.random.default_rng(1)
for e in tr.itertuples():
    o=t.origins.set_index("event_id").loc[e.event_id]
    for s in st[st.station.str[:2]==f"{int(e.event_id[1:]):02d}"].itertuples():
        d,a,_=gps2dist_azimuth(o.latitude,o.longitude,s.latitude,s.longitude); to=first_arrival(TRUE,o.depth,d,"P")[1]
        p=source.radiation_pattern(e.s,e.d,e.r,to,a).iloc[0]; rows.append((e.event_id,"XX",s.station,4.9*p.s/max(p.p,1e-3)*10**rng.normal(0,.15)))
sp=pd.DataFrame(rows,columns=["event_id","network","station","sp_ratio"])
def go(n,t=t,**k):
    with warnings.catch_warnings(record=True) as c:
        warnings.simplefilter("always"); f=hash.focal_mechanisms(t,st,TRUE,**L,**k).focal_mechanisms
        f=f.query("preferred").merge(tr,on="event_id") if len(f) else f
    r=source.kagan_angle(f.strike_1,f.dip_1,f.rake_1,f.s,f.d,f.r) if len(f) else np.array([np.nan])
    print(n,"n",len(f),f.quality.value_counts().sort_index().to_dict() if len(f) else "","rot median %.0f, >30: %d"%(np.median(r),(r>30).sum())); [print("   W",w.category.__name__,str(w.message)[:200]) for w in c]
go("no S/P"); go("S/P",sp_ratios=sp); go("log10 given",sp_ratios=sp.assign(sp_ratio=np.log10(sp.sp_ratio))); go("P/S given",sp_ratios=sp.assign(sp_ratio=1/sp.sp_ratio)); go("site x3 (no correction)",sp_ratios=sp.assign(sp_ratio=3*sp.sp_ratio))
no=t.replace(picks=t.picks.assign(onset="")); go("no onset, S/P",no,sp_ratios=sp); go("no onset, no S/P",no)
go("all flipped",t.replace(picks=t.picks.assign(polarity=t.picks.polarity.map({"positive":"negative","negative":"positive"}))))
print("--- sp_misfit")
for n,q in(("right",sp),("P/S",sp.assign(sp_ratio=1/sp.sp_ratio)),("log10",sp.assign(sp_ratio=np.log10(sp.sp_ratio))),("random",sp.assign(sp_ratio=10**rng.normal(.7,.6,len(sp))))):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); inp=hash.focal_mechanism_inputs(t,st,TRUE,sp_ratios=q); o=hash.focal_mechanisms_arrays(**inp,**L)
    s=pd.DataFrame({k:o[k] for k in("solution_event","strike","dip","rake","sp_misfit","solution_quality")}).drop_duplicates("solution_event").merge(tr.reset_index(),left_on="solution_event",right_on="index")
    r=source.kagan_angle(s.strike,s.dip,s.rake,s.s,s.d,s.r); A=s.solution_quality=="A"
    print(n,"median sp_misfit %.2f"%s.sp_misfit.median(),"range %.2f-%.2f"%(s.sp_misfit.min(),s.sp_misfit.max()),"A:",A.sum(),"A rotated >30:",(r[A]>30).sum(),"median rot %.0f"%np.median(r), "sum pol", o["n_polarities"].sum())
