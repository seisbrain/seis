from hsim import *
import os; os.environ.setdefault("SEIS_BIN_DIR","build/reference/seis/bin")
from seis.test.reference import hash as ref
L=dict(max_azimuthal_gap=360,max_takeoff_gap=180); R=[]
def go(name,a,mod=TRUE,rn={}):
    ev,c=run(*a[:3],model=mod,**{**L,**rn}); R.append(row(name,ev)); return ev
def net(ns,seed=9):
    r=np.random.default_rng(seed); az=r.uniform(0,360,ns); q=60e3*np.sqrt(r.uniform(.01,1,ns)); x,y=q*np.sin(np.radians(az)),q*np.cos(np.radians(az))
    return pd.DataFrame(dict(network="XX",station=[f"N{k:02d}" for k in range(ns)],latitude=40+y/111190,longitude=-120+x/111190/np.cos(np.radians(40)),elevation=0.))
for ns in(12,20):
    N=net(ns)
    for rev in((),("N00",),("N00","N05"),("N00","N05","N07")): go(f"network of {ns}, {len(rev)} reversed",make(ne=40,net=N,reverse=rev))
# depth fixed, with a depth uncertainty given
a=make(ns=30); o=a[0].origins
go("30 st, depth fixed 0, sigma 5 km",(a[0].replace(origins=o.assign(depth=0.,depth_uncertainty=5000.)),*a[1:]))
go("30 st, depth +5km, sigma 5 km",(a[0].replace(origins=o.assign(depth=o.depth+5000,depth_uncertainty=5000.)),*a[1:]))
go("30 st, depth in km",(a[0].replace(origins=o.assign(depth=o.depth/1000)),*a[1:]))
go("30 st, depth above model",(a[0].replace(origins=o.assign(depth=-1500.)),*a[1:]))
hs=velocity.layered_model([0.],[6000.],[3430.]); slow=TRUE.assign(vp=TRUE.vp*.9)
go("30 st, 3 wrong models cycled",a,mod=[hs,slow,TRUE.assign(vp=TRUE.vp*1.1)])
# original on the same data
def orig(name,t,st,tr,**k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); r=ref.focal_mechanisms(t,st,TRUE,**{**L,**k})
        s=hash.focal_mechanisms(t,st,TRUE,**L)
    for who,q in(("HASH v1.2",r),("seis",s)):
        f=q.focal_mechanisms.query("preferred").merge(tr,on="event_id"); f["rot"]=source.kagan_angle(f.strike_1,f.dip_1,f.rake_1,f.s,f.d,f.r)
        u=f.quality.isin(["A","B"]); print(name,who,f.quality.value_counts().sort_index().to_dict(),"median rotation",round(f.rot.median(),1),"A/B rotated >30:",int((f.rot[u]>30).sum()),"of",int(u.sum()))
orig("good",*a[:3])
orig("depth in km",a[0].replace(origins=o.assign(depth=o.depth/1000)),*a[1:3])
orig("depth fixed 0",a[0].replace(origins=o.assign(depth=0.)),*a[1:3])
b=make(ns=30,bad=.5); orig("random polarities",*b[:3]); b=make(ns=16,bad=.5); orig("random, 16 st",*b[:3])
b=make(ns=30,depth=(100,2000)); orig("shallow, fixed 8 km",b[0].replace(origins=b[0].origins.assign(depth=8000.)),*b[1:3])
pd.set_option("display.width",250,"display.max_columns",30); print(pd.DataFrame(R).round(2).to_string())
