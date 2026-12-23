from hsim import *
R=[]; W={}
L=dict(max_azimuthal_gap=360,max_takeoff_gap=180)
def go(name,mk={},rn={},mod=None,post=None):
    t,st,tr,amp=make(**mk)
    if post: t=post(t)
    ev,c=run(t,st,tr,**({"model":mod} if mod is not None else {}),**rn); R.append(row(name,ev)); 
    k={w.category.__name__ for w in c}; print(name,k,flush=True); return ev
sl=TRUE.copy(); sl["vp"]*=.9; sl["vs"]*=.9
fa=TRUE.copy(); fa["vp"]*=1.1
hs=velocity.layered_model([0.],[6000.],[3430.]); miss=TRUE.iloc[[0,2,3]].reset_index(drop=True)
two=velocity.layered_model([0.,8000],[5000.,6500],[2900.,3700.])
def dz(d=None,fix=None):
    def f(t):
        o=t.origins; o["depth"]=fix if fix is not None else o["depth"]+d; return t.replace(origins=o)
    return f
def flip(t):
    p=t.picks; p["polarity"]=p.polarity.map({"positive":"negative","negative":"positive"}); return t.replace(picks=p)
go("good, 30 st, default limits",dict(ns=30)); go("good, 30 st",dict(ns=30),L); go("16 st",dict(ns=16),L); go("10 st",dict(ns=10),L); go("8 st",dict(ns=8),L)
go("8 st, min_observations=4..6st",dict(ns=6),{**L,"min_observations":4})
go("30 st in 180 deg",dict(ns=30,sector=180),L); go("16 st in 180 deg",dict(ns=16,sector=180),L); go("16 st in 90 deg",dict(ns=16,sector=90),L); go("30 st in 90 deg",dict(ns=30,sector=90),L)
for b in(.1,.2,.3): go(f"30 st, {b:.0%} wrong",dict(ns=30,bad=b),L)
for b in(.1,.2,.3): go(f"16 st, {b:.0%} wrong",dict(ns=16,bad=b),L)
go("30 st, 50% wrong (random)",dict(ns=30,bad=.5),L); go("16 st, 50% wrong (random)",dict(ns=16,bad=.5),L)
go("30 st all reversed",dict(ns=30),L,post=flip)
for nm,m in(("slow 10%",sl),("fast 10%",fa),("half-space",hs),("layer missing",miss),("two layer",two)): go("30 st, model "+nm,dict(ns=30),L,m)
for d in(5000,-4000): go(f"30 st, depth {d:+}",dict(ns=30),L,post=dz(d))
for z in(0,100,5000,20000): go(f"30 st, depth fixed {z}",dict(ns=30),L,post=dz(fix=z))
go("30 st, shallow events 0-2km",dict(ns=30,depth=(100,2000)),L)
go("30 st, shallow events, fixed 8km",dict(ns=30,depth=(100,2000)),L,post=dz(fix=8000))
pd.set_option("display.width",250,"display.max_columns",30); d=pd.DataFrame(R); print(d.round(2).to_string()); d.to_csv("h1.csv")
