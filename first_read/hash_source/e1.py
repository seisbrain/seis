from hsim import *
import seis, seis.io as sio, traceback
from seis import core
L=dict(max_azimuthal_gap=360,max_takeoff_gap=180)
t,st,tr,amp=make(ne=4,ns=20,seed=5)
def show(name,f):
    print("==",name)
    with warnings.catch_warnings(record=True) as c:
        warnings.simplefilter("always")
        try:
            r=f(); fm=r.focal_mechanisms
            if len(fm)==0: print("no mechanisms")
            else:
                fm=fm.query("preferred").merge(tr,on="event_id",how="left"); fm["rot"]=source.kagan_angle(fm.strike_1,fm.dip_1,fm.rake_1,fm.s,fm.d,fm.r)
                print(fm[["event_id","quality","station_polarity_count","rot"]].round(1).to_string(header=False))
        except Exception as e: print("ERR",type(e).__name__,str(e)[:300])
    for w in c: print("  W",w.category.__name__,str(w.message)[:330])
F=lambda t=t,s=st,m=TRUE,**k: hash.focal_mechanisms(t,s,m,**{**L,**k})
show("base",F)
def pk(**k): return t.replace(picks=t.picks.assign(**k))
show("no onset",lambda:F(pk(onset="")))
show("U/D polarity",lambda:F(pk(polarity=t.picks.polarity.map({"positive":"U","negative":"D"}))))
show("up/down",lambda:F(pk(polarity=t.picks.polarity.map({"positive":"up","negative":"down"}))))
show("1/-1",lambda:F(pk(polarity=t.picks.polarity.map({"positive":1,"negative":-1}))))
show("no polarity",lambda:F(pk(polarity="")))
show("swapped lat lon in stations",lambda:F(s=st.rename(columns={"latitude":"longitude","longitude":"latitude"})))
show("lon sign",lambda:F(s=st.assign(longitude=-st.longitude)))
show("depth in km",lambda:F(t.replace(origins=t.origins.assign(depth=t.origins.depth/1000))))
show("model km/s",lambda:F(m=TRUE.assign(vp=TRUE.vp/1000,vs=TRUE.vs/1000)))
show("model depth km, v m/s",lambda:F(m=TRUE.assign(depth=TRUE.depth/1000)))
show("4 stations missing",lambda:F(s=st.iloc[::2]))
show("no depth",lambda:F(t.replace(origins=t.origins.assign(depth=np.nan))))
show("depth above",lambda:F(t.replace(origins=t.origins.assign(depth=-1500.))))
show("numeric ids",lambda:F(core.EventTables(events=t.events.assign(event_id=range(4)),origins=t.origins.assign(event_id=range(4)),picks=t.picks.assign(event_id=t.picks.event_id.str[1:].astype(int)))))
show("dup ids",lambda:F(core.concat_tables([t,t])))
show("default gaps",lambda:hash.focal_mechanisms(t,st,TRUE))
show("max_station_distance=120",lambda:F(max_station_distance=120))
show("depth_uncertainty 1 (km)",lambda:F(depth_uncertainty=1))
show("bad_fraction 10",lambda:F(bad_fraction=10))
cat=core.to_obspy(t); cat.write("t.xml","QUAKEML"); st.to_csv("st.csv",index=False); TRUE.to_csv("model.csv",index=False)
show("files",lambda:F(sio.read_events("t.xml"),sio.read_stations("st.csv"),"model.csv"))
show("no stations, no arrivals",lambda:hash.focal_mechanisms(t))
show("stations path",lambda:F(s="st.csv"))
