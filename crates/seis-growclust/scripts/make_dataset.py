"""Synthetic GrowClust benchmark data: clustered events, the EXAMPLE's
stations and velocity model, and dt.cc differential times from TauP's
travel times (as the datasets timed in PORTING.md, "Performance").

usage: python make_dataset.py OUTDIR N_EVENTS TARGET_DTS [SEED]

Writes OUTDIR/IN/{evlist,stlist,vzmodel,xcordata}.txt, the control files
OUTDIR/ctl0.inp and OUTDIR/ctl10.inp (the EXAMPLE's settings with nboot 0
and 10), OUTDIR/data.npz (the arrays and the true locations) and, for
`examples/relocate_3d_grids.rs`, OUTDIR/3d/{events,stations,dts}.txt. Needs
the seis extension, numpy and scipy.
"""

import datetime as dtm
import math
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

import seis.io as sio
from seis import taup

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "..", "..", "vendor", "growclust", "EXAMPLE")

out, nq, target = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
rng = np.random.default_rng(seed)
os.makedirs(os.path.join(out, "IN"), exist_ok=True)
os.makedirs(os.path.join(out, "OUT"), exist_ok=True)
os.makedirs(os.path.join(out, "TT"), exist_ok=True)

# stations and model from EXAMPLE
with open(os.path.join(EX, "IN", "stlist.txt")) as fh:
    st = [row.split() for row in fh if row.strip()]
sname = np.array([s[0] for s in st])
slat = np.array([float(s[1]) for s in st])
slon = np.array([float(s[2]) for s in st])
vz = np.loadtxt(os.path.join(EX, "IN", "vzmodel.txt"))
model = sio.read_velocity_model(
    os.path.join(EX, "IN", "vzmodel.txt"),
    file_format="growclust.vzmodel",
    vp_vs_ratio=1.732,
    gradient_step=250.0,
)
# seis takes and gives m, the files and this script km
table = taup.travel_time_table(
    model, grid_spacing=1e3, distance_max=200e3, depth_max=26e3
).pivot(index=["phase", "distance"], columns="depth", values="travel_time")
TP, TS = table.loc["P"], table.loc["S"]
D, Z = TP.index.to_numpy() / 1e3, TP.columns.to_numpy() / 1e3
TP, TS = TP.to_numpy(), TS.to_numpy()


def tt(table, d, z):
    fx = (d - D[0]) / (D[1] - D[0])
    fz = (z - Z[0]) / (Z[1] - Z[0])
    ix = np.clip(fx.astype(int), 0, len(D) - 2)
    iz = np.clip(fz.astype(int), 0, len(Z) - 2)
    ax, az = fx - ix, fz - iz
    t1 = table[ix, iz] + ax * (table[ix + 1, iz] - table[ix, iz])
    t2 = table[ix, iz + 1] + ax * (table[ix + 1, iz + 1] - table[ix, iz + 1])
    return t1 + az * (t2 - t1)


lat0, lon0 = 39.66, -119.69
kmlat = 111.19
kmlon = kmlat * math.cos(math.radians(lat0))
# events: clusters of ~40 events in a 30 x 30 km box, 4-12 km deep
ncl = max(nq // 40, 1)
cx = rng.uniform(-15, 15, ncl)
cy = rng.uniform(-15, 15, ncl)
cz = rng.uniform(4, 12, ncl)
cl = rng.integers(0, ncl, nq)
x = cx[cl] + rng.normal(0, 0.4, nq)
y = cy[cl] + rng.normal(0, 0.4, nq)
z = np.clip(cz[cl] + rng.normal(0, 0.4, nq), 1.5, 20)
t0 = 1.35e9 + np.sort(rng.uniform(0, 3.0e7, nq))
# catalog = truth + errors
xc = x + rng.normal(0, 0.3, nq)
yc = y + rng.normal(0, 0.3, nq)
zc = np.clip(z + rng.normal(0, 0.6, nq), 0.5, 22)
tc = t0 + rng.normal(0, 0.03, nq)
tc = np.round(tc, 3)
lat = np.round(lat0 + yc / kmlat, 5)
lon = np.round(lon0 + xc / kmlon, 5)
zc = np.round(zc, 3)

# pairs: k nearest catalog neighbours, deduplicated; about 11 dts per pair
per_pair = 11.2
want_pairs = target / per_pair
tree = cKDTree(np.c_[xc, yc, zc])
k = 2
while True:
    _, nb = tree.query(np.c_[xc, yc, zc], k=k + 1)
    a = np.repeat(np.arange(nq), k)
    b = nb[:, 1:].ravel()
    p = np.unique(np.c_[np.minimum(a, b), np.maximum(a, b)], axis=0)
    if len(p) >= want_pairs or k > 200:
        break
    k += 1
rng.shuffle(p)
p = p[: int(want_pairs)]
p = p[np.lexsort((p[:, 1], p[:, 0]))]
npair = len(p)
# observations: n stations per pair (4-10, nearest-biased), P always, S 60 %
ex, ey = (slon - lon0) * kmlon, (slat - lat0) * kmlat
nsta = rng.integers(4, 11, npair)
rows_pair, rows_sta, rows_ph = [], [], []
for ip in range(npair):
    sel = rng.choice(len(sname), nsta[ip], replace=False)
    for s in sel:
        rows_pair.append(ip)
        rows_sta.append(s)
        rows_ph.append(1)
        if rng.uniform() < 0.6:
            rows_pair.append(ip)
            rows_sta.append(s)
            rows_ph.append(2)
rp = np.array(rows_pair)
rs = np.array(rows_sta)
rph = np.array(rows_ph)
e1, e2 = p[rp, 0], p[rp, 1]


def trav(e, s, ph):
    d = np.hypot(x[e] - ex[s], y[e] - ey[s])
    return np.where(ph == 1, tt(TP, d, z[e]), tt(TS, d, z[e]))


tdif = (t0[e1] - tc[e1] + trav(e1, rs, rph)) - (t0[e2] - tc[e2] + trav(e2, rs, rph))
noise = rng.normal(0, 0.004, len(rp))
out_ = rng.uniform(size=len(rp)) < 0.03
noise[out_] = rng.normal(0, 0.1, out_.sum())
tdif = np.round(tdif + noise, 5)
rx = np.round(rng.uniform(0.5, 1.0, len(rp)), 4)
print(f"events {nq} pairs {npair} dts {len(rp)} k {k}")

ids = np.arange(1, nq + 1) + 100000
# event list (format 1)

with open(os.path.join(out, "IN", "evlist.txt"), "w") as fh:
    for q in range(nq):
        ts = dtm.datetime(1970, 1, 1) + dtm.timedelta(seconds=float(tc[q]))
        sec = ts.second + ts.microsecond / 1e6
        fh.write(
            f"{ts.year} {ts.month:2d} {ts.day:2d} {ts.hour:2d} {ts.minute:2d} "
            f"{sec:6.3f} {lat[q]:9.5f} {lon[q]:10.5f} {zc[q]:7.3f}   1.00  0.000  "
            f"0.000  0.000 {ids[q]:9d}\n"
        )
with open(os.path.join(out, "IN", "stlist.txt"), "w") as fh:
    for n, a_, o_ in zip(sname, slat, slon, strict=True):
        fh.write(f"{n:<6s} {a_:8.4f} {o_:9.4f}\n")
with open(os.path.join(out, "IN", "vzmodel.txt"), "w") as fh:
    for r in vz:
        fh.write(f"{r[0]:5.1f} {r[1]:4.1f} {r[2]:4.1f}\n")
starts = np.searchsorted(rp, np.arange(npair))
ends = np.searchsorted(rp, np.arange(npair), side="right")
phs = np.array(["", "P", "S"])
lines = []
for ip in range(npair):
    lines.append(f"# {ids[p[ip, 0]]:8d} {ids[p[ip, 1]]:8d}  0.000")
    for k_ in range(starts[ip], ends[ip]):
        lines.append(
            f"{sname[rs[k_]]:>7s} {tdif[k_]:8.5f} {rx[k_]:6.4f} {phs[rph[k_]]}"
        )
with open(os.path.join(out, "IN", "xcordata.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
with open(os.path.join(EX, "ssprings.inp")) as fh:
    ctl = fh.read()
nboot_line = "* nboot  nbranch_min\n   0         1\n"
assert nboot_line in ctl
for nboot in (0, 10):
    with open(os.path.join(out, f"ctl{nboot}.inp"), "w") as fh:
        new = f"* nboot  nbranch_min\n  {nboot:2d}         1\n"
        fh.write(ctl.replace(nboot_line, new))
np.savez(
    os.path.join(out, "data.npz"),
    time=tc,
    latitude=lat,
    longitude=lon,
    depth_km=zc,
    ids=ids,
    sname=sname,
    slat=slat,
    slon=slon,
    event_1=e1,
    event_2=e2,
    station=rs,
    phase=rph - 1,  # (seis's codes: 0 P, 1 S; the files' 1 and 2)
    dt=tdif,
    cc=rx,
    true_x=x,
    true_y=y,
    true_z=z,
    true_t=t0,
    kmlat=kmlat,
    kmlon=kmlon,
    lat0=lat0,
    lon0=lon0,
)

# Plain-text arrays for examples/relocate_3d_grids.rs (phases 0 = P, 1 = S,
# as DiffTimes takes them; rph holds the files' 1 and 2).
os.makedirs(os.path.join(out, "3d"), exist_ok=True)
with open(os.path.join(out, "3d", "events.txt"), "w") as fh:
    for t, la, lo, z_ in zip(tc, lat, lon, zc, strict=True):
        fh.write(f"{float(t)!r} {float(la)!r} {float(lo)!r} {float(z_)!r}\n")
with open(os.path.join(out, "3d", "stations.txt"), "w") as fh:
    for n, a_, o_ in zip(sname, slat, slon, strict=True):
        fh.write(f"{n} {float(a_)!r} {float(o_)!r}\n")
with open(os.path.join(out, "3d", "dts.txt"), "w") as fh:
    for a_, b_, s_, p_, t_, w_ in zip(e1, e2, rs, rph, tdif, rx, strict=True):
        fh.write(f"{a_} {b_} {s_} {p_ - 1} {float(t_)!r} {float(w_)!r}\n")
