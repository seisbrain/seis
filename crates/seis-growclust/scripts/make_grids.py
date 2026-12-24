"""3-D benchmark inputs for a make_dataset.py dataset: P travel-time volume
grids per station in NonLinLoc format (float, 0.5 km spacing, sampled from
TauP's travel times; events and stations projected with tmerc; GrowClust3D
derives S with Vp/Vs 1.732), and GrowClust3D.jl control files.

usage: python make_grids.py DATASET

Writes DATASET/jl/{in,grids,out}, DATASET/jl/run0.inp and run10.inp (nboot 0
and 10, for vendor/growclust3d/examples/run_growclust3D.jl run from
DATASET/jl) and DATASET/3d/meta.txt (for examples/relocate_3d_grids.rs).
"""

import os
import shutil
import sys

import numpy as np

import seis.io as sio
from seis import taup
from seis.core.proj import Projection

ds = sys.argv[1]
d = np.load(f"{ds}/data.npz")
jl = f"{ds}/jl"
for sub in ("in", "grids", "out"):
    os.makedirs(f"{jl}/{sub}", exist_ok=True)
lat0, lon0 = float(d["lat0"]), float(d["lon0"])
proj = Projection.from_proj("tmerc", "WGS84", lat0, lon0, 0.0)
sx, sy = (v / 1e3 for v in proj.to_xy(d["slat"], d["slon"]))
model = sio.read_velocity_model(
    f"{ds}/IN/vzmodel.txt",
    file_format="growclust.vzmodel",
    vp_vs_ratio=1.732,
    gradient_step=250.0,
)
# seis takes and gives m, the files and this script km
rows = taup.travel_time_table(
    model, grid_spacing=1e3, distance_max=200e3, depth_max=26e3
)
TP = rows[rows["phase"] == "P"].pivot(
    index="distance", columns="depth", values="travel_time"
)
D, Z = TP.index.to_numpy() / 1e3, TP.columns.to_numpy() / 1e3
TP = TP.to_numpy()


def tt(dist, z):
    fx = (dist - D[0]) / (D[1] - D[0])
    fz = (z - Z[0]) / (Z[1] - Z[0])
    ix = np.clip(fx.astype(int), 0, len(D) - 2)
    iz = np.clip(fz.astype(int), 0, len(Z) - 2)
    ax, az = fx - ix, fz - iz
    t1 = TP[ix, iz] + ax * (TP[ix + 1, iz] - TP[ix, iz])
    t2 = TP[ix, iz + 1] + ax * (TP[ix + 1, iz + 1] - TP[ix, iz + 1])
    return t1 + az * (t2 - t1)


# event region in projected km
ex, ey = (v / 1e3 for v in proj.to_xy(d["latitude"], d["longitude"]))
x0 = np.floor(min(ex.min(), -20) - 4)
y0 = np.floor(min(ey.min(), -20) - 4)
x1 = np.ceil(max(ex.max(), 20) + 4)
y1 = np.ceil(max(ey.max(), 20) + 4)
h = 0.5
nx, ny, nz = int((x1 - x0) / h) + 1, int((y1 - y0) / h) + 1, 49
gx = x0 + h * np.arange(nx)
gy = y0 + h * np.arange(ny)
gz = h * np.arange(nz)
X, Y, Zg = np.meshgrid(gx, gy, gz, indexing="ij")
for k, name in enumerate(d["sname"]):
    a = tt(np.hypot(X - sx[k], Y - sy[k]), Zg).astype(np.float32)
    stem = f"{jl}/grids/model.P.{name}.time"
    with open(stem + ".hdr", "w") as fh:
        fh.write(
            f"{nx} {ny} {nz}  {x0:.6f} {y0:.6f} 0.000000  "
            f"{h:.6f} {h:.6f} {h:.6f} TIME FLOAT\n"
            f"{name} {sx[k]:.6f} {sy[k]:.6f} 0.000000\n"
            f"TRANSFORM  TRANS_MERC RefEllipsoid WGS-84  LatOrig {lat0:.6f}  "
            f"LongOrig {lon0:.6f}  RotCW 0.000000\n"
        )
    a.tofile(stem + ".buf")
shutil.copy(f"{ds}/IN/evlist.txt", f"{jl}/in/evlist.txt")
with open(f"{jl}/in/stlist.txt", "w") as fh:
    for n, a_, o_ in zip(d["sname"], d["slat"], d["slon"], strict=True):
        fh.write(f"{n} {a_:.6f} {o_:.6f} 0.0\n")
if not os.path.exists(f"{jl}/in/xcordata.txt"):
    os.symlink(os.path.abspath(f"{ds}/IN/xcordata.txt"), f"{jl}/in/xcordata.txt")
for nboot in (0, 10):
    with open(f"{jl}/run{nboot}.inp", "w") as fh:
        fh.write(
            "* evlist_fmt\n1\n* fin_evlist\nin/evlist.txt\n"
            "* stlist_fmt\n2\n* fin_stlist\nin/stlist.txt\n"
            "* xcordat_fmt tdif_fmt\n1 12\n* fin_xcordat\nin/xcordata.txt\n"
            "* ttabsrc\nnllgrid\n* fin_vzmdl\nmodel\n* fdir_ttab\ngrids/\n"
            f"* projection\ntmerc WGS84 {lon0:.6f} {lat0:.6f} 0.0\n"
            "* vpvs_factor\n1.732\n* tt_zmin tt_zmax\n0.0 24.0\n"
            "* tt bounds\n-90.0 90.0 -90.0 90.0\n"
            "* rmin delmax rmsmax\n0.6 80 0.2\n"
            "* rpsavgmin rmincut ngoodmin iponly\n0 0 0 0\n"
            f"* nboot nbranch_min\n{nboot} 1\n"
            "* fout_cat\nout/out.cat\n* fout_clust\nout/out.clust\n"
            "* fout_log\nout/out.log\n"
            "* fout_boot\nout/out.boot\n"
        )
with open(f"{ds}/3d/meta.txt", "w") as fh:
    fh.write(f"{lat0!r} {lon0!r} {os.path.abspath(jl)}/grids\n")
print(f"grids {nx} x {ny} x {nz} for {len(d['sname'])} stations")
