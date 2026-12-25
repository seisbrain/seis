"""
Differential tests against the original REAL (``vendor/real``, commit
6435ace, built by ``scripts/build_reference.sh``; see
:mod:`seis.test.reference.real`); they run with ``pytest --oracle``.

The association (``catalog_sel.txt`` and ``phase_sel.txt``) of
`seis.associate.real.compat`, which runs the port with
``legacy_real=True``, must equal REAL's to the last printed digit:
both compute the same f64 operations in the same order with the same libm,
so the files differ only in the magnitudes, which seis does not compute.
REAL's relocation is seeded from the clock and so compared statistically:
the port's lies in the same search box and its weighted RMS is at most
0.01 s above REAL's for at least 95% of the events.

The demo of REAL's repository (central Italy, 2016-10-14: 60 stations,
STA/LTA and PhaseNet picks) is fetched by ``scripts/build_reference.sh``
into ``build/reference/real-demo`` (``SEIS_REAL_DEMO_DIR``). One hour of
it runs by default; the full day, which takes REAL about 4 GB, only with
``SEIS_SLOW_TESTS``.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from real_helpers import (
    VP,
    VS,
    constant_table,
    named_stations,
    picks,
    stations,
    write_table,
)
from scipy.interpolate import RegularGridInterpolator
from seis._seis import real as _real
from shared import env_flag, requires_reference

import seis.associate.real as real
from seis.associate.real import compat
from seis.associate.real import io as rio
from seis.test.reference import real as ref

pytestmark = requires_reference("REAL")

VENDOR = Path(__file__).resolve().parents[2] / "vendor" / "real"
DEMO = VENDOR / "demo_real"
TTDB = DEMO / "REAL" / "tt_db" / "ttdb.txt"
STATIONS = DEMO / "Data" / "station.dat"

#: REAL's demo options (``demo_real/REAL/runREAL.pl``).
DEMO_OPTIONS = dict(
    D="2016/10/14/42.75",
    R="0.1/20/0.04/2/5",
    G="1.4/20/0.01/1",
    S="3/2/12/3/0.5/0.2/1/0.25/0.2/4",
    V="6.2/3.3",
)


def demo_dir() -> Path:
    """The fetched demo picks; fails (under ``--oracle``) when missing."""
    default = Path(os.environ.get("SEIS_BIN_DIR", ".")).resolve().parents[1]
    path = Path(os.environ.get("SEIS_REAL_DEMO_DIR", default / "real-demo"))
    if not (path / "20161014.zip").is_file():
        pytest.fail(
            f"REAL's demo picks are not in {path}: run scripts/build_reference.sh "
            "or set SEIS_REAL_DEMO_DIR"
        )
    return path


def _slice(src: zipfile.ZipFile, out: Path, start: float, end: float) -> Path:
    """The STA/LTA pick files of the demo zip, cut to [start, end) s."""
    out.mkdir(parents=True, exist_ok=True)
    for name in src.namelist():
        base = name.rsplit("/", 1)[-1]
        if not base.endswith((".P.txt", ".S.txt")) or "__MACOSX" in name:
            continue
        rows = [
            line
            for line in src.read(name).decode().splitlines()
            if line.split() and start <= float(line.split()[0]) < end
        ]
        if rows:
            (out / base).write_text("\n".join(rows) + "\n")
    return out


def _sel_lines(text: str) -> list[str]:
    """The lines of a ``_sel`` file with the magnitude columns blanked."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 17:  # event: magnitude and its spread
            parts[10:12] = ["-", "-"]
        out.append(" ".join(parts))
    return out


def _box(options: dict) -> tuple[float, float, float, float]:
    """The relocation's search box of REAL's options: latitude and
    longitude half-widths (degrees), the deepest depth (m) and the
    origin-time half-width (s, the P window)."""
    r = [float(v) for v in options["R"].split("/")]
    d = options["D"].split("/")
    vp0 = float(options["V"].split("/")[0])
    lat_center = float(d[3]) if len(d) > 3 else 0.0
    dx, rh, dh = r[2], r[1], r[3]
    window = np.hypot(np.sqrt(2) * dx * 111.19, dh) / vp0
    return 2 * dx, 2 * dx / np.cos(np.radians(lat_center)), rh * 1000, window


def _compare(original: dict[str, str], port: tuple[Path, dict], options: dict):
    """REAL's outputs against the port's files and unrounded result: identical
    association, the relocations compared statistically."""
    directory, out = port
    files = {name: (directory / name).read_text() for name in ref.FILES}
    for name in ("catalog_sel.txt", "phase_sel.txt"):
        assert _sel_lines(files[name]) == _sel_lines(original[name]), name
    a = rio.read_hypoloc_sa(text=original["hypolocSA.dat"])
    grid = rio.read_catalog_sel(text=original["catalog_sel.txt"])
    assert len(a) == len(out["time"]) == len(grid)
    np.testing.assert_array_equal(a["n_picks"], out["n_picks"])
    dlat, dlon, deepest, window = _box(options)
    # REAL's (printed to 1e-4 degrees, 1 m and 1 ms)
    assert (np.abs(a["latitude"] - grid["latitude"]) <= dlat + 1e-4).all()
    assert (np.abs(a["longitude"] - grid["longitude"]) <= dlon + 1e-4).all()
    assert a["depth"].between(0, deepest + 1).all()
    offset = (a["time"] - grid["time"]).dt.total_seconds()
    assert (offset.abs() <= window + 1e-3).all()
    # the port's (depths in km)
    for name, half in (("latitude", dlat), ("longitude", dlon), ("time", window)):
        assert (np.abs(out[name] - out[f"grid_{name}"]) <= half + 1e-9).all(), name
    assert ((out["depth"] >= 0) & (out["depth"] <= deepest / 1000 + 1e-9)).all()
    assert np.isfinite(out["rms"]).all()
    worse = (out["rms"] > a["rms"] + 0.01).mean() if len(a) else 0.0
    assert worse <= 0.05, f"{worse:.1%} of the relocations are worse than REAL's"
    _, pa = rio.read_hypophase(text=original["hypophase.dat"])
    _, pb = rio.read_hypophase(text=files["hypophase.dat"])
    pd.testing.assert_frame_equal(pa[["station", "phase"]], pb[["station", "phase"]])


def _run_both(stations_file, pickdir, ttime, tmp_path, **options):
    """REAL's files, and the port's directory of files and unrounded result."""
    original = ref.run(stations_file, pickdir, ttime, **options, threads=2)
    results, write = [], compat._write

    def keep(out, *args):
        results.append(out)
        write(out, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(compat, "_write", keep)
        compat.run(
            stations_file, pickdir, ttime, **options, directory=tmp_path / "port"
        )
    return original, (tmp_path / "port", results[0])


@pytest.fixture(scope="module")
def demo_zip():
    with zipfile.ZipFile(demo_dir() / "20161014.zip") as z:
        yield z


@pytest.mark.parametrize("hours", [(0, 1), (13, 14)])
def test_demo_slices(demo_zip, tmp_path, hours):
    pickdir = _slice(demo_zip, tmp_path / "picks", hours[0] * 3600, hours[1] * 3600)
    original, port = _run_both(STATIONS, pickdir, TTDB, tmp_path, **DEMO_OPTIONS)
    assert len(rio.read_catalog_sel(text=original["catalog_sel.txt"])) > 10
    _compare(original, port, DEMO_OPTIONS)


@pytest.mark.skipif(not env_flag("SEIS_SLOW_TESTS"), reason="SEIS_SLOW_TESTS")
def test_demo_day(demo_zip, tmp_path):
    pickdir = _slice(demo_zip, tmp_path / "picks", 0, 86400)
    original, port = _run_both(STATIONS, pickdir, TTDB, tmp_path, **DEMO_OPTIONS)
    assert len(rio.read_catalog_sel(text=original["catalog_sel.txt"])) > 800
    _compare(original, port, DEMO_OPTIONS)


def _phasenet(out: Path, start: float, end: float) -> Path:
    """The demo's PhaseNet picks as REAL's pick files (sample index at
    100 Hz after midnight, probability as weight, amplitude)."""
    table = pd.read_csv(demo_dir() / "picks.csv", sep="\t")
    out.mkdir(parents=True, exist_ok=True)
    for _, row in table.iterrows():
        net, sta = row["fname"].split("_")[-3:-1]
        t0 = pd.Timestamp(row["t0"])
        offset = (t0 - t0.normalize()).total_seconds()
        for phase, idx, prob, amp in (
            ("P", row["p_idx"], row["p_prob"], row["p_amp"]),
            ("S", row["s_idx"], row["s_prob"], row["s_amp"]),
        ):
            values = [
                [float(v) for v in col.strip("[]").split(",") if v]
                for col in (idx, prob, amp)
            ]
            lines = [
                f"{offset + i / 100:.3f} {p:.3f} {a:.3e}\n"
                for i, p, a in zip(*values, strict=True)
                if start <= offset + i / 100 < end
            ]
            if lines:
                with open(out / f"{net}.{sta}.{phase}.txt", "a") as f:
                    f.writelines(lines)
    return out


def test_demo_phasenet(tmp_path):
    pickdir = _phasenet(tmp_path / "picks", 0, 3600)
    options = {**DEMO_OPTIONS, "S": "3/2/8/2/0.5/0.1/1.2/0"}
    original, port = _run_both(STATIONS, pickdir, TTDB, tmp_path, **options)
    assert len(rio.read_catalog_sel(text=original["catalog_sel.txt"])) > 10
    _compare(original, port, options)


def _demo_syn_picks(out: Path) -> tuple[Path, pd.DataFrame]:
    """Picks of ``demo_syn``'s catalog at its stations, from the table
    ``demo_syn/tt_db/ttdb.txt`` (bilinear; REAL's ``create_pk.py`` uses
    TauP on the same model)."""
    table = _real.parse_table((VENDOR / "demo_syn" / "tt_db" / "ttdb.txt").read_text())
    distance, depth = np.unique(table["distance"]), np.unique(table["depth"])
    st = rio.read_stations(VENDOR / "demo_syn" / "station.dat")
    cat = pd.read_csv(
        VENDOR / "demo_syn" / "layermodel" / "catalog_use.txt",
        sep=r"\s+",
        names=["time", "longitude", "latitude", "depth", "magnitude"],
    )
    cat["time"] = pd.to_datetime(cat["time"]).dt.tz_localize(None)
    rows = []
    for _, e in cat.iterrows():
        d = _arc(e.latitude, e.longitude, st["latitude"], st["longitude"])
        for phase in ("P", "S"):
            times = table[f"{phase.lower()}_time"].reshape(len(depth), len(distance))
            # (no pick at a distance beyond the table)
            at = RegularGridInterpolator((depth, distance), times, bounds_error=False)
            t = at(np.column_stack([np.full(len(d), e.depth), d]))
            rows.append(
                pd.DataFrame(
                    {
                        "network": st["network"],
                        "station": st["station"],
                        "phase_hint": phase,
                        "time": e.time + pd.to_timedelta(t, "s"),
                    }
                )
            )
    rio.write_picks(pd.concat(rows, ignore_index=True), out, date="2016-10-14")
    return out, cat


def _arc(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(np.asarray(lat2))
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(
        np.radians(np.asarray(lon2) - lon1)
    )
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


@pytest.mark.parametrize("layered", [False, True], ids=["homomodel", "layermodel"])
def test_demo_syn(tmp_path, layered):
    pickdir, truth = _demo_syn_picks(tmp_path / "pk")
    options = dict(
        D="2016/10/14", R="0.1/20/0.02/2/5", V="6.2/3.3", S="3/2/5/2/0.5/0.0/1.5"
    )
    ttime = None
    if layered:
        options["G"] = "1.4/20/0.01/1"
        ttime = VENDOR / "demo_syn" / "tt_db" / "ttdb.txt"
    stations_file = VENDOR / "demo_syn" / "station.dat"
    original, port = _run_both(stations_file, pickdir, ttime, tmp_path, **options)
    _compare(original, port, options)
    if layered:
        found = rio.read_hypoloc_sa(tmp_path / "port" / "hypolocSA.dat")
        assert len(found) >= 0.95 * len(truth)


def _synthetic(root: Path, n: int, n_events: int, *, gap: float, seed: int):
    """REAL's station list and pick files of a made-up network of ``n`` by ``n``
    stations around (42.75 N, 13.25 E), up to 500 m high: codes of different
    lengths, a tenth of the picks missing, noise and false picks, one station
    with S picks only and one with none."""
    st = stations(n, 0.5 / (n - 1), center=(42.75, 13.25))
    n_false = len(st) * n_events // 4
    pk, _ = picks(st, n_events, gap=gap, seed=seed, false_picks=n_false, noise=0.05)
    rng = np.random.default_rng(seed)
    st["network"] = np.where(np.arange(len(st)) % 3 == 0, "XO", "IV")
    st["station"] = [f"S{'X' * (i % 4)}{i}" for i in range(len(st))]
    st["elevation"] = rng.uniform(0.0, 500.0, len(st))
    pk = pk[rng.uniform(size=len(pk)) >= 0.1]
    pk = pk[(pk["station"] != st["id"].iloc[-1])]
    pk = pk[(pk["station"] != st["id"].iloc[-2]) | (pk["phase"] == "S")]
    rows = st.set_index("id").loc[pk["station"]]
    seconds = np.round(pk["time"].to_numpy() * 1e9).astype("timedelta64[ns]")
    table = pd.DataFrame(
        {
            "network": rows["network"].to_numpy(),
            "station": rows["station"].to_numpy(),
            "phase_hint": pk["phase"].to_numpy(),
            "time": np.datetime64("2016-10-14", "ns") + seconds,
            "probability": rng.uniform(0.3, 1.0, len(pk)),
        }
    )
    rio.write_stations(st, root / "station.dat")
    rio.write_picks(table, root / "picks", date="2016-10-14")
    return root / "station.dat", root / "picks"


#: Options of the made-up networks, and what each case changes.
SYNTHETIC_OPTIONS = dict(
    D="2016/10/14/42.75",
    R="0.1/20/0.04/2/5",
    S="3/2/8/2/0.5/0.1/1.2/0.25/0.5/4",
    V="6.0/3.5",
)
ELEVATIONS = {"V": "6.0/3.5/5.5/3.0/1"}


@pytest.mark.parametrize(
    ("table", "network", "options"),
    [
        (True, (6, 12, 40.0), ELEVATIONS),
        (False, (6, 12, 40.0), ELEVATIONS | {"S": "3/2/8/2/0.5/0.1/1.2/0/0.5/4"}),
        (False, (6, 12, 40.0), {"R": "0.12/16/0.03/4/2/300/0.4/42.75/13.25"}),
        (False, (7, 40, 6.0), {"S": "3/2/6/2/0.6/0.1/1.6/0.5/0.6/4"}),
        (
            False,
            (7, 40, 6.0),
            {"R": "0.1/12/0.05/3/0", "S": "2/1/4/1/0.8/0.1/2.0/0/0.6/3"},
        ),
    ],
    ids=[
        "table-and-elevations",
        "elevations",
        "gap-cutoff-and-centre",
        "events-close-in-time",
        "no-least-time-between-events",
    ],
)
def test_synthetic_networks(tmp_path, table, network, options):
    n, n_events, gap = network
    station, pickdir = _synthetic(tmp_path, n, n_events, gap=gap, seed=n)
    options, ttime = SYNTHETIC_OPTIONS | options, None
    if table:
        ttime = tmp_path / "ttdb.txt"
        options["G"] = write_table(constant_table(), ttime)
    original, port = _run_both(station, pickdir, ttime, tmp_path, **options)
    events = rio.read_catalog_sel(text=original["catalog_sel.txt"])
    assert len(events) >= n_events / 2
    _compare(original, port, options)


def test_late_picks(tmp_path):
    """Picks after REAL's last time (2.7e6 s), third in every pick file and first
    too in one: REAL reads each file only up to them (``DetermineNg``)."""
    station, pickdir = _synthetic(tmp_path, 6, 12, gap=40.0, seed=9)
    compat.run(station, pickdir, **SYNTHETIC_OPTIONS, directory=tmp_path / "all")
    late = "3000000.0 0.5 0.0\n"
    for i, path in enumerate(sorted(pickdir.iterdir())):
        lines = path.read_text().splitlines(keepends=True)
        lines.insert(2, late)
        path.write_text(late * (i == 0) + "".join(lines))
    original, port = _run_both(station, pickdir, None, tmp_path, **SYNTHETIC_OPTIONS)
    every = rio.read_catalog_sel(tmp_path / "all" / "catalog_sel.txt")
    assert len(rio.read_catalog_sel(text=original["catalog_sel.txt"])) < len(every)
    _compare(original, port, SYNTHETIC_OPTIONS)


def test_api_legacy_matches_real(tmp_path):
    """`seis.associate.real.legacy.associate` gives REAL's events of a synthetic
    network."""
    st = stations(6, 0.08)
    pk, _ = picks(st, 20, gap=10.0, false_picks=60, noise=0.05)
    st = st.rename(columns={"code": "station"})
    rio.write_stations(st, tmp_path / "station.dat")
    day = np.datetime64("2016-10-14", "ns")
    rows = st.set_index("id").loc[pk["station"]]
    table = pd.DataFrame(
        {
            "network": rows["network"].to_numpy(),
            "station": rows["station"].to_numpy(),
            "phase_hint": pk["phase"].to_numpy(),
            "time": day
            + np.round(pk["time"].to_numpy() * 1e9).astype("timedelta64[ns]"),
        }
    )
    rio.write_picks(table, tmp_path / "picks", date="2016-10-14")
    original = ref.run(
        tmp_path / "station.dat",
        tmp_path / "picks",
        D="2016/10/14/42.0",
        R="0.15/20/0.02/2/5",
        V="6.0/3.5",
        S="3/2/8/0/0.5/0.1/1.2/0",
    )
    grid = rio.read_catalog_sel(text=original["catalog_sel.txt"])
    back = rio.read_picks(tmp_path / "picks", st, date="2016-10-14")
    origins = real.legacy.associate(
        back,
        named_stations(st),
        velocity_p=VP,
        velocity_s=VS,
        search_radius=0.15 * 111_190.0,
        horizontal_spacing=0.02 * 111_190.0,
        min_s_picks=2,
        max_station_distance=180 * 111_190.0,
        settings={"tint": 5.0, "SAnum": 0},
    ).catalog.origins
    assert len(origins) == len(grid) > 10
    np.testing.assert_allclose(origins["latitude"], grid["latitude"], atol=5e-5)
    np.testing.assert_allclose(origins["used_phase_count"], grid["n_picks"])
