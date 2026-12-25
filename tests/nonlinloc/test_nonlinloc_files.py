"""
NonLinLoc file formats: parsing, writing back, and hypothesis fuzzing of
every parser (valid text with at most one aspect perturbed: never a crash,
only ``ValueError``; on a seeded sample the success path is reached often).

The files in ``data/`` were written by the original programs (Vel2Grid,
Grid2Time and NLLoc v7.1.07) for ``seis.examples.make_synthetic``
and cut to a few lines.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from nll_helpers import (
    MODEL,
    PROJECTION,
    Draws,
    pick_arrays,
    small_grids,
    stations,
)
from seis._seis import common as _common
from seis._seis import nonlinloc as _nll
from shared import SAMPLE_SEED, make_synthetic, written

import seis.io as sio
from seis.core import to_tables
from seis.locate import nonlinloc as nll
from seis.test import assert_strings_moved

DATA = Path(__file__).parent / "data"
HYP = (DATA / "event.hyp").read_text()
OBS = (DATA / "picks.obs").read_text()
#: NLLOC_OBS times are written to 0.1 ms: half of that, plus float rounding.
TIME_TOL = 5e-5 + 1e-6
CONTROL = (DATA / "control.in").read_text()
HEADER = (
    "1 277 83  0.000000 0.000000 -1.000000  0.500000 0.500000 0.500000 TIME2D FLOAT\n"
    "XX_S003_-- 34.501056 -0.212019 0.000000\n"
    "TRANSFORM  AZIMUTHAL_EQUIDIST RefEllipsoid WGS-84  LatOrig 40.002608  "
    "LongOrig -119.991819  RotCW 0.000000\n"
)
JUNK = [
    "nan",
    "inf",
    "-1e309",
    "1e400",
    "x",
    "",
    "-",
    "999999999999999999999",
    "\x00",
    "é",
    "-0",
]


def test_hyp():
    (h,) = nll.io.read_hyp(text=HYP)
    v = h["values"]
    assert h["status"] == "LOCATED" and h["status_comment"] == "Location completed."
    assert h["file_root"] == "./loc/seis.20240501.120056_1.grid0"
    # lengths in m, covariances in m^2; counts and ratios as written
    assert v["HYPOCENTER.x"] == pytest.approx(4833.81, rel=1e-15)
    assert v["QUALITY.Nphs"] == 32 and v["VPVSRATIO.VpVsRatio"] == 1.75
    assert v["STATISTICS.ZZ"] == pytest.approx(121243.0, rel=1e-15)
    assert v["QML_OriginUncertainty.horUnc"] == -1  # NonLinLoc's unknown
    assert v["QML_OriginUncertainty.maxHorUnc"] == pytest.approx(329.268)
    assert v["SEARCH.scatter_volume"] == pytest.approx(2.027179e8)
    # an oct-tree's Pmax is a likelihood, as written; a grid search's a
    # density per km^3 in the file, per m^3 here
    assert v["QUALITY.Pmax"] == 8.96637e107
    grid = re.sub(r"(?m)^SEARCH OCTREE.*$", "SEARCH GRID nPts 9261", HYP)
    (g,) = nll.io.read_hyp(text=grid)
    assert g["values"]["QUALITY.Pmax"] == pytest.approx(8.96637e98, rel=1e-15)
    assert g["values"]["HYPOCENTER.x"] == v["HYPOCENTER.x"]
    assert h["text"]["PUBLIC_ID"] == "1"
    assert h["origin_time"] == pytest.approx(1714564853.574124, abs=1e-6)
    ph = h["phases"]
    assert list(ph["station"][:2]) == ["XX_S012_--", "XX_S012_--"]
    assert list(ph["phase"][:2]) == ["P", "S"]
    assert ph["station"].dtype == ph["phase"].dtype == "str"
    assert ph["first_motion"][0] == "U"
    np.testing.assert_allclose(ph["residual"][:2], [0.0002, -0.0093])
    np.testing.assert_allclose(ph["takeoff_angle"][:2], [155.6, 155.6])
    np.testing.assert_allclose(ph["distance"][:2], [5950.0, 5950.0])
    np.testing.assert_allclose(ph["station_x"][:2], [2758.7, 2758.7])
    assert ph["ray_quality"].dtype == np.int64 and ph["ray_quality"][0] == 9
    assert ph["time"][0] == pytest.approx(1714564856.2287, abs=1e-6)
    # multi-event text
    two = nll.io.read_hyp(text=HYP + HYP)
    assert len(two) == 2
    for event in two:
        assert event["phases"].keys() == ph.keys()
        for key, column in event["phases"].items():
            assert list(column) == list(ph[key]), key
    # events of 0, 2, 0, 0, 1 and 0 phases, each with its own
    head, rest = HYP.split("PHASE ID", 1)
    title, *rows = rest.split("END_PHASE", 1)[0].splitlines()
    tail = rest.split("END_PHASE", 1)[1]

    def block(rows):
        return "\n".join([f"{head}PHASE ID{title}", *rows, f"END_PHASE{tail}"])

    parts = ([], rows[:2], [], [], rows[2:3], [])
    several = nll.io.read_hyp(text="".join(block(r) for r in parts))
    at = 0
    for event, part in zip(several, parts, strict=True):
        assert event["phases"].keys() == ph.keys()
        for key, column in event["phases"].items():
            assert list(column) == list(ph[key][at : at + len(part)]), key
        at += len(part)
    bad = [rows[0], rows[1].replace(" 9 ", " 11 ")]
    assert bad[1] != rows[1]
    with pytest.raises(ValueError, match="event 1, phase 1: the ray quality"):
        nll.io.read_hyp(text=block([]) + block(bad))
    for bad in (
        HYP.replace("END_NLLOC", ""),
        HYP + HYP.split("\n", 1)[0],
        "NLLOC x\nNLLOC y\nEND_NLLOC\n",
    ):
        with pytest.raises(ValueError):
            nll.io.read_hyp(text=bad)
    assert nll.io.read_hyp(text="") == []


def test_hyp_with_a_global_transform_is_refused():
    """A GLOBAL transform's x and y are degrees: read as km they would be
    scaled by 1000, so the file is refused, naming the transform."""
    line = next(t for t in HYP.splitlines() if t.startswith("TRANSFORM"))
    text = HYP.replace(line, "TRANSFORM  GLOBAL")
    with pytest.raises(ValueError, match="TRANSFORM GLOBAL"):
        nll.io.read_hyp(text=text)
    # the second of two events
    with pytest.raises(ValueError, match="TRANSFORM GLOBAL"):
        nll.io.read_hyp(text=HYP + text)
    # after another transform in the same block
    for both in (f"{line}\nTRANSFORM  GLOBAL", f"TRANSFORM  GLOBAL\n{line}"):
        with pytest.raises(ValueError, match="TRANSFORM GLOBAL"):
            nll.io.read_hyp(text=HYP.replace(line, both))


def test_hyp_maximum_likelihood_and_sed_lines_in_metres():
    """The MAXIMUM_LIKELIHOOD depth and the SED_Origin errors, which
    NonLinLoc writes in km, are read in m like every other length
    (docs/about/conventions.qmd, Units); -1 stays NonLinLoc's unknown."""
    lines = (
        "MAXIMUM_LIKELIHOOD  MaxLikeLat 39.96 Long -119.93 Depth 13.758398 OT 53.57\n"
        "SED_Origin  errx 0.2  erry 0.198  errz -1  diffMaxLikeExpect 0.02"
        "  quality A\n"
    )
    (h,) = nll.io.read_hyp(text=HYP.replace("TRANSFORM", lines + "TRANSFORM", 1))
    v = h["values"]
    assert v["MAXIMUM_LIKELIHOOD.Depth"] == pytest.approx(13758.398, rel=1e-15)
    assert v["SED_Origin.errx"] == pytest.approx(200.0, rel=1e-15)
    assert v["SED_Origin.erry"] == pytest.approx(198.0, rel=1e-15)
    assert v["SED_Origin.errz"] == -1
    assert v["SED_Origin.diffMaxLikeExpect"] == pytest.approx(20.0, rel=1e-15)


def test_obs():
    obs = nll.io.read_obs(text=OBS)
    assert obs["public_id"] == ["1"] and list(obs["offsets"]) == [0, 8]
    for key in ("station", "instrument", "component", "onset", "phase"):
        assert obs[key].dtype == "str", key
    assert obs["first_motion"].dtype == obs["error_type"].dtype == "str"
    assert obs["station"][0] == "XX_S000_--" and list(obs["phase"][:2]) == ["P", "S"]
    assert (
        obs["instrument"][0] == "?"
        and obs["component"][1] == "HHE"
        and obs["onset"][0] == "i"
    )
    assert obs["error_type"][0] == "GAU"
    np.testing.assert_allclose(obs["error"], 0.02)
    assert obs["time"][0] == pytest.approx(1714564861.0764, abs=1e-6)
    assert obs["time"].dtype == np.float64 and obs["offsets"].dtype == np.int64
    assert np.isnan(obs["amplitude"]).all() or (obs["amplitude"] == -1).all()
    # quality classes map to errors; negative GAU errors take the class 0
    # error for P phases (as LOCPHASEID decides) and class 1 otherwise
    text = (
        "STA ? ? ? Pg ? 20240101 0000 1.0 GAU -1 -1 -1 -1\n"
        "STA ? ? ? Px ? 20240101 0000 1.0 QUAL 2 -1 -1 -1\n"
    )
    alt = nll.io.read_obs(
        text=text, qual2err=[0.1, 0.5, 0.7], phase_ids=[("P", ["Pg", "Pn"])]
    )
    assert list(alt["phase"]) == ["Pg", "Px"] and list(alt["error"]) == [0.1, 0.7]
    alt = nll.io.read_obs(
        text=text, qual2err=[0.1, 0.5, 0.7], phase_ids=[("P", ["Pn"])]
    )
    assert list(alt["error"]) == [0.5, 0.7]
    two = nll.io.read_obs(text=OBS + "\n" + OBS)
    assert list(two["offsets"]) == [0, 8, 16] and two["public_id"] == ["1", "1"]
    # lines that are not phase lines are skipped, as by the original
    none = nll.io.read_obs(text="STA ? ? ? P ? 2024 0000 x GAU 0.1 -1 -1 -1\n")
    assert len(none["station"]) == 0 and none["station"].dtype == "str"
    # classes beyond the table take its last error, as in the original
    assert (
        nll.io.read_obs(
            text="STA ? ? ? P ? 20240101 0000 1.0 QUAL 7 -1 -1 -1\n",
            qual2err=[0.1, 0.3],
        )["error"][0]
        == 0.3
    )
    with pytest.raises(ValueError, match="LOCQUAL2ERR"):
        nll.io.read_obs(
            text="STA ? ? ? P ? 20240101 0000 1.0 QUAL 7 -1 -1 -1\n", qual2err=[]
        )


def test_control():
    statements = nll.io.read_control(text=CONTROL)
    d = dict(statements)
    assert d["CONTROL"] == {"message_flag": 1, "random_seed": 54321}
    assert d["LOCGRID"]["save"] == "SAVE"
    assert (
        nll.io.read_control(text=written(nll.io.write_control, statements))
        == statements
    )
    assert set(nll.io.CONTROL_FIELDS) >= {
        "LAYER",
        "LOCSEARCH",
        "GTSRCE",
        "TRANS",
        "LOCMETH",
    }
    layer = next(f for k, f in nll.io.read_control(text=CONTROL) if k == "LAYER")
    assert (layer["depth"], layer["vp"]) == (-1.0, 5.0)
    # comments and unknown statements
    parsed = nll.io.read_control(text="# c\nFOO bar baz\n\nLOCGAU 0.1 0.0\n")
    assert parsed[0] == ("FOO", {"text": "bar baz"})
    with pytest.raises(ValueError):
        nll.io.read_control(text="LOCGAU x 0.0\n")
    with pytest.raises(ValueError):
        written(nll.io.write_control, [("LOCGAU", {"nonsense": 1})])


def test_control_trailing_comments():
    """A word starting with ``#`` ends a statement's values, as NLLoc reads
    them (NonLinLoc's own sample control file has such comments); free text
    keeps it, and other extra values are refused."""
    text = (
        "VGGRID  2 401 106  0.0 0.0 -5.0  1.0 1.0 1.0  SLOW_LEN # 400 km\n"
        "GTFILES  ./model/layer  ./time/layer P\t  # P travel times\n"
        "LOCCOM a comment # kept\n"
    )
    d = dict(nll.io.read_control(text=text))
    assert d["VGGRID"]["grid_type"] == "SLOW_LEN"
    assert d["GTFILES"] == {
        "model_root": "./model/layer",
        "time_root": "./time/layer",
        "wave": "P",
    }
    assert d["LOCCOM"] == {"text": "a comment # kept"}
    with pytest.raises(ValueError, match=r"too many values.*#"):
        nll.io.read_control(text="LOCGAU 0.2 0.0 extra\n")


def test_control_includes(tmp_path, monkeypatch):
    """``INCLUDE`` reads a file's statements in its place, relative to
    ``root`` (by default the current directory, NLLoc's working directory,
    for a file); text with a relative include needs ``root``; a missing
    file raises ``FileNotFoundError``."""
    (tmp_path / "obs").mkdir()
    (tmp_path / "run").mkdir()
    (tmp_path / "obs" / "sta.txt").write_text(
        "#GTSRCE  label  type  lat  lon  z_srce  elev\n"
        "GTSRCE  NP_8040_D0  LATLON  61.21349  -149.89328  0  0.028\n"
        "GTSRCE  AK_RC01_--  LATLON  61.088902  -149.738998  0  0.39\n"
    )
    text = (
        "TRANS LAMBERT Clarke-1880 61.0 -150.0 60.0 62.0 0.0\n"
        "INCLUDE obs/sta.txt\t\t# stations\n"
        "GTSRCE  AT_PMR_--  LATLON  61.592201  -149.130798  0  0.1\n"
    )
    control = tmp_path / "run" / "nll.in"
    control.write_text(text)

    def stations(*args, **kw):
        statements = nll.io.read_control(*args, **kw)
        return [f["label"] for k, f in statements if k == "GTSRCE"]

    labels = ["NP_8040_D0", "AK_RC01_--", "AT_PMR_--"]
    assert stations(control, root=tmp_path) == labels
    assert stations(text=text, root=str(tmp_path)) == labels
    keywords = [k for k, _ in nll.io.read_control(text=text, root=tmp_path)]
    assert keywords == ["TRANS", "GTSRCE", "GTSRCE", "GTSRCE"]
    monkeypatch.chdir(tmp_path)
    assert stations(control) == labels
    absolute = text.replace("obs/sta.txt", str(tmp_path / "obs" / "sta.txt"))
    assert stations(text=absolute) == labels
    with pytest.raises(ValueError, match=r"INCLUDE obs/sta\.txt: a relative path"):
        nll.io.read_control(text=text)
    with pytest.raises(FileNotFoundError, match=r"gone\.txt"):
        nll.io.read_control(text="INCLUDE gone.txt\n", root=tmp_path)
    monkeypatch.chdir(tmp_path / "run")
    with pytest.raises(FileNotFoundError, match=r"sta\.txt"):
        nll.io.read_control(control)
    with pytest.raises(TypeError, match="root"):
        nll.io.read_control(control, root=1)


#: What a run reads: the stations of the synthetic data at its projection's
#: centre and around it, in a control file and an observation file.
RUN = """\
CONTROL 1 54321
TRANS AZIMUTHAL_EQUIDIST WGS-84 40.0 -120.0 0.0
{stations}
LOCFILES obs/*.obs NLLOC_OBS ./time/layer ./loc/seis
LOCSEARCH OCT 6 6 3 0.05 2000 200 0 1
LOCGRID 21 21 13 -10.0 -10.0 -1.0 1.0 1.0 1.0 PROB_DENSITY SAVE
LOCMETH EDT_OT_WT 9999.0 4 -1 -1 -1 -1 -1.0 1
LOCGAU 0.1 0.0
LOCGAU2 0.02 0.05 2.0
LOCPHASEID P P p Pn Pg
LOCPHASEID S S s Sn Sg
"""


@pytest.fixture
def project(tmp_path):
    """A NonLinLoc project of two events: its directory, the grids and the
    events' places."""
    grids = small_grids()
    truth = [(2000.0, -1500.0, 6000.0), (-3000.0, 1000.0, 4000.0)]
    picks = pick_arrays(grids, truth, [1.7e9, 1.7e9 + 100.0])
    lines = [
        f"GTSRCE XX_{s.station}_-- LATLON {s.latitude:.7f} {s.longitude:.7f} 0 "
        f"{s.elevation / 1000}"
        for s in stations().itertuples()
    ]
    (tmp_path / "obs").mkdir()
    (tmp_path / "nll.in").write_text(RUN.format(stations="\n".join(lines)))
    (tmp_path / "obs" / "a.obs").write_text(
        _nll.format_obs(**picks, public_id=["one", None])
    )
    return tmp_path, grids, truth


def change(path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def test_read_inputs_are_those_of_locate(project):
    folder, grids, truth = project
    options = nll.io.read_inputs(folder / "nll.in", root=folder)
    catalog, sta = (options.pop(k) for k in ("catalog", "stations"))
    assert list(catalog.events["event_id"]) == ["one", "2"]
    assert len(catalog.picks) == 32 and set(catalog.picks["network"]) == {"XX"}
    assert set(options) == {
        "vp_vs_ratio",
        "model_uncertainty",
        "min_picks",
        "delays",
        "settings",
    }
    # the file's km in m, and its own settings beside the defaults
    settings = options["settings"]
    assert set(settings) == set(_nll.DEFAULTS) - {
        "min_picks",
        "model_uncertainty",
        "vp_vs_ratio",
        "sigma_time",  # (for GAU_ANALYTIC)
        "search_spacing",  # (the search_grid has its own)
    }
    assert settings["search_grid"] == (
        (21, 21, 13),
        (-10000.0, -10000.0, -1000.0),
        (1000.0,) * 3,
    )
    assert (settings["min_node_size"], settings["seed"]) == (50.0, 54321)
    assert options["model_uncertainty"] == (0.02, 0.05, 2.0)
    assert (options["vp_vs_ratio"], options["min_picks"]) == (None, 4)
    # the stations as given
    want = stations()
    np.testing.assert_allclose(sta["latitude"], want["latitude"], atol=1e-6)
    np.testing.assert_allclose(sta["longitude"], want["longitude"], atol=1e-6)
    np.testing.assert_allclose(sta["elevation"], want["elevation"], atol=1e-6)
    for model in ({"grids": grids}, {"velocity_model": MODEL}):
        out = nll.locate(catalog, sta, **model, **options)
        o = out.origins[out.origins["preferred"]]
        x, y = PROJECTION.to_xy(o["latitude"], o["longitude"])
        got = np.column_stack([x, y, o["depth"]])
        np.testing.assert_allclose(got, truth, atol=200.0)


def test_read_inputs_of_other_statements(project):
    """A Vp/Vs ratio, one model error, delays, labels that are station codes."""
    folder, _, _ = project
    control = folder / "nll.in"
    change(control, "4 -1 -1 -1 -1 -1.0 1", "4 -1 -1 1.7 -1 -1.0 1")
    change(control, "LOCGAU2 0.02 0.05 2.0\n", "LOCDELAY XX_S01_-- P 9 0.2\n")
    change(control, "GTSRCE XX_S02_--", "GTSRCE S02")
    options = nll.io.read_inputs(control, root=folder)
    _, sta = (options.pop(k) for k in ("catalog", "stations"))
    assert options["vp_vs_ratio"] == 1.7
    assert options["model_uncertainty"] == (0.0, 0.1, 0.1)
    assert "sigma_time" not in options["settings"]
    assert options["delays"] == [("XX.S01", "P", 0.2)]
    assert tuple(sta.loc[2, ["network", "station", "location"]]) == ("", "S02", "")
    # GAU_ANALYTIC has the error of LOCGAU alone; a station has one delay for all
    # its locations, and a label that is no station's has none
    change(control, "EDT_OT_WT", "GAU_ANALYTIC")
    with control.open("a") as file:
        file.write("LOCGAU2 0.02 0.05 2.0\nLOCDELAY S02 P 9 0.1\n")
        file.write("LOCDELAY XX_S01_00 P 9 0.5\n")
    options = nll.io.read_inputs(control, root=folder)
    del options["catalog"], options["stations"]
    assert options["settings"]["sigma_time"] == 0.1
    assert "model_uncertainty" not in options
    assert options["delays"] == [("XX.S01", "P", 0.2), ("S02", "P", 0.1)]
    given = control.read_text()
    source = "GTSRCE XX_S01_10 LATLON 40.1 -120.0 0 0\n"
    for more in (source, source + "LOCDELAY XX_S01_10 P 9 0.3\n"):
        control.write_text(given + more)
        with pytest.raises(ValueError, match=r"LOCDELAY: the locations of XX\.S01"):
            nll.io.read_inputs(control, root=folder)
    control.write_text(given + source + "LOCDELAY XX_S01_10 P 9 0.2\n")
    options = nll.io.read_inputs(control, root=folder)
    del options["catalog"], options["stations"]
    assert options["delays"] == [("XX.S01", "P", 0.2), ("S02", "P", 0.1)]
    # one for the picks named Pg alone, which locate does not have
    control.write_text(given + "LOCDELAY S02 Pg 9 0\n")
    with pytest.raises(ValueError, match=r"LOCDELAY: the phase of S02 .* not Pg"):
        nll.io.read_inputs(control, root=folder)


@pytest.mark.parametrize(
    "line",
    [
        "LOCINCLUDE XX P",
        "LOCSTAWT 1 5.0",
        "LOCELEVCORR 1 5.8 3.2",
        "LOCALIAS A B 0 0 0 0 0 0",
        "LOCSRCE A XYZ",
    ],
)
def test_read_inputs_refuse_what_would_change_the_locations(project, line):
    folder, _, _ = project
    text = (folder / "nll.in").read_text()
    # (the output and magnitudes don't)
    fine = text + "LOCPHSTAT 9999.0 -1 9999.0 1.0 1.0\nLOCMAG ML_HB 1 1 0\n"
    fine += "LOCSTAWT 0 5\nLOCELEVCORR 0 5.8 3.2\n"  # (off)
    nll.io.read_inputs(fine.encode(), root=folder)
    again = next(row for row in text.splitlines() if row.startswith("LOCGRID"))
    with pytest.raises(ValueError, match="LOCGRID: there are several"):
        nll.io.read_inputs(f"{text}\n{again}\n".encode(), root=folder)
    with pytest.raises(ValueError, match=f"{line.split()[0]}: seis has none"):
        nll.io.read_inputs((text + line + "\n").encode(), root=folder)


def test_read_inputs_reject_the_picks_that_nlloc_leaves_out(project):
    folder, _, _ = project
    obs = nll.io.read_obs(folder / "obs" / "a.obs")
    phase, kind = list(obs["phase"]), ["GAU"] * 32
    error, weight = obs["error"].copy(), obs["weight"].copy()
    phase[0], phase[1], kind[2], error[3], weight[4] = "*P", "$P", "BOX", 9999.0, 0.0
    obs |= dict(phase=phase, error_type=kind, error=error, weight=weight)
    obs["first_motion"] = ["U", "D"] + ["?"] * 30
    obs["onset"] = ["i", "e"] + ["?"] * 30
    obs["component"] = ["HHZ"] * 32
    (folder / "obs" / "a.obs").write_text(_nll.format_obs(**obs))
    with (folder / "nll.in").open("a") as file:
        file.write("LOCEXCLUDE XX_S07_-- S\nLOCEXCLUDE XX_S06 *\n")
    picks = nll.io.read_inputs(folder / "nll.in", root=folder)["catalog"].picks
    out = (picks["evaluation_status"] == "rejected").to_numpy()
    code, s = picks["station"].to_numpy(), (picks["phase_hint"] == "S").to_numpy()
    assert set(picks["phase_hint"]) == {"P", "S"}
    want = (code == "S06") | ((code == "S07") & s)
    want[:5] = True
    np.testing.assert_array_equal(out, want)
    assert list(picks["polarity"][:3]) == ["positive", "negative", ""]
    assert list(picks["onset"][:3]) == ["impulsive", "emergent", ""]
    assert set(picks["channel"]) == {"HHZ"}


@pytest.mark.parametrize(
    "column, value, match",
    [
        ("weight", 0.5, "a weight between 0 and 1"),
        ("error", 0.0, "an error of 0 s"),
        ("instrument", "*BHZ", "no absolute time"),
    ],
)
def test_read_inputs_refuse_what_a_catalog_cannot_hold(project, column, value, match):
    folder, _, _ = project
    obs = nll.io.read_obs(folder / "obs" / "a.obs")
    values = np.array(obs[column], dtype=object)
    values[3] = value
    number = column != "instrument"
    obs[column] = values.astype(np.float64) if number else values.tolist()
    (folder / "obs" / "a.obs").write_text(_nll.format_obs(**obs))
    with pytest.raises(
        ValueError, match=f"^NLLOC_OBS: the P pick of XX_S03_-- .*{match}"
    ):
        nll.io.read_inputs(folder / "nll.in", root=folder)


def test_read_inputs_refuse_a_file_without_what_a_location_needs(project):
    folder, _, _ = project
    text = (folder / "nll.in").read_text()
    for old, new, match in [
        ("TRANS AZIMUTHAL_EQUIDIST WGS-84 40.0 -120.0 0.0", "TRANS NONE", "TRANS: "),
        ("NLLOC_OBS", "HYPO71", "LOCFILES: seis reads NLLOC_OBS, not HYPO71"),
        ("LOCSEARCH OCT 6 6 3 0.05 2000 200 0 1", "LOCSEARCH GRID 100", "oct-tree"),
        ("LOCSEARCH", "#", "LOCSEARCH"),
        ("LOCGRID", "#", "LOCGRID"),
        ("GTSRCE", "#", "GTSRCE: the file has no stations"),
        ("LOCFILES", "#", "LOCFILES"),
    ]:
        assert old in text
        with pytest.raises(ValueError, match=match):
            nll.io.read_inputs(text.replace(old, new).encode(), root=folder)
    with pytest.raises(FileNotFoundError, match=r"LOCFILES: no file .*gone"):
        nll.io.read_inputs(text.replace("obs/*", "gone").encode(), root=folder)


def test_a_catalog_comes_back_from_the_files(project):
    """`write_obs()` writes the picks that `locate()` uses; the original's 0.1 ms
    and three digits are what they lose."""
    folder, _, _ = project
    ds = make_synthetic(n_events=2, seed=3)
    tables = to_tables(ds.catalog)
    picks = tables.picks.assign(
        phase_hint=tables.picks["phase_hint"].replace("P", "Pg"),
        polarity=np.resize(["positive", "negative", ""], len(tables.picks)),
        onset=np.resize(["impulsive", "emergent", ""], len(tables.picks)),
    )
    picks.loc[3, "uncertainty"] = np.nan  # (gets locate's)
    picks.loc[5, "evaluation_status"] = "rejected"  # (is not written)
    path = folder / "obs" / "a.obs"
    nll.io.write_obs(tables.replace(picks=picks), ds.inventory, path)
    back = nll.io.read_inputs(folder / "nll.in", root=folder)["catalog"]
    assert list(back.events["event_id"]) == list(tables.events["event_id"])
    want = picks.drop(index=5).fillna({"uncertainty": 0.05})
    shared = ["event_id", "network", "station", "location", "channel"]
    shared += ["phase_hint", "polarity", "onset"]
    for name in shared:
        assert list(back.picks[name]) == list(want[name]), name
    late = back.picks["time"].to_numpy() - want["time"].to_numpy()
    assert np.abs(late).max() <= np.timedelta64(50001, "ns")
    np.testing.assert_allclose(
        back.picks["uncertainty"], want["uncertainty"], rtol=5e-3
    )
    alone = sio.read_events(path).picks[[*shared, "time"]]  # without the project
    pd.testing.assert_frame_equal(alone, back.picks[[*shared, "time"]])


def test_text_columns_are_moved():
    """The bindings' text columns are Arrow arrays built by Rust, which the
    readers wrap as pandas ``str`` without a copy."""
    assert_strings_moved(_nll.parse_obs, OBS)
    assert_strings_moved(lambda: _nll.parse_hyp(HYP)[1])


def test_obs_text_round_trip():
    """The text of the columns of ``read_obs`` reads back to them, to the
    format's precision, and columns left out take the format's null values."""
    obs = nll.io.read_obs(text=OBS + "\n" + OBS.replace("PUBLIC_ID 1", "PUBLIC_ID x2"))
    text = _nll.format_obs(**obs)
    back = nll.io.read_obs(text=text)
    assert back.keys() == obs.keys()
    for key, value in obs.items():
        if isinstance(value, np.ndarray) and value.dtype == np.float64:
            # times to the 0.1 ms written, the rest to 3 significant digits
            tol = dict(rtol=0, atol=TIME_TOL) if key == "time" else dict(rtol=5e-3)
            np.testing.assert_allclose(back[key], value, **tol)
        else:
            assert list(back[key]) == list(value), key
    assert back["public_id"] == ["1", "x2"]
    assert _nll.format_obs(**back) == text
    # only the needed columns
    picks = pick_arrays(small_grids(), [(2000.0, -1500.0, 6000.0)], [1.7e9])
    c = nll.io.read_obs(text=_nll.format_obs(**picks))
    assert list(c["station"]) == picks["station"]
    assert list(c["phase"]) == picks["phase"]
    np.testing.assert_allclose(c["time"], picks["time"], rtol=0, atol=TIME_TOL)
    assert {*c["instrument"], *c["onset"]} == {"?"}
    assert set(c["error_type"]) == {"GAU"}
    assert np.all(c["weight"] == 1) and np.all(c["amplitude"] == -1)
    assert c["public_id"] == [None]


def test_text_inputs_of_every_kind():
    """Text columns go in as pandas ``str`` arrays and Series, pyarrow
    arrays, numpy ``U`` arrays or lists, with the same result; a missing
    value, a number and a single ``str`` are refused by name."""
    obs = nll.io.read_obs(text=OBS)
    names = [k for k, v in obs.items() if getattr(v, "dtype", None) == "str"]
    assert len(names) == 7
    expected = _nll.format_obs(**obs)
    kinds = {
        "Series": pd.Series,
        "pyarrow": lambda a: pa.array(list(a), pa.string()),
        "numpy": lambda a: np.array(list(a)),
        "list": list,
    }
    for kind, make in kinds.items():
        columns = {k: make(obs[k]) for k in names}
        assert _nll.format_obs(**{**obs, **columns}) == expected, kind
    n = len(obs["station"])
    for name in names:
        for bad in ([None] * n, pa.array([None] * n, pa.string()), [1] * n, "P"):
            with pytest.raises(ValueError, match=f"^{name}: must"):
                _nll.format_obs(**{**obs, name: bad})


def test_what_the_observation_format_cannot_hold(tmp_path):
    picks = pick_arrays(small_grids(), [(2000.0, -1500.0, 6000.0)], [1.7e9])
    n = len(picks["station"])
    for change, match in [
        ({"phase": picks["phase"][:-1]}, "phase has"),
        ({"weight": np.ones(n + 1)}, "weight has"),
        ({"offsets": np.array([0, 3])}, "offsets"),
        ({"offsets": np.array([0, 0, n])}, "event 0 has no arrivals"),
        ({"station": ["A B"] * n}, "station of arrival 0"),
        ({"station": ["PUBLIC_ID"] * n}, "reads as a directive"),
        ({"phase": ["é"] * n}, "not printable ASCII"),
        ({"amplitude": np.full(n, np.finfo(float).max)}, "too large for the format"),
        ({"instrument": [""] * n}, "instrument of arrival 0"),
        ({"time": np.full(n, np.nan)}, "not finite"),
        ({"error": np.full(n, np.inf)}, "not finite"),
        ({"error": np.full(n, -0.1)}, "negative GAU error"),
        ({"time": np.full(n, 3e11)}, "outside the format"),
        ({"public_id": ["a", "b"]}, "public_id has 2 elements"),
        ({"public_id": ["a b"]}, "public id of event 0"),
    ]:
        with pytest.raises(ValueError, match=match):
            _nll.format_obs(**{**picks, **change})
    # nothing is written of what cannot be
    ds = make_synthetic(n_events=1, seed=3)
    bad = to_tables(ds.catalog)
    bad = to_tables({"picks": bad.picks.assign(event_id="an event")})
    with pytest.raises(ValueError, match="public id of event 0"):
        nll.io.write_obs(bad, ds.inventory, tmp_path / "x.obs")
    assert not (tmp_path / "x.obs").exists()


def test_the_picks_of_an_event_are_limited_not_those_of_the_file():
    """Up to 2000 picks an event, in a file of any size."""
    limit = 2000

    def columns(offsets):
        n = offsets[-1]
        return dict(
            station=["STA"] * n,
            phase=["P"] * n,
            time=1.7e9 + np.arange(n) / 100,
            error=np.full(n, 0.1),
            offsets=np.array(offsets),
        )

    picks = columns([0, limit, limit + 3, 2 * limit + 3])
    back = nll.io.read_obs(text=_nll.format_obs(**picks))
    np.testing.assert_array_equal(back["offsets"], picks["offsets"])
    np.testing.assert_allclose(back["time"], picks["time"], rtol=0, atol=TIME_TOL)
    message = f"picks of event 1: must be at most {limit}, got {limit + 1}"
    with pytest.raises(ValueError, match=message):
        _nll.format_obs(**columns([0, 1, limit + 2]))


def test_scatter(tmp_path):
    rng = np.random.default_rng(0)
    # x, y, z in m, written as float32 km
    samples = rng.normal(size=(50, 4)).astype(np.float32).astype(np.float64)
    samples[:, :3] *= 1000
    nll.io.write_scatter(samples, tmp_path / "a.scat")
    p, back = nll.io.read_scatter(tmp_path / "a.scat")
    np.testing.assert_allclose(back, samples, rtol=1e-7)
    assert p == pytest.approx(samples[:, 3].max())
    nll.io.write_scatter(np.zeros((0, 4)), tmp_path / "b.scat")
    assert nll.io.read_scatter(tmp_path / "b.scat")[1].shape == (0, 4)
    with pytest.raises(ValueError):
        nll.io.write_scatter(np.zeros((3, 3)), tmp_path / "c.scat", prob_max=1.0)
    (tmp_path / "d.scat").write_bytes(b"\x05\0\0\0" + b"\0" * 12)
    with pytest.raises(ValueError):
        nll.io.read_scatter(tmp_path / "d.scat")
    # checked before the km copy: broadcast samples of any shape or count
    # take no memory, the copy would
    wide = np.broadcast_to(np.zeros(1), (2**31, 3))
    with pytest.raises(ValueError, match="4 columns"):
        _nll.format_scatter(1.0, wide)
    many = np.broadcast_to(np.zeros(1), (2**31, 4))
    with pytest.raises(ValueError, match=r"number of scatter samples: must be at most"):
        _nll.format_scatter(1.0, many)


def test_paths_and_text_are_explicit(tmp_path):
    """A str or Path is a file path; text needs text=."""
    (tmp_path / "x.hyp").write_text(HYP)
    for source in (tmp_path / "x.hyp", str(tmp_path / "x.hyp")):
        assert (
            nll.io.read_hyp(source)[0]["values"]
            == nll.io.read_hyp(text=HYP)[0]["values"]
        )
    (tmp_path / "h.hdr").write_text(HEADER)
    assert nll.io.read_grid_header(tmp_path / "h.hdr") == nll.io.read_grid_header(
        text=HEADER
    )
    funcs = (
        nll.io.read_hyp,
        nll.io.read_obs,
        nll.io.read_control,
        nll.io.read_grid_header,
    )
    for f in funcs:
        # text passed as a path is a missing file, never parsed
        with pytest.raises(FileNotFoundError):
            f(str(tmp_path / "missing"))
        with pytest.raises(FileNotFoundError):
            f("LOCGAU 0.1 0.0")
        with pytest.raises(ValueError, match="give a file"):
            f()
        with pytest.raises(ValueError, match="not both"):
            f(tmp_path / "x.hyp", text="")
        with pytest.raises(TypeError, match="text: must be a str"):
            f(text=b"")
        with pytest.raises(TypeError, match="a source is a path"):
            f(3)


# ------------------------------------------------------------- fuzzing


@st.composite
def perturbed(draw, text: str):
    return build_perturbed(Draws(draw=draw), text)


def build_perturbed(d: Draws, text: str):
    """``text`` unchanged, or with one token replaced, one line dropped,
    duplicated or cut, or the text cut."""
    lines = text.splitlines()
    kind = d.choice([None, None, "token", "drop", "duplicate", "cut_line", "cut"])
    if kind is None:
        return kind, text
    i = d.integer(0, len(lines) - 1)
    if kind == "token":
        tokens = lines[i].split()
        if tokens:
            j = d.integer(0, len(tokens) - 1)
            source = d.choice(["junk", "text", "integer", "float"])
            if source == "junk":
                tokens[j] = d.choice(JUNK)
            elif source == "text":
                tokens[j] = d.text(6)
            elif source == "integer":
                tokens[j] = str(d.integer(-5, 300))
            else:
                tokens[j] = repr(d.real(-200, 200))
        lines[i] = " ".join(tokens)
    elif kind == "drop":
        del lines[i]
    elif kind == "duplicate":
        lines.insert(i, lines[i])
    elif kind == "cut_line":
        lines[i] = lines[i][: d.integer(0, len(lines[i]))]
    else:
        return kind, text[: d.integer(0, len(text))]
    return kind, "\n".join(lines) + "\n"


def attempt(outcomes: Counter, name, fn, text):
    try:
        out = fn(text)
    except ValueError:
        outcomes[name + " error"] += 1
        return None
    outcomes[name + " ok"] += 1
    return out


#: The robustness properties (ValueError or success, never a crash) are
#: hypothesis fuzz tests; the success-path statistics use a seeded sample.
FUZZ = settings(
    max_examples=300,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


def check_hyp(case, outcomes: Counter) -> None:
    kind, text = case
    out = attempt(outcomes, "hyp", lambda t: nll.io.read_hyp(text=t), text)
    if kind is None:
        assert out is not None and len(out) == 1
    if out:
        for event in out:
            n = len(event["phases"]["station"])
            assert all(len(v) == n for v in event["phases"].values())


def check_obs(case, with_options: bool, outcomes: Counter) -> None:
    kind, text = case
    kw = (
        dict(qual2err=[0.1, 0.5, 1.0], phase_ids=[("P", ["P", "Pg"])])
        if with_options
        else {}
    )
    out = attempt(outcomes, "obs", lambda t: nll.io.read_obs(text=t, **kw), text)
    if kind is None:
        assert out is not None
    if out:
        n = len(out["station"])
        assert out["offsets"][-1] == n and np.all(np.diff(out["offsets"]) >= 0)
        assert len(out["offsets"]) == len(out["public_id"]) + 1
        # what parses is written back (or refused) and reads back the same
        again = attempt(outcomes, "write obs", lambda o: _nll.format_obs(**o), out)
        if again is not None:
            back = nll.io.read_obs(text=again)
            assert list(back["station"]) == list(out["station"])
            np.testing.assert_array_equal(back["offsets"], out["offsets"])
            assert back["public_id"] == out["public_id"]


def check_write_obs(d: Draws, outcomes: Counter) -> None:
    """Valid pick columns, a third of them with one defect (a column of
    another length, NaN, an infinity, a time outside the years 0-9999,
    empty or spaced text, an empty event or bad offsets): ``ValueError``,
    or text that reads back to the same picks."""
    n = d.integer(1, 6)
    cols = dict(
        station=[d.choice(["STA_1", "X_Y_--", "?"]) for _ in range(n)],
        phase=[d.choice(["P", "S", "Pg", "*P"]) for _ in range(n)],
        time=np.array([d.real(-1e9, 4e9) for _ in range(n)]),
        error=np.array([d.real(0.0, 2.0) for _ in range(n)]),
        offsets=np.array([0, n], dtype=np.int64),
    )
    if d.integer(0, 2) == 0:
        defect = d.choice(["length", "number", "text", "offsets"])
        i = d.integer(0, n - 1)
        if defect == "length":
            key = d.choice(["station", "phase", "time", "error"])
            cols[key] = cols[key][:-1]
        elif defect == "number":
            key = d.choice(["time", "error"])
            cols[key][i] = d.choice([np.nan, np.inf, -np.inf, 3e11, -1e12])
        elif defect == "text":
            key = d.choice(["station", "phase"])
            cols[key][i] = d.choice(["", "a b", "x\ty"])
        else:
            cols["offsets"] = np.array(
                d.choice([[0, 0, n], [0, n + 1], [1, n], [0, n, n - 1]]), dtype=np.int64
            )
    out = attempt(outcomes, "write obs columns", lambda c: _nll.format_obs(**c), cols)
    if out is not None:
        back = nll.io.read_obs(text=out)
        assert list(back["station"]) == cols["station"]
        assert list(back["phase"]) == cols["phase"]
        np.testing.assert_array_equal(back["offsets"], cols["offsets"])
        np.testing.assert_allclose(back["time"], cols["time"], rtol=0, atol=TIME_TOL)


def check_control(case, outcomes: Counter) -> None:
    kind, text = case
    out = attempt(outcomes, "control", lambda t: nll.io.read_control(text=t), text)
    if kind is None:
        assert out is not None
    if out is not None:
        # what parses formats back to the same statements
        assert nll.io.read_control(text=written(nll.io.write_control, out)) == out
        attempt(
            outcomes,
            "control inputs",
            _nll.control_inputs,
            text,
        )


def check_header(case, outcomes: Counter) -> None:
    kind, text = case
    out = attempt(outcomes, "header", lambda t: nll.io.read_grid_header(text=t), text)
    if kind is None:
        assert out is not None
    if out is not None:
        # numbers are written in km with 6 decimals (as by the original):
        # the text is a fixed point after one round, and the origin (m)
        # moves by at most half the last decimal, 5e-7 km = 5e-4 m
        again = fmt_header(out)
        back = nll.io.read_grid_header(text=again)
        assert fmt_header(back) == again
        assert back["shape"] == out["shape"] and back["source"] is not None
        np.testing.assert_allclose(back["origin"], out["origin"], atol=5.001e-4)


def check_scatter(junk: bytes, n: int, perturb, outcomes: Counter) -> None:
    samples = np.arange(4 * max(n, 0), dtype=np.float64).reshape(-1, 4)
    data = bytearray(_nll.format_scatter(1.0, samples))
    if perturb == "count":
        data[0:4] = int(n * 7 - 3).to_bytes(4, "little", signed=True)
    elif perturb == "nan" and n > 0:
        data[16:20] = np.float32(np.nan).tobytes()
    data += junk if perturb else b""
    out = attempt(outcomes, "scatter", _nll.parse_scatter, bytes(data))
    if perturb is None:
        assert out is not None and out[1].shape == (max(n, 0), 4)


SCATTER_PERTURBATIONS = [None, "nan", "count"]


@FUZZ
@given(perturbed(HYP))
def test_fuzz_hyp(case):
    check_hyp(case, Counter())


@FUZZ
@given(perturbed(OBS), st.booleans())
def test_fuzz_obs(case, with_options):
    check_obs(case, with_options, Counter())


@FUZZ
@given(st.data())
def test_fuzz_write_obs(data):
    check_write_obs(Draws(data.draw), Counter())


@FUZZ
@given(perturbed(CONTROL))
def test_fuzz_control(case):
    check_control(case, Counter())


@FUZZ
@given(perturbed(HEADER))
def test_fuzz_grid_header(case):
    check_header(case, Counter())


def fmt_header(h):
    return _common.format_grid_header(
        list(h["shape"]),
        list(h["origin"]),
        list(h["spacing"]),
        h["grid_type"],
        float_type=h["float_type"],
        source=h["source"],
        projection=h["projection"],
    )


@FUZZ
@given(
    st.binary(max_size=80), st.integers(-3, 6), st.sampled_from(SCATTER_PERTURBATIONS)
)
def test_fuzz_scatter(junk, n, perturb):
    check_scatter(junk, n, perturb, Counter())


def test_fuzzing_reached_the_success_path():
    """
    Over a fixed sample of 300 perturbed inputs per parser (from a seeded
    numpy generator, so the same in every run, install and test selection)
    every parser succeeds on a meaningful fraction and refuses some
    (``pytest -s`` prints the counts). Measured, of 300: hyp 228 parsed,
    obs 300 (bad phase lines are skipped, as by the original; only an
    integer in a date or hour field is refused, rare in the sample; 297
    written back, the rest holding text that is not printable ASCII),
    control 295 (control_inputs 256 of those), header 172, scatter 210, and
    218 of 300 random pick columns written by ``write_obs``.
    """
    outcomes: Counter = Counter()
    d = Draws(rng=np.random.default_rng(SAMPLE_SEED))
    for _ in range(300):
        check_hyp(build_perturbed(d, HYP), outcomes)
        check_obs(build_perturbed(d, OBS), d.boolean(), outcomes)
        check_write_obs(d, outcomes)
        check_control(build_perturbed(d, CONTROL), outcomes)
        check_header(build_perturbed(d, HEADER), outcomes)
        check_scatter(
            d.binary(80), d.integer(-3, 6), d.choice(SCATTER_PERTURBATIONS), outcomes
        )
    print(dict(outcomes))
    for name in ("hyp", "obs", "control", "header", "scatter", "write obs columns"):
        ok, bad = outcomes[name + " ok"], outcomes[name + " error"]
        assert ok + bad == 300, name
        # the 3-line grid header breaks under most single perturbations
        assert ok >= (0.2 if name == "header" else 0.5) * 300, name
        assert bad > 0 or name == "obs", name
