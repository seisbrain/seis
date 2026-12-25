"""The readers of HASH's own input files (seis.source.hash.io) on the files of
vendor/hash, checked against the original drivers' outputs."""

from __future__ import annotations

import contextlib
import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import hash as _hash

import seis.io as sio
import seis.source.hash as hash
from seis.core.geo import metres_to_degrees
from seis.source.hash import io as hio

HASH = Path(__file__).parents[2] / "vendor" / "hash"


def example_out(name: str) -> pd.DataFrame:
    """The first line of each event of a driver's output (``example*.out``,
    FORMAT 411 of hash_driver1-3): its location, counts and mechanism."""
    rows = []
    for line in (HASH / name).read_text().splitlines():
        f = line.split()
        rows.append(
            {
                "event_id": f[0],
                "time": pd.Timestamp(f"{f[1]}-{f[2]}-{f[3]} {f[4]}:{f[5]}").as_unit(
                    "ns"
                )
                + pd.to_timedelta(f"{f[6]}s"),
                "magnitude": float(f[8]),
                "latitude": float(f[10]),
                "longitude": float(f[11]),
                "depth": float(f[12]),
                "seh": float(f[15]),
                "sez": float(f[16]),
                "sdr": (float(f[21]), float(f[22]), float(f[23])),
                "n_polarities": int(f[26]),
                "n_sp_ratios": int(f[31]) if len(f) > 31 and f[31] != "*" else 0,
            }
        )
    return pd.DataFrame(rows).drop_duplicates("event_id").reset_index(drop=True)


def check_events(events: pd.DataFrame, out: pd.DataFrame):
    """The events of a phase file as the driver printed them."""
    assert list(events["event_id"]) == list(out["event_id"])
    assert (events["time"] == out["time"]).all()
    for col in ("latitude", "longitude"):
        np.testing.assert_allclose(events[col], out[col], atol=5e-6)
    np.testing.assert_allclose(events["depth"], out["depth"] * 1000, atol=0.5)
    np.testing.assert_allclose(events["magnitude"], out["magnitude"], atol=5e-4)
    np.testing.assert_allclose(
        events["horizontal_uncertainty"], out["seh"] * 1000, atol=0.5
    )
    # the drivers print 1 km (1000 m) for a vertical uncertainty of 0
    sez = events["vertical_uncertainty"].where(
        events["vertical_uncertainty"] > 0, 1000.0
    )
    np.testing.assert_allclose(sez, out["sez"] * 1000, atol=0.5)


def test_fpfit_phase_is_read_as_hash_driver1_reads_it():
    """north1.phase: the events of example1.out, and the polarities
    hash_driver1 keeps (weight 0 or 1, a polarity, at most 120000 m away)."""
    events, picks = hio.read_fpfit_phase(HASH / "north1.phase")
    check_events(events, example_out("example1.out"))
    first = picks.iloc[0]
    assert (first["event_id"], first["station"], first["polarity"]) == (
        "3143312",
        "IR2",
        "negative",
    )
    assert (first["network"], first["channel"], first["location"]) == ("", "", "")
    assert first["resource_id"] == "smi:local/seis/hash/pick/3143312/0"
    assert picks["resource_id"].is_unique
    assert set(picks["onset"]) == {"impulsive", "emergent"}
    assert (picks["onset"] == "impulsive").sum() == (picks["weight"] == 0).sum()
    kept = picks[
        (picks["weight"] <= 1)
        & (picks["polarity"] != "")
        & (picks["epicentral_distance"] <= 120000.0)
    ]
    counts = kept.groupby("event_id", sort=False).size()
    expected = example_out("example1.out").set_index("event_id")["n_polarities"]
    assert counts.reindex(expected.index).tolist() == expected.tolist()
    # blank uncertainty columns are NaN (HASH reads 0)
    blank = picks["takeoff_angle_uncertainty"].isna()
    assert blank.sum() == 139 and picks.loc[blank, "azimuth_uncertainty"].isna().all()
    assert set(picks.loc[~blank, "takeoff_angle_uncertainty"]) == {10.0}
    assert picks["takeoff_angle"].between(0, 180).all()


def test_uncertainties_of_a_phase_file():
    """0 and a blank mean that none is given; a negative one is an error, where
    its card is used."""
    lines = (HASH / "north1.phase").read_text().splitlines()[:40]

    def run(value):
        card = lines[1]
        assert card[79:82] == " 10"
        text = "\n".join([lines[0], f"{card[:79]}{value:>3}{card[82:]}", *lines[2:]])
        events = sio.read_events(text=text, file_format="hash.fpfit_phase")
        found = hash.focal_mechanisms(events, min_picks=1, n_trials=2).catalog
        return found.focal_mechanisms["strike_1"].tolist()

    assert run("0") == run("") == run("10") != run("40")
    with pytest.raises(ValueError, match=r"got -9 at .*\.IR2 of event 3143312$"):
        run("-9")


def test_scedc_phase_amplitudes_and_corrections_give_driver3_counts():
    """north2.phase, north3.amp, north3.statcor and scsn.stations: the
    impulsive polarities and S/P ratios hash_driver3 used (example3.out)
    follow from the tables and the rules of GETSTAT_TRI, GET_COR and
    hash_driver3."""
    events, picks = hio.read_scedc_phase(HASH / "north2.phase")
    out = example_out("example3.out")
    check_events(events, example_out("example2.out"))
    check_events(events, out)
    stations = hio.read_stations(HASH / "scsn.stations")
    amp = hio.read_amplitudes(HASH / "north3.amp")
    cor = hio.read_corrections(HASH / "north3.statcor")

    def swapped(channel):  # V and E name the same short-period channels
        return channel.str[:1].replace({"V": "E", "E": "V"}) + channel.str[1:2]

    known = set(stations["station"] + stations["network"] + stations["channel"].str[:2])

    def located(df):
        name = df["station"] + df["network"]
        return (name + df["channel"].str[:2]).isin(known) | (
            name + swapped(df["channel"])
        ).isin(known)

    polarities = picks[
        located(picks) & (picks["onset"] == "impulsive") & (picks["polarity"] != "")
    ]
    correction = (
        (cor["station"] + cor["channel"].str[:2])
        .to_frame("key")
        .assign(c=cor["correction"])
        .drop_duplicates("key")
        .set_index("key")["c"]
    )
    amp = amp[located(amp)]
    qcor = (amp["station"] + amp["channel"].str[:2]).map(correction)
    qcor = qcor.fillna((amp["station"] + swapped(amp["channel"])).map(correction))
    ratmin = 3.0
    ratios = amp[
        qcor.notna()
        & (amp["p_amplitude"] != 0)
        & (amp["p_amplitude"].abs() / amp["p_noise"] >= ratmin)
        & (amp["s_amplitude"] / amp["s_noise"] >= ratmin)
    ]
    for column, table in (("n_polarities", polarities), ("n_sp_ratios", ratios)):
        counts = table.groupby("event_id").size().reindex(out["event_id"])
        assert counts.fillna(0).astype(int).tolist() == out[column].tolist(), column
    assert set(picks["network"]) >= {"CI"} and (picks["channel"] != "").all()


def test_small_files_are_read_column_by_column():
    amp = hio.read_amplitudes(HASH / "north3.amp")
    assert len(amp) == 196 and amp["event_id"].nunique() == 24
    assert amp.iloc[0].tolist() == [
        "2148509",
        "GRH",
        "EHZ",
        "CI",
        0.715,
        35.705,
        16.989,
        124.245,
    ]
    cor = hio.read_corrections(HASH / "north3.statcor")
    assert cor.iloc[1].tolist() == ["BRCY", "ELZ", "XX", -0.3102]
    rev = hio.read_reversals(HASH / "scsn.reverse")
    assert rev.iloc[0].tolist() == [
        "AQUA",
        pd.Timestamp("1992-01-01"),
        pd.Timestamp("1992-12-31"),
    ]
    assert (rev["time_min"].isna().sum(), rev["time_max"].isna().sum()) == (8, 39)
    assert rev.loc[143, "station"] == "WBM" and pd.isna(rev.loc[143, "time_min"])
    st5 = hio.read_stations_5char(HASH / "scsn.stations_5char")
    assert st5.iloc[0].tolist() == ["TA", "109C", "ACE", 32.8889, -117.1051, 150.0]
    st4 = hio.read_stations(HASH / "scsn.stations")
    assert st4.iloc[0].tolist() == ["CI", "14", "14", 34.14844, -118.17117, 257.0]
    for name in ("socal", "north", "lab1", "sgm1", "vb1"):
        vz = hio.read_velocity(HASH / f"vz.{name}")
        assert list(vz.columns) == ["depth", "vp"]
        assert len(vz) > 10 and (np.diff(vz["depth"]) >= 0).all()
        table = _hash.TakeoffTable(vz["depth"].to_numpy(), vz["vp"].to_numpy())
        assert table.depths[0] == 0.0


def test_reversals_apply_as_check_pol():
    events = pd.DataFrame(
        {
            "event_id": ["a", "b", "a"],
            "time": pd.to_datetime(
                ["2000-01-01 23:59", "2001-06-01 00:00", "2000-01-01 00:00"]
            ).as_unit("ns"),
        }
    )
    picks = pd.DataFrame(
        {
            "event_id": ["a", "a", "b", "b", "a", "a"],
            "station": ["S1", "S2", "S1", "S2", "S3", "S4"],
            "polarity": ["positive", "negative", "negative", "", "positive", "up"],
        },
        index=[10, 11, 12, 13, 14, 15],
    )
    rev = hio.read_reversals(
        text="S1   19990101 20000101\nS1   20000101 20000102\n"
        "S2   20010601        0\nS3   20000102 20000105\nS4          0 20000101\n"
    )
    out = hio.apply_reversals(picks, events, rev)
    # S1 on its last day (two rows match, one flip); S2 open-ended; the
    # a repeated id of one date; S4 open at the start; other values stay
    assert out["polarity"].tolist() == [
        "negative",
        "negative",
        "negative",
        "",
        "positive",
        "up",
    ]
    assert out.index.tolist() == picks.index.tolist()
    assert picks["polarity"].iloc[0] == "positive"
    north_events, north_picks = hio.read_fpfit_phase(HASH / "north1.phase")
    reversals = hio.read_reversals(HASH / "scsn.reverse")
    flipped = hio.apply_reversals(north_picks, north_events, reversals)
    changed = flipped["polarity"] != north_picks["polarity"]
    assert changed.sum() == 80
    assert set(north_picks.loc[changed, "station"]) <= set(reversals["station"])
    # one id for events of two dates: their picks cannot be told apart
    twice = pd.concat([events, events.assign(time=events["time"] + pd.Timedelta("2D"))])
    with pytest.raises(ValueError, match=r"events of different dates share an id"):
        hio.apply_reversals(picks, twice, rev)


def test_sources_and_errors(tmp_path):
    data = (HASH / "north3.statcor").read_bytes()
    want = hio.read_corrections(HASH / "north3.statcor")
    path = tmp_path / "cor.gz"
    path.write_bytes(gzip.compress(data))
    for source in (str(HASH / "north3.statcor"), data, io.BytesIO(data), path):
        pd.testing.assert_frame_equal(hio.read_corrections(source), want)
    pd.testing.assert_frame_equal(hio.read_corrections(text=data.decode()), want)
    bad = tmp_path / "bad.statcor"
    bad.write_text("BRCY  EHZ XX  -0.0550\nBRCY  ELZ XX  -0.3x02\n")
    with pytest.raises(ValueError, match=r"bad.statcor: line 2: columns 14-20"):
        hio.read_corrections(bad)
    with pytest.raises(ValueError, match="line 1"):
        hio.read_fpfit_phase(text="9401211104x550\n")
    with pytest.raises(ValueError, match="2 amplitude lines announced, 1 found"):
        hio.read_amplitudes(text="1 2\nGRH  EHZ CI\n")
    events, picks = hio.read_scedc_phase(text="")
    assert events.empty and picks.empty
    assert list(picks.columns)[:9] == [
        "event_id",
        "resource_id",
        "network",
        "station",
        "location",
        "channel",
        "phase_hint",
        "polarity",
        "onset",
    ]


# ------------------------------------------------------------------ seis.io


def test_registered_kinds():
    tables = sio.read_events(HASH / "north1.phase")
    assert len(tables.events) == 24 and len(tables.arrivals) == len(tables.picks)
    arr = tables.arrivals.iloc[0]
    _, picks = hio.read_fpfit_phase(HASH / "north1.phase")
    assert arr["takeoff_angle"] == picks["takeoff_angle"].iloc[0]
    assert arr["distance"] == pytest.approx(
        metres_to_degrees(picks["epicentral_distance"][0])
    )
    assert (tables.picks["polarity"] == "undecidable").sum() == (
        picks["weight"] > 1
    ).sum()
    assert tables.origins["depth"].iloc[0] == pytest.approx(18130.0)
    assert len(sio.read_events(HASH / "north2.phase").picks) == 1088
    scedc = sio.read_events((HASH / "north2.phase").read_bytes())
    assert len(scedc.arrivals) == 0 and len(scedc.picks) == 1088
    stations = sio.read_stations(HASH / "scsn.stations_5char")
    assert {"network", "station", "location", "channel"} <= set(stations.columns)
    assert len(sio.read_stations(HASH / "scsn.stations")) == 9944
    # (the widest interval between its points: a layer for each)
    options = {"vp_vs_ratio": 1.75, "gradient_step": 1000.0}
    model = sio.read_velocity_model(HASH / "vz.socal", **options)
    assert model.attrs["name"] == "hash" and len(model) == 61
    assert model["vp"][0] == pytest.approx((4700.0 + 4990.9) / 2)
    assert model["vs"].iloc[-1] == pytest.approx(model["vp"].iloc[-1] / 1.75)
    with pytest.raises(ValueError, match=r"add vp_vs_ratio=1.75 .*gradient_step="):
        sio.read_velocity_model(HASH / "vz.socal")
    # a catalog of the phase file runs through HASH
    result = hash.focal_mechanisms(tables, n_trials=2).catalog
    assert result.focal_mechanisms["azimuthal_gap"].notna().all()


def test_velocity_profiles_become_layers():
    """Points between which HASH interpolates: the mean of each interval,
    an interface where two points share a depth, the last point below."""
    model = sio.read_velocity_model(
        text="0 4\n2 6\n2 6.5\n5 6.5\n",
        file_format="hash.velocity",
        vp_vs_ratio=2.0,
        gradient_step=2000.0,
    )
    assert model["depth"].values.tolist() == [0.0, 2000.0]
    assert model["vp"].values.tolist() == [5000.0, 6500.0]
    for text, match in (
        ("3 4\n1 5\n", "must not decrease"),
        ("0 -2\n10 6\n", "point 1 of the profile"),
        ("\n", "must be non-empty"),
        ("0 4\n", "vp_vs_ratio"),
    ):
        with pytest.raises(ValueError, match=match):
            sio.read_velocity_model(
                text=text,
                file_format="hash.velocity",
                vp_vs_ratio="x" if match == "vp_vs_ratio" else 2.0,
            )


def test_sniffers_reject_other_content():
    sniff = {f.name: f.sniff for f in hio._FORMATS}
    src = sio._api._source

    def claims(text):
        return {n for n, s in sniff.items() if s(src(text.encode(), None), None)}

    assert claims("0 4\n1 5\n") == {"hash.velocity"}
    assert claims("0 4\n") == set()
    assert claims("0 4 5\n1 5 6\n") == set()
    # phase files: event lines long enough for their ids, and cards
    head = (HASH / "north1.phase").read_text().splitlines()[0]
    assert claims(head + "\nIR2 IPD0\n") == {"hash.fpfit_phase"}
    assert claims(head[:100] + "\nIR2 IPD0\n") == set()
    assert claims(head + "\n") == set()
    assert claims("a b\nc d\n") == set()
    assert claims("") == set()
    assert claims("\x00binary") == set()
    # a station line far off the globe
    line = (HASH / "scsn.stations").read_text().splitlines()[0]
    assert claims(line[:41] + " 99.00000" + line[50:] + "\n") == set()
    # a large file is sniffed from its start, cut at a line end
    data = (HASH / "scsn.stations").read_bytes()
    assert len(data) > 64 << 10
    assert sio.detect_format(data) == "hash.stations"
    assert sio.detect_format(data.replace(b"\n", b"\r")) == "hash.stations"
    # hash_driver4's Hypoinverse archive is none of them; nor are the
    # station lists with their separator columns filled
    # blank lines between events and between stations are allowed
    north2 = (HASH / "north2.phase").read_text().splitlines()[:40]
    trailer = next(i for i, x in enumerate(north2) if not x[:4].strip())
    north2.insert(trailer + 1, "")
    assert claims("\n".join(north2) + "\n") == {"hash.scedc_phase"}
    assert claims(line + "\n\n" + line + "\n") == {"hash.stations"}
    north4 = (HASH / "north4.phase").read_text()
    assert claims(north4) == set()
    assert claims(line[:4] + "x" + line[5:] + "\n") == set()


# ------------------------------------------------------------------ bindings

PARSERS = (
    "parse_fpfit_phase",
    "parse_scedc_phase",
    "parse_amplitudes",
    "parse_corrections",
    "parse_reversals",
    "parse_stations",
    "parse_stations_5char",
    "parse_velocity",
)

SAMPLES = dict(
    zip(
        PARSERS,
        (
            "north1.phase",
            "north2.phase",
            "north3.amp",
            "north3.statcor",
            "scsn.reverse",
            "scsn.stations",
            "scsn.stations_5char",
            "vz.socal",
        ),
        strict=True,
    )
)


def _arrays(d: dict):
    for value in d.values():
        if isinstance(value, dict):
            yield from _arrays(value)
        elif isinstance(value, np.ndarray):
            yield value


@pytest.mark.parametrize("name", PARSERS)
def test_numeric_columns_are_moved_into_numpy(name):
    out = getattr(_hash, name)((HASH / SAMPLES[name]).read_text())
    arrays = list(_arrays(out))
    assert arrays
    for arr in arrays:
        assert arr.flags.owndata is False and arr.base is not None


LINES = st.lists(
    st.one_of(
        st.text(max_size=120),
        st.text(alphabet=" 0123456789.-+EeDdUuIiNSWX,", max_size=140),
    ),
    max_size=8,
).map("\n".join)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.sampled_from(PARSERS), LINES)
def test_fuzz_parsers(name, text):
    try:
        out = getattr(_hash, name)(text)
    except ValueError:
        return
    lengths = {len(a) for a in _arrays(out if "events" not in out else out["cards"])}
    assert len(lengths) <= 1


@settings(max_examples=100, deadline=None)
@given(st.sampled_from(PARSERS), st.binary(max_size=300))
def test_fuzz_readers(name, data):
    reader = getattr(hio, name.replace("parse_", "read_"))
    with contextlib.suppress(ValueError):
        reader(data)
