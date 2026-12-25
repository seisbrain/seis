"""
seis's deep-learning pickers (`seis.pick.model_pick` and its siblings, run
by seis-ml without PyTorch) against SeisBench 0.13.0 (PyPI ``seisbench``,
CPU torch) with every pretrained weight seis supports, on a messy stream.

Run with ``pytest tests/oracle_tests/test_ml.py --oracle`` after
``pip install torch --index-url https://download.pytorch.org/whl/cpu`` and
``pip install seisbench==0.13.0``. seis downloads each weight into its cache
(`seis.pick.weights.cache_dir()`) and checks it against its pin; SeisBench
then reads the same file, copied into its own cache, with its metadata file,
downloaded and checked against the pin the registry keeps for it. The
registry's values are what SeisBench reads from each metadata file.

The stream (`messy()`): six stations of `seis.examples.make_source()`
records, at 100, 200 (SeisBench decimates) and 40 Hz (SeisBench resamples by
Fourier); float64, float32 and int32 counts with a DC offset; a gap, a
masked gap, an overlap that repeats its samples, a component that starts 0.4
samples late, a NaN, a vertical-only instrument and one with 1 and 2
components.

Tolerances:

- Annotations: every sample within `TOL` (5e-5: tract against PyTorch,
  `crates/seis-ml/PORTING.md`), NaN where SeisBench has NaN; ids, start
  times, rates and lengths exact. PhaseNet's ``phasenet_sn`` is
  ill-conditioned: PyTorch's own float32 differs from its float64 by 2e-4
  on random windows and tract's by 4e-4, so its tolerance is 1e-3.
- Picks and detections: the same rows, every time to the nanosecond, the
  probability within the tolerance. A row may differ only where a probability
  lies within the tolerance of a trigger level at the differing sample (a
  start, an end, a split), or two candidate peaks are within twice the
  tolerance of each other. Each such row is checked against SeisBench's
  annotation; at most 5% of the rows (and at least 2) may differ so.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from seis._seis import ml as _ml
from shared import requires_reference, source_example

import seis
from seis import core, examples
from seis.associate import octo
from seis.core import _lanes
from seis.pick import (
    _model,
    _registry,
    model_characteristic,
    model_detection,
    model_pick,
)
from seis.pick import weights as W
from seis.warnings import SeisWarning

pytestmark = requires_reference("seisbench")

#: Columns that differ between two tables of the same picks.
NEW = ["resource_id", "creation_time"]
TOL = 5e-5
TOLS = {("phasenet", "phasenet_sn"): 1e-3}
WEIGHTS = sorted(_registry.WEIGHTS)
IDS = ["-".join(k) for k in WEIGHTS]
NS = 1_000_000_000


@pytest.fixture(scope="module")
def stream():
    return messy()


def messy():
    data = examples.make_source(
        n_events=3, n_stations=6, noise_level=0.03, fc=3.0, t_star=0.08
    )
    st = data.waveforms.to_obspy()  # writable ObsPy traces
    out = type(st)()
    for tr in st:
        sta, comp = tr.stats.station, tr.stats.channel[-1]
        if sta == "S001":  # raw counts with a DC offset
            tr.data = np.round(tr.data * 1e6 + 12345).astype(np.int32)
        elif sta == "S002":  # 200 Hz, float32: SeisBench decimates it
            tr.resample(200.0)
            tr.data = tr.data.astype(np.float32)
        elif sta == "S003":  # 40 Hz: SeisBench resamples it by Fourier
            tr.resample(40.0)
            if comp == "E":  # a masked gap
                tr.data = np.ma.masked_array(tr.data, mask=False)
                tr.data.mask[500:600] = True
        elif sta == "S004":
            if comp == "Z":  # a gap, and a NaN
                tr.data[1234] = np.nan
                out += tr.slice(tr.stats.starttime, tr.stats.starttime + 30)
                out += tr.slice(tr.stats.starttime + 33.3, tr.stats.endtime)
                continue
            if comp == "N":  # an overlap repeating its samples
                out += tr.slice(tr.stats.starttime + 20, tr.stats.starttime + 40).copy()
            if comp == "E":  # 0.4 samples late
                tr.stats.starttime += 0.004
        elif sta == "S005":
            if comp == "Z":
                tr.stats.location = "00"
                out += tr.copy()  # vertical only, at another location
                tr.stats.location = ""
            tr.stats.channel = {"Z": "HHZ", "N": "HH1", "E": "HH2"}[comp]
        out += tr
    return out


def _pinned(path, sha: str) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha


def sb_model(model: str, weights: str):
    """SeisBench's model, from the weights file seis downloaded and checked,
    and SeisBench's metadata file, downloaded and checked against its pin."""
    import seisbench.models as sbm

    cls = {"phasenet": sbm.PhaseNet, "eqtransformer": sbm.EQTransformer}[model]
    entry = _registry.WEIGHTS[model, weights]
    pt, js = cls._pretrained_path(weights, entry["version"])
    pt.parent.mkdir(parents=True, exist_ok=True)
    file, sha = entry["files"]["pt"]
    if not _pinned(pt, sha):
        shutil.copyfile(W.fetch(model, weights) / file, pt)
    file, sha = entry["metadata"]
    if not _pinned(js, sha):
        W._download(f"{_registry.URLS[0]}{model}/{file}", js, sha)
    return cls.from_pretrained(weights, version_str=entry["version"]).eval()


def _generator():
    """``scripts/ml_registry.py``, which writes the registry."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "ml_registry.py"
    spec = importlib.util.spec_from_file_location("ml_registry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("key", WEIGHTS, ids=IDS)
def test_the_registry_holds_what_seisbench_reads_from_its_metadata(key):
    """Everything seis takes from a weight's metadata file (which it does
    not download), as SeisBench reads that file."""
    model, weights = key
    config = _generator().config(model, weights, sb_model(model, weights))
    entry = _registry.WEIGHTS[key]
    assert config == {k: entry[k] for k in config}


def quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def by_key(cf):
    return {(tr.id, tr.stats.starttime.ns): tr for tr in cf.to_obspy()}


def assert_same_annotations(ours, theirs, tol):
    ours, theirs = by_key(ours), by_key(theirs)
    assert sorted(ours) == sorted(theirs)
    for key, b in theirs.items():
        a = ours[key]
        assert a.stats.sampling_rate == b.stats.sampling_rate, key
        assert len(a.data) == len(b.data), key
        nan = np.isnan(b.data)
        np.testing.assert_array_equal(np.isnan(a.data), nan, err_msg=str(key))
        err = np.max(np.abs(a.data[~nan] - b.data[~nan]), initial=0.0)
        assert err <= tol, f"{key}: {err}"


def _ns(t) -> int:
    return int(pd.Timestamp(t).value)


class Explainer:
    """Checks a row that differs against SeisBench's annotation: a sample
    within the tolerance of a trigger level, or two tied peaks."""

    def __init__(self, cf, names: dict, thresholds: dict, tol: float):
        self.traces = list(cf.to_obspy())
        self.names, self.thresholds, self.tol = names, thresholds, tol

    def annotation(self, row) -> tuple[np.ndarray, int, float]:
        label = self.names[row.phase_hint]
        start = _ns(row.time_min)
        for tr in self.traces:
            s = tr.stats
            if (s.network, s.station, s.location) != (
                row.network,
                row.station,
                row.location,
            ) or not s.channel.endswith("_" + label):
                continue
            t0, rate = s.starttime.ns, s.sampling_rate
            if t0 <= start <= t0 + (s.npts - 1) * NS / rate + 1000:
                return tr.data, t0, rate
        raise AssertionError(f"no annotation for {row}")

    def near(self, a, indices, level) -> bool:
        return any(
            0 <= i < len(a) and abs(float(a[i]) - level) <= self.tol for i in indices
        )

    def __call__(self, row, other=None) -> bool:
        a, t0, rate = self.annotation(row)
        thr = self.thresholds[row.phase_hint]

        def index(t):
            return round((_ns(t) - t0) * rate / NS)

        i0, i1, ip = index(row.time_min), index(row.time_max), index(row.time)
        start = self.near(a, (i0 - 1, i0), thr)
        end = self.near(a, (i1 - 1, i1, i1 + 1), thr / 2)
        split = self.near(a, range(i0, i1 + 1), thr / 2)
        if other is None:  # no row of the other engine: barely or split
            peak = float(np.nanmax(a[i0 : i1 + 1]))
            return abs(peak - thr) <= self.tol or start or end or split
        ok = True
        if _ns(row.time_min) != _ns(other.time_min):
            ok &= start or self.near(a, (index(other.time_min) - 1,), thr)
        if _ns(row.time_max) != _ns(other.time_max):
            ok &= end or split
        if _ns(row.time) != _ns(other.time):
            jp = index(other.time)
            ok &= abs(float(a[ip]) - float(a[jp])) <= 2 * self.tol
        return bool(ok)


def assert_same_table(ours, theirs, explain) -> int:
    """The two tables, equal but for rows `explain` accepts; returns how
    many differ."""
    assert list(ours.columns) == list(theirs.columns)
    ours = ours.drop(columns=NEW).reset_index(drop=True)
    theirs = theirs.drop(columns=NEW).reset_index(drop=True)
    exact = [c for c in ours.columns if c != "probability"]
    keyed = ["network", "station", "location", "phase_hint"]
    times = ["time", "time_min", "time_max"]
    o = ours.assign(_o=np.arange(len(ours)))
    t = theirs.assign(_t=np.arange(len(theirs)))
    both = o.merge(t, on=keyed + times, how="outer", suffixes=("", "_sb"))
    matched = both.dropna(subset=["_o", "_t"])
    pd.testing.assert_frame_equal(
        ours.iloc[matched["_o"].astype(int)][exact].reset_index(drop=True),
        theirs.iloc[matched["_t"].astype(int)][exact].reset_index(drop=True),
    )
    np.testing.assert_allclose(
        matched["probability"], matched["probability_sb"], rtol=0, atol=explain.tol
    )
    left = ours.iloc[both["_o"][both["_t"].isna()].astype(int)]
    right = theirs.iloc[both["_t"][both["_o"].isna()].astype(int)]
    unpaired = list(right.itertuples())
    for row in left.itertuples():
        pair = next(
            (
                r
                for r in unpaired
                if (r.network, r.station, r.location, r.phase_hint)
                == (row.network, row.station, row.location, row.phase_hint)
                and r.time_min <= row.time_max
                and row.time_min <= r.time_max
            ),
            None,
        )
        if pair is not None:
            unpaired.remove(pair)
            assert explain(pair, row), (row, pair)
            assert abs(row.probability - pair.probability) <= 2 * explain.tol
        else:
            assert explain(row), row
    for r in unpaired:
        assert explain(r), r
    differing = len(left) + len(unpaired)
    assert differing <= max(2, 0.05 * len(theirs)), differing
    return differing


def assert_same_rows(table, found):
    """A table of a model object against the picks or detections of SeisBench."""

    def ns(t):
        return pd.Timestamp(t.ns)

    theirs = [
        (
            *x.trace_id.split(".")[:3],
            getattr(x, "phase", None) or "",
            ns(getattr(x, "peak_time", x.start_time)),
            ns(x.start_time),
            ns(x.end_time),
            float(x.peak_value),
        )
        for x in found
    ]
    names = ["network", "station", "location", "phase_hint", "time", "time_min"]
    names += ["time_max", "probability"]
    assert len(theirs)
    assert sorted(table[names].itertuples(index=False, name=None)) == sorted(theirs)


def half_of_the_highest(cf) -> dict:
    """Thresholds of half the highest probability of each output: picks,
    whatever the weights."""
    return {
        name: round(0.5 * max(np.nanmax(tr.data) for tr in cf.select(channel=of)), 4)
        for name, of in (
            ("p_threshold", "*_P"),
            ("s_threshold", "*_S"),
            ("detection_threshold", "*_Detection"),
        )
        if cf.select(channel=of)
    }


def compare(model, weights, m, stream, theirs_cf, tol, of=None, **params):
    """Picks (and EQTransformer's detections) of both engines, at the
    thresholds given or the weights' defaults; SeisBench's of the stream `of`,
    if it is given."""
    of = stream if of is None else of
    defaults = W.info(model, weights)["defaults"]
    if defaults["p_threshold"] > 1:  # (iquique's: no P at all)
        params.setdefault("p_threshold", 1.0)
    thr = {
        "P": params.get("p_threshold", defaults["p_threshold"]),
        "S": params.get("s_threshold", defaults["s_threshold"]),
    }
    annotate = {k: v for k, v in params.items() if not k.endswith("threshold")}
    explain = Explainer(theirs_cf, {"P": "P", "S": "S"}, thr, tol)
    pick_params = {k: v for k, v in params.items() if k != "detection_threshold"}
    picks = quiet(model_pick, stream, model, weights=weights, **pick_params)
    differing = assert_same_table(
        picks, quiet(model_pick, of, m, **pick_params), explain
    )
    rows = len(picks)
    if model == "eqtransformer":
        level = params.get("detection_threshold", defaults["detection_threshold"])
        explain = Explainer(theirs_cf, {"": "Detection"}, {"": level}, tol)
        ours = quiet(
            model_detection,
            stream,
            model,
            weights=weights,
            detection_threshold=level,
            **annotate,
        )
        theirs = quiet(model_detection, of, m, detection_threshold=level, **annotate)
        differing += assert_same_table(ours, theirs, explain)
        rows += len(ours)
    return rows, differing


@pytest.mark.parametrize("key", WEIGHTS, ids=IDS)
def test_annotations_picks_and_detections_match_seisbench(stream, key):
    model, weights = key
    tol = TOLS.get(key, TOL)
    m = sb_model(model, weights)
    theirs = quiet(model_characteristic, stream, m)
    ours = quiet(model_characteristic, stream, model, weights=weights)
    assert_same_annotations(ours, theirs, tol)
    rows, differing = compare(model, weights, m, stream, theirs, tol)
    low = {"p_threshold": 0.05, "s_threshold": 0.05}
    if model == "eqtransformer":
        low["detection_threshold"] = 0.05
    n, d = compare(model, weights, m, stream, theirs, tol, **low)
    assert n, "no picks at 0.05"
    print(f"{model} {weights}: {rows + n} rows, {differing + d} near a level")


@pytest.mark.parametrize("rate", [40.0, 125.0])
@pytest.mark.parametrize("model", ["phasenet", "eqtransformer"])
def test_cut_records_match_seisbench(stream, model, rate):
    """Records whose length makes no whole number of samples at the model's
    rate: SeisBench finds in the ones cut to such a length what seis finds in
    all of their samples (PORTING.md, 11)."""
    st = stream.select(station="S000").copy()
    st.resample(rate)
    whole = 2 if rate == 40 else 5
    cut = st.copy()
    for k, (given, tr) in enumerate(zip(st, cut, strict=True)):
        n = len(tr) // whole * whole - whole
        given.data = given.data[: n + 1 + k % (whole - 1)]
        tr.data = tr.data[:n]
    m = sb_model(model, "original")
    theirs = quiet(model_characteristic, cut, m)
    ours = quiet(model_characteristic, st, model, weights="original")
    assert_same_annotations(ours, theirs, TOL)
    half = half_of_the_highest(theirs)
    n, _ = compare(model, "original", m, st, theirs, TOL, of=cut, **half)
    assert n >= len(half), half


@pytest.mark.parametrize("model", ["phasenet", "eqtransformer"])
def test_pieces_match_seisbench(stream, model, monkeypatch):
    """What seis finds in pieces of a window or two is what SeisBench finds in
    the whole. Left out: the station at 40 Hz, for which the pieces are no
    longer than their margins, and for the model that filters the one with a
    NaN, which the filter carries through the whole."""
    stations = "S00[01245]" if model == "phasenet" else "S00[0125]"
    stream = stream.select(station=stations)
    m = sb_model(model, "original")
    theirs = quiet(model_characteristic, stream, m)
    reads, read = [], _lanes.Lanes.read

    def spied(self, lane, first, count, *again):
        reads.append(len(lane))
        return read(self, lane, first, count, *again)

    monkeypatch.setattr(_lanes.Lanes, "read", spied)
    monkeypatch.setattr(_model, "PIECE", 10_000)
    half = half_of_the_highest(theirs)
    n, _ = compare(model, "original", m, stream, theirs, TOL, **half)
    assert n >= len(half), half
    assert len(reads) > 10, reads


@pytest.mark.parametrize(
    "key", [("eqtransformer", "original"), ("phasenet", "diting")], ids=str
)
def test_keywords_reach_seisbench_alike(stream, key):
    """With every annotation keyword set (diting: at 50 Hz), seis's engine
    gives what SeisBench gives for the same keywords in its own names and
    units, called directly."""
    model, weights = key
    m = sb_model(model, weights)
    rate = m.sampling_rate
    annotate = {
        "overlap": 12.5,
        "blinding": (2.0, 3.0),
        "stacking": "max",
        "strict": True,
        "batch_size": 7,
    }
    direct = {
        "overlap": round(12.5 * rate),
        "blinding": (round(2.0 * rate), round(3.0 * rate)),
        "stacking": "max",
        "strict": True,
        "batch_size": 7,
    }
    plain = stream.copy().split()
    theirs_cf = seis.spool(quiet(m.annotate, plain.copy(), **direct))
    call = {"weights": weights, "settings": annotate}
    ours_cf = quiet(model_characteristic, stream, model, **call)
    assert_same_annotations(ours_cf, theirs_cf, TOLS.get(key, TOL))
    # half the highest probability of each phase: picks, whatever the weights
    thr = {
        p: round(
            0.5
            * max(
                np.nanmax(tr.data)
                for tr in theirs_cf.to_obspy()
                if tr.stats.channel.endswith("_" + p)
            ),
            4,
        )
        for p in "PS"
    }
    output = quiet(
        m.classify, plain.copy(), P_threshold=thr["P"], S_threshold=thr["S"], **direct
    )
    call |= {"p_threshold": thr["P"], "s_threshold": thr["S"]}
    ours = quiet(model_pick, stream, model, **call)
    theirs = quiet(model_pick, stream, m, **call | {"weights": None})
    assert_same_rows(theirs, output.picks)
    assert len(ours) and len(theirs)
    assert_same_table(
        ours, theirs, Explainer(theirs_cf, {"P": "P", "S": "S"}, thr, TOL)
    )


@pytest.mark.parametrize(
    "key",
    [("phasenet", "original"), ("phasenet", "diting"), ("eqtransformer", "original")],
    ids=str,
)
def test_windows_match_seisbench(key):
    """The network against SeisBench's, with its own normalisation, on the same
    windows."""
    import torch

    model, weights = key
    m = sb_model(model, weights)
    entry = _registry.WEIGHTS[key]
    network = W._network(model, weights)
    n = network.samples
    rng = np.random.default_rng(5)
    x = rng.standard_normal((6, 3, n)).astype(np.float32)
    x[:, :, n // 3 : n // 3 + 300] *= 30
    x[1] += 1e4  # a DC offset
    x[2, 1] = 0.5  # a constant component
    needs = ("component_order", "norm", "norm_axes", "taper")
    ours = _ml.predict(network, x, **{name: entry[name] for name in needs})
    with torch.no_grad():
        y = m(m.annotate_batch_pre(torch.from_numpy(x.copy()), {}))
    y = torch.stack(y, 1) if isinstance(y, tuple) else y
    assert list(entry["labels"]) == list(m.labels)
    np.testing.assert_allclose(ours["prediction"], y.numpy(), rtol=0, atol=TOL)


@pytest.mark.parametrize("model", ["phasenet", "eqtransformer"])
def test_a_seisbench_object_gives_what_seisbench_gives(stream, model):
    """To the bit, and the stream, which SeisBench filters and resamples in
    place, is as before."""
    m, before = sb_model(model, "original"), stream.copy()
    plain = stream.copy().split()
    ours = quiet(model_characteristic, stream, m)
    assert_same_annotations(ours, seis.spool(quiet(m.annotate, plain.copy())), 0.0)
    low = {"P_threshold": 0.05, "S_threshold": 0.05}
    found = quiet(m.classify, plain.copy(), detection_threshold=0.01, **low)
    picks = quiet(model_pick, stream, m, p_threshold=0.05, s_threshold=0.05)
    assert_same_rows(picks, found.picks)
    if model == "eqtransformer":
        table = quiet(model_detection, stream, m, detection_threshold=0.01)
        assert_same_rows(table, found.detections)
    for one, two in zip(stream, before, strict=True):
        assert one.stats == two.stats
        np.testing.assert_array_equal(one.data, two.data)


def test_picks_match_known_arrivals():
    """PhaseNet picks 39 of the 40 P and 39 of the 40 S arrivals of Brune pulses
    with 3% noise, a corner at 3 Hz and t* of 0.08 s, and these give the events."""
    data = source_example(
        n_events=4, n_stations=10, noise_level=0.03, fc=3.0, t_star=0.08
    )
    picks = model_pick(data.stream, "phasenet", p_threshold=0.1, s_threshold=0.1)
    known = core.to_tables(data.catalog).picks
    pairs = picks.merge(
        known[["resource_id", "station", "phase_hint", "time"]],
        on=["station", "phase_hint"],
        suffixes=("", "_known"),
    )
    error = (pairs["time"] - pairs["time_known"]).dt.total_seconds()
    matched = pairs[error.abs() < 0.2]
    # one pick per known arrival and one known arrival per pick
    assert matched["resource_id"].is_unique
    assert matched["resource_id_known"].is_unique
    counts = matched["phase_hint"].value_counts().to_dict()
    print(f"PhaseNet picks: {len(picks)}, matching known arrivals: {counts} of 40 each")
    assert len(matched) == len(picks)
    assert counts["P"] >= 36 and counts["S"] >= 36
    events = quiet(octo.associate, picks, data.inventory, data.model).catalog
    assert len(events.events) == 4
    assert len(events.picks) >= 0.9 * len(picks)


#: SeisBench's warnings and the part of seis's that says the same.
KINDS = {
    "fragments shorter": "shorter than the model's window",
    "did not agree": "disagreed",
    "has both": "both 1 and N",
}


def test_both_engines_warn_about_the_same(stream):
    """The messy stream, plus records that disagree, a station with both N
    and 1 components and a short fragment: the same kinds of warning."""
    st = stream.copy()
    tr = st.select(station="S000", component="Z")[0]
    other = tr.slice(tr.stats.starttime + 10, tr.stats.starttime + 50).copy()
    other.data = other.data + 1.0
    one = st.select(station="S000", component="N")[0].copy()
    one.stats.channel = "HH1"
    short = tr.slice(tr.stats.starttime, tr.stats.starttime + 5).copy()
    short.stats.station = "S009"
    st.extend([other, one, short])
    m = sb_model("phasenet", "original")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger = logging.getLogger("seisbench")
    logger.addHandler(handler)
    try:
        quiet(m.annotate, st.copy().split())
    finally:
        logger.removeHandler(handler)
    theirs = {k for k in KINDS if any(k in r.getMessage() for r in records)}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model_characteristic(st, "phasenet")
    ours = " ".join(str(w.message) for w in seen if issubclass(w.category, SeisWarning))
    assert theirs == set(KINDS)
    assert {k for k, v in KINDS.items() if v in ours} == theirs
