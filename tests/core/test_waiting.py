"""Functions of waveforms compute a patch that waits once, however many
channels and stretches of it they read one after the other."""

from __future__ import annotations

import inspect
import re
import sys
import types
import warnings
from collections.abc import Callable
from functools import cache, partial
from typing import Any

import isola_helpers
import numpy as np
import obspy
import pytest
from ml_helpers import synthetic_entry
from shared import doc_sections, documented_objects

import seis
from seis import detect, examples, source
from seis.core import _lanes
from seis.core import tables as T
from seis.pick import _registry
from seis.pick import weights as W


@cache
def events() -> examples.SourceExample:
    """Two events at three stations of three channels."""
    return examples.make_source(n_events=2, n_stations=3)


def picks():
    return T.to_tables(events().catalog).picks


def catalogued() -> dict:
    return {"catalog": events().catalog, "stations": events().inventory}


class Model:
    """What seis calls of a SeisBench model."""

    def annotate(self, stream, **kwargs):
        return obspy.Stream()

    def classify(self, stream, **kwargs):
        return types.SimpleNamespace(creator="PhaseNet", picks=[], detections=[])


def together(spool: seis.Spool) -> list[seis.Patch]:
    """The records of each start in one patch."""
    lanes, made = _lanes.lanes(spool), []
    for start in np.unique(lanes.start):
        of = np.flatnonzero(lanes.start == start)
        patch = seis.Patch.from_timeseries(
            np.stack([lanes.samples(k) for k in of]),
            start=start.astype("datetime64[ns]"),
            step=1 / lanes.rate[of[0]],
            units=spool[0].attrs.get("data_units"),
            channel=[lanes.ids[k] for k in of],
        )
        made.append(patch)
    return made


def records() -> list:
    return together(events().waveforms)


def pair() -> list:
    reference, current = examples.make_dvv_pair([0.001, 0.002])
    return [reference, *current]


def correlations() -> list:
    return [p.correlate(seed_id=None, max_lag=1.0) for p in records()]


def displacements() -> list:
    return together(source.wood_anderson(events().waveforms))


def regional() -> list:
    return together(seis.spool(isola_helpers.dataset().stream))


@cache
def swarm() -> examples.SwarmExample:
    return examples.make_swarm(4, 0, 2, duration=1200.0)


@cache
def detectors() -> detect.Detectors:
    made = detect.make_detectors(swarm().catalog, swarm().waveforms, **WINDOW)
    return detect.set_thresholds(made)


def hours() -> list:
    return together(swarm().waveforms)


def dense() -> seis.Patch:
    data = np.random.default_rng(0).normal(size=(20, 400))
    return seis.Patch.from_timeseries(
        data, start="2024-01-01", step=1e-3, distance=np.arange(20) * 10.0
    )


def images() -> list:
    velocities = np.linspace(500.0, 5000.0, 50)
    return [dense().dispersion_phase_shift(velocities) for _ in range(2)]


def of_records(*args, **options) -> tuple:
    return records, lambda f, spool: f(spool, *args, **options)


def of_pair(**options) -> tuple:
    return pair, lambda f, spool: f(spool[0], spool[1:], **options)


def with_picks(**options) -> tuple:
    return records, lambda f, spool: f(spool, picks(), **options)


WINDOW = {"pre": 1.0, "post": 8.0}
NETWORK = {"weights": "synthetic"}
LAGS = {"lag_window": (10.0, 60.0)}
BAND = {**LAGS, "freqmin": 0.5, "freqmax": 2.0}

#: The patches that each function is given, and how it is called with them.
CALLS: dict[str, tuple[Callable[[], list], Callable[[Any, seis.Spool], Any]]] = {
    "pick.characteristic": of_records("classic", sta=0.1, lta=1.0),
    "pick.trigger": of_records("classic", sta=0.1, lta=1.0),
    "pick.filterpicker": of_records(),
    "pick.baer": of_records(),
    "pick.ar_aic": of_records(),
    "pick.refine": with_picks(),
    "pick.polarity": with_picks(),
    "pick.model_pick": of_records("phasenet", **NETWORK),
    "pick.model_detection": of_records("eqtransformer", **NETWORK),
    "pick.model_characteristic": of_records("phasenet", **NETWORK),
    "pick.seisbench.pick": (records, lambda f, spool: f(Model(), spool)),
    "pick.seisbench.characteristic": (records, lambda f, spool: f(Model(), spool)),
    "detect.make_detectors": (
        hours,
        lambda f, spool: f(swarm().catalog, spool, **WINDOW),
    ),
    "detect.set_thresholds": (hours, lambda f, spool: f(detectors(), spool)),
    "detect.scan": (hours, lambda f, spool: f(spool, detectors())),
    "waveform.trim_to": with_picks(pre=1.0, post=2.0),
    "waveform.cluster": of_records(),
    "waveform.correlation_differential_times": (
        records,
        lambda f, spool: f(events().catalog, spool, max_separation=1e5),
    ),
    "waveform.rotate": of_records("NE->RT", back_azimuth=30.0),
    "waveform.local_slopes": (
        lambda: [dense()],
        lambda f, spool: f(spool, -5e-4, 5e-4, distance=80.0, time=0.05),
    ),
    "waveform.stretching": of_pair(**BAND),
    "waveform.mwcs": of_pair(**BAND, window_length=10.0),
    "waveform.wcc": of_pair(**LAGS, window_length=10.0, max_dvv=0.01),
    "waveform.dtw": of_pair(**LAGS),
    "waveform.reject_windows": of_records(),
    "waveform.stack": (
        correlations,
        lambda f, spool: f(spool, length=86400.0, step=3600.0),
    ),
    "source.spectra": (records, lambda f, spool: f(events().catalog, spool)),
    "source.wood_anderson": of_records(),
    "source.local_magnitudes": (
        displacements,
        lambda f, spool: f(events().catalog, events().inventory, spool),
    ),
    "source.peak_ground_motion": of_records(),
    "source.horizontal_peaks": of_records(),
    "source.clipped_traces": of_records(),
    "surface.measure_dispersion": (
        records,
        lambda f, spool: f(spool, [0.1, 0.2], **catalogued()),
    ),
    "surface.dispersion_energy": (
        records,
        lambda f, spool: f(spool, [0.1, 0.2], [2e3, 5e3], **catalogued()),
    ),
    "surface.pick_dispersion": (images, lambda f, spool: f(spool)),
    "source.isola.moment_tensors": (
        regional,
        lambda f, spool: f(
            isola_helpers.catalog(),
            isola_helpers.STATIONS,
            None,
            spool,
            store=isola_helpers.store(),
            **isola_helpers.QUICK,
        ),
    ),
}
#: Functions that take waveforms and use no samples of a patch.
OTHERS = {
    "spool": "makes the spool, whose patches go on waiting",
    "pick.seisbench.annotations": "takes the result of a SeisBench model",
    "source.fit_spectra": "takes the spectra that source.spectra computed",
}
WAVEFORMS = re.compile(
    # (grids and 3D velocity models are patches and spools too)
    r"^(?!grids? |model |velocity_model )\w[\w, ]* : .*\b(Patch|Spool|Stream|Trace)\b",
    re.M,
)


def functions() -> dict[str, Callable]:
    """The documented functions with a parameter that is of waveforms."""
    found = {}
    for name, obj in documented_objects():
        if inspect.isfunction(obj) and "." not in obj.__qualname__:
            entries = "\n".join(doc_sections(obj.__doc__ or "").get("Parameters", []))
            if WAVEFORMS.search(entries):
                found[name] = obj
    return found


def test_every_function_of_waveforms_is_here():
    """A new one goes to `CALLS`, or to `OTHERS` with the reason."""
    assert set(functions()) == {*CALLS, *OTHERS}


@pytest.fixture
def networks(tmp_path, monkeypatch):
    """Random weights of seis's models, and SeisBench installed."""
    for model in ("phasenet", "eqtransformer"):
        entry = synthetic_entry(model, model, tmp_path)
        monkeypatch.setitem(_registry.WEIGHTS, (model, NETWORK["weights"]), entry)
    monkeypatch.setattr(_registry, "URLS", (tmp_path.as_uri() + "/",))
    monkeypatch.setenv("SEIS_CACHE", str(tmp_path / "cache"))
    seisbench = types.SimpleNamespace(__version__="0.13.0")
    monkeypatch.setitem(sys.modules, "seisbench", seisbench)
    W._network.cache_clear()
    yield
    W._network.cache_clear()


@pytest.mark.parametrize("name", CALLS)
def test_a_patch_is_computed_once(name, networks, monkeypatch):
    patches, call = CALLS[name]
    computed, waiting = [], []

    def step(place, data):
        computed.append(place)
        return data

    for place, patch in enumerate(patches()):
        raw, attrs = patch.set_backend("lazy")._raw, dict(patch.attrs)
        run = partial(step, place)
        raw = raw.computed("step", attrs, str(patch.dtype), run)
        waiting.append(seis.Patch._of(raw))
    # (a part is a channel, so that a patch is read in several)
    monkeypatch.setattr(_lanes, "PART", 1000)
    monkeypatch.setattr(_lanes, "PART_LANES", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call(functions()[name], seis.Spool(waiting))
    assert sorted(computed) == list(range(len(waiting)))
