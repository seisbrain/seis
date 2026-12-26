"""ObsPy's triggers and pickers, and FilterPicker 1.1.0, as oracles."""

from __future__ import annotations

import importlib
import importlib.util

import numpy as np
from obspy.signal import trigger as _trigger

from seis._seis import pick as _pick


def _n(seconds: float, rate: float) -> int:
    return round(seconds * rate)


def characteristic(x, sampling_rate: float, method: str, **params) -> np.ndarray:
    """ObsPy's characteristic function ``method`` (seis's names and
    seconds; ``METHODS[method]`` of the binding for the rest). ``"filterpicker"`` runs
    FilterPicker 1.1.0."""
    p = {**_pick.METHODS[method], **params}
    x = np.ascontiguousarray(x, dtype=np.float64)
    if method == "filterpicker":
        return filterpicker110(x, sampling_rate, **params)[1]
    sta, lta = _n(p["sta"], sampling_rate), _n(p["lta"], sampling_rate)
    func = {
        "classic": _trigger.classic_sta_lta,
        "recursive": _trigger.recursive_sta_lta,
    }[method]
    return func(x, sta, lta)


def trigger(cf, trigger_threshold: float, detrigger_threshold: float, max_length=None):
    """ObsPy's ``trigger_onset`` (``max_length`` in samples)."""
    kw = {} if max_length is None else {"max_len": max_length}
    cf = np.asarray(cf)
    return _trigger.trigger_onset(cf, trigger_threshold, detrigger_threshold, **kw)


def baer(x, sampling_rate: float, **config):
    """ObsPy's ``pk_baer``: ``(pick sample, phase info, cf)``. The pick is a
    1-based sample number (``p - 1`` is the 0-based index), 1 for no pick."""
    p = {**_pick.BAER_DEFAULTS, **config}
    return _trigger.pk_baer(
        np.ascontiguousarray(x, dtype=np.float32),
        sampling_rate,
        _n(p["max_down"], sampling_rate),
        _n(p["min_up"], sampling_rate),
        p["trigger_threshold"],
        p["update_threshold"],
        _n(p["noise_length"], sampling_rate),
        _n(p["amplitude_window"], sampling_rate),
        return_cf=True,
    )


def ar_aic(z, n, e, sampling_rate: float) -> tuple[float, float]:
    """ObsPy's ``ar_pick``, with seis's defaults: P and S times (s from the first
    sample)."""
    p = _pick.AR_AIC_DEFAULTS
    return _trigger.ar_pick(
        np.ascontiguousarray(z, dtype=np.float32),
        np.ascontiguousarray(n, dtype=np.float32),
        np.ascontiguousarray(e, dtype=np.float32),
        sampling_rate,
        p["frequency_min"],
        p["frequency_max"],
        p["p_lta"],
        p["p_sta"],
        p["s_lta"],
        p["s_sta"],
        p["p_order"],
        p["s_order"],
        p["p_window"],
        p["s_window"],
    )


def have_filterpicker110() -> bool:
    """Whether FilterPicker 1.1.0 (PyPI ``filterpicker``) is installed."""
    return importlib.util.find_spec("filterpicker") is not None


def filterpicker110(x, sampling_rate: float, **config):
    """
    FilterPicker 1.1.0 (Bagagli): ``(picks, cf)`` with picks a dict of
    ``index``, ``uncertainty`` (s) and ``band`` (zero-based, as seis
    counts it) arrays and ``cf`` the summary characteristic function.
    """
    # Imported by name: it is an optional, locally installed oracle.
    FilterPicker = importlib.import_module("filterpicker.filterpicker").FilterPicker
    p = {**_pick.FILTERPICKER_DEFAULTS, **config}
    dt = 1.0 / sampling_rate
    fp = FilterPicker(
        dt,
        np.ascontiguousarray(x, dtype=np.float64),
        filter_window=p["filter_window"],
        longterm_window=p["long_window"],
        t_up=p["up_window"],
        threshold_1=p["trigger_threshold"],
        threshold_2=p["pick_threshold"],
        base=p["period_ratio"],
    )
    idx, unc, band = fp.run()
    picks = {
        "index": np.rint(np.asarray(idx, dtype=float) / dt).astype(np.int64),
        "uncertainty": np.asarray(unc, dtype=float),
        "band": np.asarray(band, dtype=float).astype(np.int64) - 1,
    }
    return picks, np.asarray(fp.get_evaluation_function(), dtype=float)
