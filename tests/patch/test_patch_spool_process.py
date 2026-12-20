"""The processing of every patch of a spool."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import obspy
import pytest
from patch_helpers import START, make_patch, verticals

import seis
import seis.warnings as sw
from seis._patch._processing import Processing


def spool(*lengths) -> seis.Spool:
    """Patches of noise of these lengths, an hour apart."""
    rng = np.random.default_rng(2)
    patches = []
    for k, n in enumerate(lengths):
        like = make_patch(n=n, start=START + np.timedelta64(k, "h"))
        data = rng.normal(size=like.shape)
        patches.append(seis.Patch(data, like.coords, like.dims, {}))
    return seis.Spool(patches)


@pytest.mark.parametrize(
    ("name", "args", "kwargs"),
    [
        ("pass_filter", (), {"time": (1.0, 10.0)}),
        ("detrend", ("time",), {}),
        ("taper", (), {"time": 0.1}),
        ("decimate", (), {"time": 2}),
        ("interpolate", (), {"time": None}),
        ("dft", ("time",), {"real": True}),
        ("stft", (), {"time": 0.5}),
        ("hilbert", ("time",), {}),
        ("stalta", (), {"time": (0.1, 1.0)}),
        ("correlate", (), {"channel": 0}),
    ],
)
def test_each_patch_is_processed(name, args, kwargs):
    before = spool(300, 500, 400)
    out = getattr(before, name)(*args, **kwargs)
    assert isinstance(out, seis.Spool) and len(out) == 3
    for a, b in zip(out, before, strict=True):
        alone = getattr(b, name)(*args, **kwargs)
        np.testing.assert_array_equal(a.data, alone.data)
        assert a.attrs == alone.attrs and a.attrs["history"]
        assert a.dims == alone.dims and dict(a.coords) == dict(alone.coords)


def test_obspy_names():
    before = spool(300, 500)
    out = before.tr.detrend("demean").tr.filter("lowpass", freq=10.0)
    assert out[1] == before[1].tr.detrend("demean").tr.filter("lowpass", freq=10.0)


def test_both_have_every_method():
    """A step is one method of both."""
    methods = [name for name in vars(Processing) if not name.startswith("_")]
    assert len(methods) > 20
    for name in methods:
        for cls in (seis.Patch, seis.Spool):
            assert getattr(cls, name) is getattr(Processing, name)
            assert not inspect.isabstract(cls)


def test_a_lazy_spool_stays_lazy(tmp_path):
    """Patches read files for themselves and do not keep the samples."""
    make_patch().to_obspy().write(tmp_path / "a.mseed", "MSEED")
    files = seis.spool([tmp_path / "a.mseed"] * 3)
    assert files.demean()[2] == files[2].demean()
    assert not files[0]._raw.is_loaded


def test_the_patch_refused_is_named():
    patches = [*spool(300), make_patch(n=1), *spool(300)]
    with pytest.raises(ValueError, match=r"^patch 1: "):
        seis.Spool(patches).pass_filter(time=(1.0, 10.0))
    units = [make_patch(), make_patch().update_attrs(data_units="COUNTS")]
    with pytest.raises(ValueError, match='patch 1: data_units: the units "COUNTS"'):
        seis.Spool(units).integrate("time")
    assert len(seis.Spool().detrend("time")) == 0


def test_nothing_is_selected_from_nothing():
    """A loop goes on where a step found nothing."""
    for queries in ({"seed_channel": "BHZ"}, {"time": (None, START)}):
        assert len(seis.Spool().select(**queries)) == 0
        nothing = spool(300).select(time=(None, START - np.timedelta64(1, "D")))
        assert len(nothing.select(**queries)) == 0
    with pytest.raises(ValueError, match="'seed_chanel' is neither"):
        spool(300).select(seed_chanel="BHZ")


class TestResponse:
    def test_each_patch(self):
        """As of each alone, and in one call: one warning for a reason."""
        inventory = seis.read_inventory()
        stream = obspy.read()
        patches = [seis.Patch.from_obspy(trace) for trace in stream]
        patches.append(seis.Patch.from_obspy(stream))
        out = seis.Spool(patches).remove_response(
            inventory, pre_filt=(0.1, 0.2, 30, 40)
        )
        assert isinstance(out, seis.Spool)
        for a, b in zip(out, patches, strict=True):
            alone = b.remove_response(inventory, pre_filt=(0.1, 0.2, 30, 40))
            np.testing.assert_array_equal(a.data, alone.data)
            assert a == alone and a.attrs["data_units"] == "m/s"
        assert len(seis.Spool().remove_response(inventory)) == 0

    def test_units_are_each_patchs_own(self):
        inventory = obspy.read_inventory()
        for channel in verticals(inventory):
            channel.response.response_stages[0].input_units = "PA"
        patches = [seis.Patch.from_obspy(trace) for trace in obspy.read()]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sw.ResponseWarning)
            out = seis.Spool(patches).remove_response(inventory)
        units = {
            p.get_array("seed_channel")[0].as_py(): p.attrs["data_units"] for p in out
        }
        assert units == {"EHZ": "", "EHN": "m/s", "EHE": "m/s"}
