"""The processing of every patch of a spool."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import obspy
import pytest
from patch_helpers import START, make_patch, verticals
from seis._seis import patch as _bindings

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
        ("correlate", (), {"seed_id": "IU.COLA.00.BHZ"}),
        ("correlate", (), {"seed_id": None, "max_lag": 0.5}),
        ("whiten", (), {"smooth_size": 5.0, "time": (1.0, 40.0)}),
    ],
)
def test_each_patch_is_processed(name, args, kwargs):
    before = list(spool(300, 500, 400))
    # of other dtypes and another order of dimensions too
    single = (before[1].data * 100).astype(np.float32)
    before[1] = seis.Patch(single, before[1].coords, before[1].dims)
    whole = (before[2].data * 100).astype(np.int16)
    before[2] = seis.Patch(whole, before[2].coords, before[2].dims).transpose()
    before = seis.Spool(before)
    out = getattr(before, name)(*args, **kwargs)
    assert isinstance(out, seis.Spool) and len(out) == 3
    for a, b in zip(out, before, strict=True):
        alone = getattr(b, name)(*args, **kwargs)
        assert a.data.dtype == alone.data.dtype
        assert a.data.tobytes() == alone.data.tobytes()
        assert a.attrs == alone.attrs and a.attrs["history"]
        assert a.dims == alone.dims and dict(a.coords) == dict(alone.coords)


def test_obspy_names():
    before = spool(300, 500)
    out = before.tr.detrend("demean").tr.filter("lowpass", freq=10.0)
    assert out[1] == before[1].tr.detrend("demean").tr.filter("lowpass", freq=10.0)


def test_the_limits_of_a_filter_keep_their_kind():
    """As `pass_filter` tells them in the history, and no flags."""
    patch = make_patch()
    for limit in (10, 10.0):
        a = patch.tr.filter("lowpass", freq=limit)
        b = patch.pass_filter(4, False, time=(None, (limit, "Hz")))
        assert a.attrs["history"] == b.attrs["history"]
    with pytest.raises(ValueError, match="freq: True is not a finite number"):
        patch.tr.filter("lowpass", freq=True)
    with pytest.raises(ValueError, match="neither limit"):
        _bindings.Step.filter(None, None, 4)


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


def test_a_keyword_that_is_no_dimension():
    """Refused with the dimensions there are; where only some patches lack
    it, the first of them is named."""
    with pytest.raises(TypeError, match=r"'tiem' .* of the spool \(seed_id, time\)"):
        spool(300).pass_filter(tiem=(1.0, 10.0))
    along = seis.Patch(np.zeros(9), {"depth": np.arange(9.0)}, "depth")
    with pytest.raises(ValueError, match=r"^patch 1: "):
        seis.Spool([*spool(300), along]).taper(time=0.1)
    assert len(seis.Spool().taper(time=0.1)) == 0


def test_nothing_is_selected_from_nothing():
    """A loop goes on where a step found nothing."""
    for queries in ({"channel": "BHZ"}, {"time": (None, START)}):
        assert len(seis.Spool().select(**queries)) == 0
        nothing = spool(300).select(time=(None, START - np.timedelta64(1, "D")))
        assert len(nothing.select(**queries)) == 0
    with pytest.raises(ValueError, match="'seed_chanel' is neither"):
        spool(300).select(seed_chanel="BHZ")


class TestResponse:
    def test_each_patch(self):
        """As of each alone, and in one call: one warning for a reason."""
        inventory = obspy.read_inventory()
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
            assert a.attrs == alone.attrs
        assert len(seis.Spool().remove_response(inventory)) == 0

    def test_one_warning_for_a_reason(self):
        patches = [seis.Patch.from_obspy(trace) for trace in obspy.read()]
        with pytest.warns(sw.ResponseWarning) as caught:
            seis.Spool(patches).remove_response(obspy.read_inventory(), end_stage=1)
        (warning,) = caught
        assert warning.filename == __file__

    def test_what_is_refused(self):
        """Arguments before a patch is read, then the patch by its place."""
        patch = seis.Patch.from_obspy(obspy.read()[0])
        empty = patch.select(time=(0, 0), samples=True)
        patches = seis.Spool([patch, empty])
        inventory = obspy.read_inventory()
        with pytest.raises(TypeError, match="waterlevel"):
            patches.remove_response(inventory, waterlevel=60)
        with pytest.raises(ValueError, match="'BAD'"):
            patches.remove_response(inventory, output="BAD")
        with pytest.raises(ValueError, match=r"^patch 1: .* no samples"):
            patches.remove_response(inventory)
        with pytest.raises(ValueError, match=r"^remove_response: .* no samples"):
            empty.remove_response(inventory)

    def test_units_are_each_patchs_own(self):
        inventory = obspy.read_inventory()
        for channel in verticals(inventory):
            channel.response.response_stages[0].input_units = "PA"
        patches = [seis.Patch.from_obspy(trace) for trace in obspy.read()]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sw.ResponseWarning)
            out = seis.Spool(patches).remove_response(inventory)
        units = {p.get_array("channel")[0].as_py(): p.attrs["data_units"] for p in out}
        assert units == {"EHZ": "", "EHN": "m/s", "EHE": "m/s"}
