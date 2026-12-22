"""
The self-test, `seis.test.test()`: every check passes on a working install,
and a failed check is reported without stopping the others.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import io
import sys
import types
from importlib import metadata

import numpy as np
import pandas as pd
import pytest
from seis._seis.common import _testing

import seis
import seis.locate.hypodd as hdd
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
import seis.test as stest
import seis.waveform as wf
from seis.exceptions import _SelfTestFailed, _SelfTestSkipped
from seis.test import _selftest

_SPEC = importlib.util.find_spec("seisbench")
HAS_SEISBENCH = _SPEC is not None and _SPEC.origin is not None

#: Every program and module the self-test must cover.
REQUIRED = {
    "example data",
    "waveform processing",
    "patches",
    "response removal",
    "cross-correlation dt",
    "trim_to and cluster",
    "dv/v",
    "seis.io round trips",
    "STA/LTA and Baer picks",
    "FilterPicker",
    "polarity",
    "SeisBench conversions",
    "TauP travel times",
    "Octo association",
    "REAL association",
    "Hypoinverse location",
    "NonLinLoc location",
    "GrowClust relocation",
    "HypoDD relocation",
    "HASH mechanisms",
    "ISOLA moment tensor",
    "spectra, Mw and fc",
    "ML and PGV",
}


def only(*names):
    """The checks of ``names``, for a short run."""
    checks = dict(_selftest.CHECKS)
    return tuple((name, checks[name]) for name in names)


@pytest.fixture(scope="module")
def result():
    return stest.test(verbose=False)


def test_every_check_passes(result):
    assert list(result.columns) == list(_selftest.COLUMNS)
    assert set(result["check"]) == REQUIRED
    assert result["check"].is_unique
    not_ok = result[result["status"] != "ok"]
    expected = [] if HAS_SEISBENCH else ["SeisBench conversions"]
    assert not_ok["check"].tolist() == expected, not_ok.to_string()
    assert (not_ok["status"] == "skipped").all()
    assert (result["error"] == "").all()
    assert (result["detail"].str.len() > 0).all()
    assert (result["duration"] >= 0).all()
    assert result.attrs["duration"] >= result["duration"].sum()
    assert set(result.attrs["versions"]) == {
        "seis",
        "Python",
        "numpy",
        "ObsPy",
        "platform",
    }
    assert result.attrs["threads"] >= 1


def test_verbose_prints_each_check_and_the_link(capsys):
    def ok(data):
        return "fine"

    def failing(data):
        raise RuntimeError("boom")

    def skipped(data):
        raise _SelfTestSkipped("skipped (optional): not here")

    checks = (("first", ok), ("second", failing), ("third", skipped))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_selftest, "CHECKS", checks)
        quiet = stest.test(verbose=False)
        assert capsys.readouterr().out == ""
        loud = stest.test()
    out = capsys.readouterr().out
    columns = ["check", "status", "detail"]
    assert quiet[columns].equals(loud[columns])
    lines = out.splitlines()
    assert lines[0] == "seis self-test: 3 checks, one small case each"
    assert any(line.startswith("first ") and " ok " in line for line in lines)
    assert any("FAILED" in line and "RuntimeError: boom" in line for line in lines)
    assert any("skipped (optional): not here" in line for line in lines)
    assert "3 checks in " in out and "1 ok, 1 FAILED, 1 skipped" in out
    assert "| ObsPy " in out and f"| {loud.attrs['threads']} threads" in out
    assert lines[-1] == f"Run the full test suite: {_selftest.TESTS_URL}"
    assert loud["status"].tolist() == ["ok", "FAILED", "skipped"]
    assert "RuntimeError: boom" in loud["error"][1]


@pytest.mark.parametrize(
    ("method", "wrong", "said"),
    [
        ("detrend", lambda p, dim: p.demean(dim), "of a line"),
        ("taper", lambda p, time: p, "taper is off"),
        ("normalize", lambda p, dim, norm: p, "normalize is off"),
    ],
)
def test_the_processing_check_sees_a_wrong_result(method, wrong, said):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(seis.Patch, method, wrong)
        with pytest.raises(_SelfTestFailed, match=said):
            _selftest._check_processing(_selftest._Data())


def test_a_failed_program_does_not_stop_the_others():
    def broken(*args, **kwargs):
        raise RuntimeError("NonLinLoc is broken")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(nll, "locate", broken)
        result = stest.test(verbose=False)
    row = result.set_index("check").loc["NonLinLoc location"]
    assert row["status"] == "FAILED"
    assert row["detail"] == "RuntimeError: NonLinLoc is broken"
    assert "Traceback" in row["error"] and "NonLinLoc is broken" in row["error"]
    others = result[result["check"] != "NonLinLoc location"]
    assert not (others["status"] == "FAILED").any(), others.to_string()


def test_a_failed_shared_step_fails_only_its_users():
    """Relocation and mechanisms start from Hypoinverse's locations: with
    Hypoinverse broken they fail, and the rest still pass."""

    def broken(*args, **kwargs):
        raise ValueError("Hypoinverse is broken")

    users = [
        "Hypoinverse location",
        "GrowClust relocation",
        "HypoDD relocation",
        "HASH mechanisms",
    ]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hypo, "locate", broken)
        mp.setattr(_selftest, "CHECKS", only(*users, "dv/v"))
        result = stest.test(verbose=False).set_index("check")
    assert (result.loc[users, "status"] == "FAILED").all()
    assert (result.loc[users, "detail"] == "ValueError: Hypoinverse is broken").all()
    assert result.loc["dv/v", "status"] == "ok"


def test_a_check_that_mutates_its_input_harms_no_other():
    """A processing method broken to change its input in place, which the
    samples of a patch refuse, leaves the shared example waveforms intact
    for the later checks."""

    def broken(self, *args, **kwargs):
        for patch in self:
            patch.data[:] = 0.0

    failing = ["cross-correlation dt", "trim_to and cluster"]
    passing = ["spectra, Mw and fc", "ML and PGV"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(seis.Spool, "pass_filter", broken)
        mp.setattr(_selftest, "CHECKS", only(*failing, *passing))
        result = stest.test(verbose=False).set_index("check")
    assert (result.loc[failing, "status"] == "FAILED").all()
    assert (result.loc[passing, "status"] == "ok").all()


def test_a_wrong_result_is_reported():
    def wrong(reference, current, **kwargs):
        return pd.DataFrame({"dvv": [0.0] * len(current)})

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(wf, "stretching", wrong)
        mp.setattr(_selftest, "CHECKS", only("dv/v"))
        result = stest.test(verbose=False)
    assert result["status"].tolist() == ["FAILED"]
    assert result["detail"][0] == "dv/v off by 4.0e-03"


def test_relocations_start_300_m_off():
    """The relocation checks' start moves every preferred depth by 300 m,
    up and down in turn, and nothing else."""
    from seis import examples

    located = examples.load().catalog
    start = _selftest._perturbed(located)
    before, after = located.origins, start.origins
    preferred = before["preferred"].to_numpy()
    moved = (after["depth"] - before["depth"]).to_numpy()
    assert preferred.any()
    np.testing.assert_allclose(np.abs(moved[preferred]), 300.0)
    assert (moved[preferred][::2] > 0).all() and (moved[preferred][1::2] < 0).all()
    assert (moved[~preferred] == 0).all()
    pd.testing.assert_frame_equal(
        after.drop(columns="depth"), before.drop(columns="depth")
    )


def test_a_relocation_that_does_not_move_fails():
    """The relocation checks start 300 m off: a relocation that keeps its
    input fails."""

    def unmoved(tables, *args, **kwargs):
        origins = tables.origins.assign(method_id="smi:local/seis/method/hypodd")
        return tables.replace(origins=origins)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hdd, "relocate", unmoved)
        mp.setattr(_selftest, "CHECKS", only("HypoDD relocation"))
        result = stest.test(verbose=False)
    assert result["status"].tolist() == ["FAILED"]
    assert result["detail"][0].startswith("an event 3")  # about 300 m


def test_nan_results_fail():
    def nan_filter(self, *args, **kwargs):
        return seis.Patch(np.full(self.shape, np.nan), self.coords, self.dims)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(seis.Patch, "pass_filter", nan_filter)
        mp.setattr(_selftest, "CHECKS", only("waveform processing"))
        result = stest.test(verbose=False)
    assert result["status"].tolist() == ["FAILED"]
    assert "is off by nan" in result["detail"][0]


def test_seisbench_is_optional():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_selftest.importlib.util, "find_spec", lambda name: None)
        mp.setattr(_selftest, "CHECKS", only("SeisBench conversions"))
        result = stest.test(verbose=False)
    assert result["status"].tolist() == ["skipped"]
    assert result["detail"][0] == "skipped (optional): seisbench is not installed"


def test_a_seisbench_folder_is_not_an_install(tmp_path):
    """A folder named seisbench on the path (as tests/seisbench) is a
    namespace package, not SeisBench: the check skips."""
    (tmp_path / "seisbench").mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(tmp_path))
        mp.delitem(sys.modules, "seisbench", raising=False)
        mp.setattr(_selftest, "CHECKS", only("SeisBench conversions"))
        result = stest.test(verbose=False)
    if HAS_SEISBENCH:  # the installed package comes before a namespace one
        assert result["status"].tolist() == ["ok"]
    else:
        assert result["status"].tolist() == ["skipped"]


def test_a_broken_seisbench_fails():
    """Installed but not importable is a failure, not a skip."""
    spec = importlib.machinery.ModuleSpec("seisbench", None, origin="installed")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_selftest.importlib.util, "find_spec", lambda name: spec)
        mp.setitem(sys.modules, "seisbench.util", None)
        mp.setattr(_selftest, "CHECKS", only("SeisBench conversions"))
        result = stest.test(verbose=False)
    assert result["status"].tolist() == ["FAILED"]
    assert result["detail"][0].startswith("ModuleNotFoundError")


@pytest.mark.skipif(not HAS_SEISBENCH, reason="seisbench is not installed")
def test_seisbench_conversions(result):
    row = result.set_index("check").loc["SeisBench conversions"]
    assert row["status"] == "ok"
    assert row["detail"] == "2 picks and 1 detection converted"


class _Pick:
    """SeisBench's Pick (seisbench.util), by its arguments."""

    def __init__(
        self,
        trace_id,
        start_time=None,
        end_time=None,
        peak_time=None,
        peak_value=None,
        phase=None,
        polarity=None,
    ):
        self.trace_id, self.phase, self.polarity = trace_id, phase, polarity
        self.start_time, self.end_time, self.peak_time = start_time, end_time, peak_time
        self.peak_value = peak_value


class _Detection:
    """SeisBench's Detection (seisbench.util), by its arguments."""

    def __init__(self, trace_id, start_time, end_time, peak_value=None):
        self.trace_id, self.start_time, self.end_time = trace_id, start_time, end_time
        self.peak_value = peak_value


def test_seisbench_conversions_with_stand_ins():
    """The conversions need no SeisBench: stand-ins of its classes check
    them where it is not installed (as in CI)."""
    util = types.ModuleType("seisbench.util")
    util.Pick, util.Detection = _Pick, _Detection
    package = types.ModuleType("seisbench")
    package.__spec__ = importlib.machinery.ModuleSpec(
        "seisbench", None, origin="stand-in"
    )
    package.util = util
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "seisbench", package)
        mp.setitem(sys.modules, "seisbench.util", util)
        mp.setattr(_selftest, "CHECKS", only("SeisBench conversions"))
        result = stest.test(verbose=False)
    assert result["status"].tolist() == ["ok"], result["error"][0]
    assert result["detail"][0] == "2 picks and 1 detection converted"


def test_an_unknown_thread_count_is_reported(capsys):
    def no_pool():
        raise RuntimeError("cannot start threads")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_testing, "_pool_threads", no_pool)
        mp.setattr(_selftest, "CHECKS", only("dv/v"))
        result = stest.test()
    assert result.attrs["threads"] is None
    assert "| threads unknown" in capsys.readouterr().out


def test_a_console_that_cannot_show_the_text(monkeypatch):
    """Text the console's encoding lacks is replaced, not an error."""
    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="ascii")
    monkeypatch.setattr(sys, "stdout", console)
    monkeypatch.setattr(_selftest, "CHECKS", (("accents", lambda data: "café 30°"),))
    result = stest.test()
    console.flush()
    assert result["status"].tolist() == ["ok"]
    assert "caf? 30?" in raw.getvalue().decode("ascii")


def test_short_errors():
    assert _selftest._short(ValueError()) == "ValueError"
    assert _selftest._short(ValueError("one\ntwo")) == "ValueError: one"
    assert _selftest._short(_SelfTestFailed("wrong")) == "wrong"
    long = _selftest._short(ValueError("x" * 200))
    assert len(long) == 100 and long.endswith("...")


class TestOsName:
    """The printed platform is the OS name and release, not the kernel
    build string of ``platform.platform()``."""

    def _name(self, monkeypatch, system, **patches):
        import platform

        monkeypatch.setattr(platform, "system", lambda: system)
        monkeypatch.setattr(platform, "machine", lambda: "x86_64")
        for name, value in patches.items():
            monkeypatch.setattr(platform, name, value)
        return _selftest._os_name()

    def test_linux(self, monkeypatch):
        release = {"NAME": "Ubuntu", "VERSION_ID": "24.04"}
        got = self._name(monkeypatch, "Linux", freedesktop_os_release=lambda: release)
        assert got == "Ubuntu 24.04 x86_64"

    def test_linux_without_os_release(self, monkeypatch):
        def missing():
            raise OSError("no os-release")

        got = self._name(
            monkeypatch,
            "Linux",
            freedesktop_os_release=missing,
            release=lambda: "7.0.0-44-generic",
        )
        assert got == "Linux 7.0.0-44-generic x86_64"

    def test_macos_and_windows(self, monkeypatch):
        mac = self._name(monkeypatch, "Darwin", mac_ver=lambda: ("15.1", "", ""))
        assert mac == "macOS 15.1 x86_64"
        assert self._name(monkeypatch, "Windows", release=lambda: "11") == (
            "Windows 11 x86_64"
        )

    def test_this_machine(self):
        import platform

        assert "generic" not in _selftest._os_name() or platform.system() != "Linux"
        assert _selftest._os_name() == _selftest._versions()["platform"]


def test_versions_without_obspy(monkeypatch):
    def version(name):
        raise metadata.PackageNotFoundError(name)

    assert _selftest._versions()["ObsPy"] == metadata.version("obspy")
    monkeypatch.setattr(metadata, "version", version)
    assert _selftest._versions()["ObsPy"] == "not installed"
