"""seis.pick.weights (the cache, downloads, the registry) and the reader of
PyTorch state dicts, without PyTorch and without trained weights."""

from __future__ import annotations

import http.client
import io
import json
import os
import pickle
import stat
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_helpers import _fake_torch, _Storage, _Tensor, random_state, write_pt
from ml_helpers import sha256 as _sha

from seis.pick import _pt, _registry
from seis.pick import weights as W

# ----------------------------------------------------------------- cache


def test_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("SEIS_CACHE", str(tmp_path / "a"))
    assert W.cache_dir() == tmp_path / "a" / "models"
    monkeypatch.delenv("SEIS_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "b"))
    assert W.cache_dir() == tmp_path / "b" / "seis" / "models"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert W.cache_dir() == Path.home() / ".cache" / "seis" / "models"
    monkeypatch.setenv("SEIS_CACHE", "")  # empty: unset
    assert W.cache_dir() == Path.home() / ".cache" / "seis" / "models"


def test_fetch_downloads_once_from_the_first_host_that_answers(synthetic):
    directory = W.fetch("phasenet", "synthetic")
    assert directory == W.cache_dir() / "phasenet" / "synthetic.v1"
    files = sorted(p.name for p in directory.iterdir())
    assert files == ["synthetic.pt.v1"]  # no metadata, no partial files
    stamp = (directory / "synthetic.pt.v1").stat().st_mtime_ns
    assert W.fetch("phasenet", "synthetic") == directory
    assert (directory / "synthetic.pt.v1").stat().st_mtime_ns == stamp


def test_a_cached_file_that_is_not_pinned_is_refused(synthetic, monkeypatch):
    directory = W.fetch("phasenet", "synthetic")
    (directory / "synthetic.pt.v1").write_bytes(b"other")
    with pytest.raises(OSError, match="not the file seis pins"):
        W.fetch("phasenet", "synthetic")
    monkeypatch.setattr(W, "_MAX_DOWNLOAD", 3)  # read no more than a file can be
    with pytest.raises(OSError, match="larger than 3 bytes"):
        W.fetch("phasenet", "synthetic")


def test_offline_the_error_names_the_file_and_where_it_goes(synthetic, monkeypatch):
    nowhere = W.cache_dir().parent / "nowhere"
    monkeypatch.setattr(_registry, "URLS", (nowhere.as_uri() + "/",))
    with pytest.raises(OSError, match="cannot download the phasenet weights") as e:
        W.fetch("phasenet", "synthetic")
    directory = W.cache_dir() / "phasenet" / "synthetic.v1"
    assert f"put it in {directory}" in str(e.value)
    assert "nowhere/phasenet/synthetic.pt.v1" in str(e.value)
    assert "json" not in str(e.value)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_cached_files_are_readable_as_the_umask_allows(synthetic):
    old = os.umask(0o022)
    try:
        directory = W.fetch("phasenet", "synthetic")
    finally:
        os.umask(old)
    mode = (directory / "synthetic.pt.v1").stat().st_mode
    assert stat.S_IMODE(mode) == 0o644  # not 0o600: one cache, many users


def test_an_interrupted_download_falls_back_to_the_mirror(synthetic, monkeypatch):
    urlopen = urllib.request.urlopen
    first = _registry.URLS[0]

    def flaky(request, timeout):
        if request.full_url.startswith(first):
            raise http.client.IncompleteRead(b"", 10)
        return urlopen(request, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    assert W.fetch("phasenet", "synthetic").is_dir()


def test_the_network_reads_the_bytes_it_checked(synthetic, monkeypatch):
    fetch = W.fetch

    def swap(model, weights=None):  # a file replaced after fetch checked it
        directory = fetch(model, weights)
        write_pt(directory / "synthetic.pt.v1", random_state("phasenet", seed=9))
        return directory

    monkeypatch.setattr(W, "fetch", swap)
    with pytest.raises(OSError, match="changed"):
        W._network("phasenet", "synthetic")


SCRIPT = """
import json, sys
from seis.pick import _registry
from seis.pick import weights as W
key, entry, urls = json.loads(sys.argv[1])
entry["files"] = {k: tuple(v) for k, v in entry["files"].items()}
_registry.WEIGHTS[tuple(key)] = entry
_registry.URLS = tuple(urls)
print(W.fetch(*key))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="os.replace of an open file")
def test_concurrent_fetches_leave_the_pinned_files(synthetic):
    key = ("phasenet", "synthetic")
    entry = {k: v for k, v in synthetic[key].items() if k in ("version", "files")}
    arg = json.dumps([key, entry, list(_registry.URLS)])
    env = {**os.environ, "SEIS_CACHE": str(W.cache_dir().parent)}
    runs = [
        subprocess.Popen(
            [sys.executable, "-c", SCRIPT, arg], env=env, stdout=subprocess.DEVNULL
        )
        for _ in range(4)
    ]
    assert all(r.wait(timeout=120) == 0 for r in runs)
    directory = W.cache_dir() / "phasenet" / "synthetic.v1"
    assert sorted(p.name for p in directory.iterdir()) == ["synthetic.pt.v1"]
    for file, sha in synthetic[key]["files"].values():
        assert _sha(directory / file) == sha


def test_downloads_are_checked(synthetic, monkeypatch):
    entry = dict(synthetic[("phasenet", "synthetic")])
    entry["files"] = {"pt": ("synthetic.pt.v1", "0" * 64)}
    monkeypatch.setitem(_registry.WEIGHTS, ("phasenet", "synthetic"), entry)
    directory = W.cache_dir() / "phasenet" / "synthetic.v1"
    with pytest.raises(OSError, match=r"not the 0+ seis pins"):
        W.fetch("phasenet", "synthetic")
    assert not any(directory.iterdir())  # neither the file nor a part of it
    monkeypatch.setitem(
        _registry.WEIGHTS,
        ("phasenet", "synthetic"),
        synthetic[("phasenet", "synthetic")],
    )
    monkeypatch.setattr(W, "_MAX_DOWNLOAD", 10)
    with pytest.raises(OSError, match="larger than 10 bytes"):
        W.fetch("phasenet", "synthetic")
    assert not any(directory.iterdir())


def test_the_user_agent_names_no_one(synthetic, monkeypatch):
    seen = []
    urlopen = urllib.request.urlopen

    def spy(request, timeout):
        seen.append(request)
        return urlopen(request, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", spy)
    W.fetch("phasenet", "synthetic")
    assert seen
    assert {r.get_header("User-agent") for r in seen} == {"seis"}


def test_unknown_models_and_weights(synthetic):
    with pytest.raises(ValueError, match="unknown model 'gpd'"):
        W.fetch("gpd")
    with pytest.raises(ValueError, match=r"unknown weights 'nope' of phasenet; use"):
        W.info("phasenet", "nope")
    with pytest.raises(ValueError, match=r"not supported: .*four"):
        W.fetch("eqtransformer", "obs")
    with pytest.raises(ValueError, match="unknown model"):
        W.fetch(["phasenet"])
    with pytest.raises(ValueError, match="weights must be a name"):
        W.fetch("phasenet", 1)


def test_available(synthetic):
    table = W.available()
    assert isinstance(table, pd.DataFrame)
    assert len(table) == len(_registry.WEIGHTS)
    assert set(table["model"]) == set(W.MODELS)
    row = table.query("model == 'phasenet' and weights == 'synthetic'").iloc[0]
    assert not row["cached"]
    W.fetch("phasenet", "synthetic")
    table = W.available()
    row = table.query("model == 'phasenet' and weights == 'synthetic'").iloc[0]
    assert row["cached"]
    assert row["sampling_rate"] == 100.0
    original = _registry.WEIGHTS["phasenet", "original"]
    assert row["component_order"] == original["component_order"]


def test_info(synthetic):
    info = W.info("phasenet", "synthetic")
    assert info["window"] == pytest.approx(30.01)
    assert info["labels"] == synthetic[("phasenet", "synthetic")]["labels"]
    assert not info["cached"]
    assert info["directory"] == W.cache_dir() / "phasenet" / "synthetic.v1"
    original = W.info("eqtransformer")
    assert original["weights"] == "original"
    assert "mousavi2020eqtransformer" in original["citations"]
    assert "MIT" in original["licence"]
    original["defaults"]["overlap"] = -1  # a copy
    assert W.info("eqtransformer")["defaults"]["overlap"] != -1


def test_every_weight_is_complete():
    keys = {
        "version",
        "files",
        "metadata",
        "template",
        "labels",
        "component_order",
        "sampling_rate",
        "in_samples",
        "norm",
        "norm_axes",
        "taper",
        "filter",
        "defaults",
        "training_data",
        "licence",
        "citations",
    }
    for (model, name), e in _registry.WEIGHTS.items():
        assert set(e) == keys, (model, name)
        assert model in W.MODELS
        assert set(e["files"]) == {"pt"}
        for file, sha in (*e["files"].values(), e["metadata"]):
            assert file.startswith(f"{name}.") and len(sha) == 64
        assert e["metadata"][0] == e["files"]["pt"][0].replace(".pt.", ".json.")
        assert e["template"].startswith(model)
        assert e["citations"][:2] in (
            ("zhu2019phasenet", "woollam2022seisbench"),
            ("mousavi2020eqtransformer", "woollam2022seisbench"),
        )
    for key in _registry.EXCLUDED:
        assert key not in _registry.WEIGHTS


def test_networks_are_built_once(synthetic):
    a = W._network("phasenet", "synthetic")
    assert W._network("phasenet", "synthetic") is a


# ------------------------------------------------------------ state dicts


def test_state_dicts_read_as_written(tmp_path):
    state = random_state("phasenet", seed=4)
    state["x.long"] = np.arange(6, dtype=np.int64).reshape(2, 3)
    state["x.double"] = np.array(2.5)
    state["x.empty"] = np.zeros((0, 3), dtype=np.float32)
    write_pt(tmp_path / "w.pt", state)
    got = _pt.read_state_dict((tmp_path / "w.pt").read_bytes())
    assert list(got) == list(state)
    for k, v in state.items():
        assert got[k].dtype == v.dtype and got[k].shape == v.shape, k
        np.testing.assert_array_equal(got[k], v)
        assert got[k].flags.writeable and got[k].flags.c_contiguous


def test_views_of_shared_storages(tmp_path):
    with _fake_torch() as (rebuild, storages):
        base = np.arange(12, dtype=np.float32)
        storage = _Storage("0", base, storages["FloatStorage"])
        state = {
            "t": _Tensor(rebuild, storage, (3, 4), stride=(1, 3)),
            "tail": _Tensor(rebuild, storage, (2,), offset=10),
        }
    write_pt(tmp_path / "w.pt", state, raw={"archive/data/0": base.tobytes()})
    got = _pt.read_state_dict((tmp_path / "w.pt").read_bytes())
    np.testing.assert_array_equal(got["t"], base.reshape(4, 3).T)
    np.testing.assert_array_equal(got["tail"], [10, 11])


def archive(pkl: bytes, **storages) -> bytes:
    """A weight's file with this pickle and these storages."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("archive/data.pkl", pkl)
        for key, data in storages.items():
            zf.writestr(f"archive/data/{key}", data)
    return out.getvalue()


def tensor(offset=0, size=(1,), stride=(1,)) -> bytes:
    """The pickle of a tensor ``w`` of floats on the storage 0, by hand."""

    def counts(values) -> bytes:
        return b"(" + b"".join(b"I%d\n" % v for v in values) + b"t"

    storage = b"(S'storage'\nctorch\nFloatStorage\nS'0'\nS'cpu'\nI1\ntQ"
    args = storage + b"I%d\n" % offset + counts(size) + counts(stride)
    return b"(dS'w'\nctorch._utils\n_rebuild_tensor_v2\n(" + args + b"tRs."


@pytest.mark.parametrize("name", [b"os system", b"builtins eval", b"torch Tensor"])
def test_globals_other_than_tensors_are_refused(name):
    module, function = name.split()
    pkl = b"c%s\n%s\n(S'true'\ntR." % (module, function)
    with pytest.raises(ValueError, match=r"refused to load (os|builtins|torch)\."):
        _pt.read_state_dict(archive(pkl))


@pytest.mark.parametrize(
    ("offset", "size", "stride"),
    [
        (1, (2,), (1,)),
        (0, (2, 2), (1, 1)),
        (0, (2,), (2,)),
        (-1, (1,), (1,)),
        (1, (2,), (-1,)),
    ],
)
def test_a_tensor_lies_inside_its_storage(offset, size, stride):
    data = np.array([1.5, -2.0], "<f4").tobytes()
    ok = archive(tensor(0, (2,), (1,)), **{"0": data})
    assert _pt.read_state_dict(ok)["w"].tolist() == [1.5, -2.0]
    past = archive(tensor(offset, size, stride), **{"0": data})
    with pytest.raises(ValueError, match="reaches past its storage of 2 values"):
        _pt.read_state_dict(past)


def test_an_ordered_dict_may_have_metadata():
    pkl = b"ccollections\nOrderedDict\n)R(dS'_metadata'\n(dsb."
    assert _pt.read_state_dict(archive(pkl)) == {}


WHOLE = archive(tensor(), **{"0": b"1234"})


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (b"not a zip", "not a zip file"),
        (WHOLE[:-20], "not a zip file"),
        (WHOLE.replace(b"1234", b"1233"), "Bad CRC-32"),
        (WHOLE.replace(b"data.pkl", b"data.txt"), "no single <root>/data.pkl"),
        (archive(tensor()), "no item named 'archive/data/0'"),
        (archive(tensor(), **{"0": b"12345"}), "multiple of element size"),
        (archive(b"garbage"), ""),
        (archive(pickle.dumps([1, 2])), "not a dict of tensors by name"),
        (archive(pickle.dumps({"w": 1})), "not a dict of tensors by name"),
        (archive(pickle.dumps({1: 1})), "not a dict of tensors by name"),
    ],
)
def test_damaged_files_are_refused(data, match):
    with pytest.raises(ValueError, match=f"not a PyTorch state dict: .*{match}"):
        _pt.read_state_dict(data)
