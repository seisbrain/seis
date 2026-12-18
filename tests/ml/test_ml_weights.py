"""seis.pick.weights (the cache, downloads, the registry) and the reader of
PyTorch state dicts, without PyTorch and without trained weights."""

from __future__ import annotations

import contextlib
import http.client
import http.server
import io
import json
import os
import pickle
import stat
import subprocess
import sys
import threading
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


def test_redirects_are_followed_without_reading_their_bodies(
    synthetic, mirror, monkeypatch
):
    root, _ = mirror
    block, blocks, sent = bytes(1 << 20), 64, []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/r/"):  # a redirect with a 64 MB body
                self.send_response(302)
                self.send_header("Location", "/f/" + self.path[3:])
                self.send_header("Content-Length", str(blocks * len(block)))
                self.end_headers()
                n = 0
                with contextlib.suppress(OSError):  # the client hung up
                    for _ in range(blocks):
                        self.wfile.write(block)
                        n += len(block)
                sent.append(n)
                return
            data = (root / self.path[3:]).read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/r/"
        monkeypatch.setattr(_registry, "URLS", (url,))
        assert W.fetch("phasenet", "synthetic").is_dir()
    finally:
        server.shutdown()
        server.server_close()  # joins the handlers
        thread.join()
    assert len(sent) == 1
    assert all(n < blocks * len(block) for n in sent)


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
    urlopen = W._OPENER.open
    first = _registry.URLS[0]

    def flaky(request, timeout):
        if request.full_url.startswith(first):
            raise http.client.IncompleteRead(b"", 10)
        return urlopen(request, timeout=timeout)

    monkeypatch.setattr(W._OPENER, "open", flaky)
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
    urlopen = W._OPENER.open

    def spy(request, timeout):
        seen.append(request)
        return urlopen(request, timeout=timeout)

    monkeypatch.setattr(W._OPENER, "open", spy)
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
    got = _pt.read_state_dict(tmp_path / "w.pt")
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
    got = _pt.read_state_dict(tmp_path / "w.pt")
    np.testing.assert_array_equal(got["t"], base.reshape(4, 3).T)
    np.testing.assert_array_equal(got["tail"], [10, 11])


def archive(tmp_path, pkl: bytes, byteorder_: bytes | None = None, **files) -> Path:
    path = tmp_path / "w.pt"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", pkl)
        if byteorder_ is not None:
            zf.writestr("archive/byteorder", byteorder_)
        for name, data in files.items():
            zf.writestr(f"archive/data/{name}", data)
    return path


class _Pickler(pickle.Pickler):
    """Writes ``("pid", x)`` tuples as the persistent id ``x``."""

    def persistent_id(self, obj):
        if isinstance(obj, tuple) and obj[:1] == ("pid",):
            return obj[1]
        return None


def dumps(obj) -> bytes:
    buf = io.BytesIO()
    _Pickler(buf, protocol=2).dump(obj)
    return buf.getvalue()


def test_globals_other_than_tensors_are_refused(tmp_path):
    # protocol 0: os.system("true")
    path = archive(tmp_path, b"cos\nsystem\n(S'true'\ntR.")
    with pytest.raises(ValueError, match=r"refused to load os\.system"):
        _pt.read_state_dict(path)
    path = archive(tmp_path, b"cbuiltins\neval\n(S'1'\ntR.")
    with pytest.raises(ValueError, match=r"refused to load builtins\.eval"):
        _pt.read_state_dict(path)


def test_storage_classes_cannot_be_changed(tmp_path):
    # torch.FloatStorage, then BUILD with a state that would change its type
    pkl = b"ctorch\nFloatStorage\n(dS'dtype'\nS'O'\nsb."
    with pytest.raises(ValueError, match="state of a storage class"):
        _pt.read_state_dict(archive(tmp_path, pkl))


@pytest.mark.parametrize(
    ("pid", "match"),
    [
        (("other",), "not a storage's"),
        (("storage", "FloatStorage", "0", "cpu", 1), "not a storage's"),
    ],
)
def test_persistent_ids_are_checked(tmp_path, pid, match):
    pkl = dumps({"w": ("pid", pid)})
    with pytest.raises(ValueError, match=match):
        _pt.read_state_dict(archive(tmp_path, pkl))


def test_messages_name_no_value_of_the_pickle(tmp_path):
    # 40 tuples, each of the one before twice: 2**40 items when printed
    shared = ("x",)
    for _ in range(40):
        shared = (shared, shared)
    pkl = dumps({"w": ("pid", shared)})
    assert len(pkl) < 300
    with pytest.raises(ValueError, match="not a storage's") as e:
        _pt.read_state_dict(archive(tmp_path, pkl))
    assert len(str(e.value)) < 200


def test_ordered_dicts_are_made_empty_and_keep_no_state(tmp_path):
    copied = b"ccollections\nOrderedDict\n((S'a'\nI1\nttR."  # OrderedDict([("a", 1)])
    with pytest.raises(ValueError, match="not a pickled state dict"):
        _pt.read_state_dict(archive(tmp_path, copied))
    other = b"ccollections\nOrderedDict\n)R(dS'x'\nI1\nsb."
    with pytest.raises(ValueError, match="state other than _metadata"):
        _pt.read_state_dict(archive(tmp_path, other))
    metadata = b"ccollections\nOrderedDict\n)R(dS'_metadata'\n(dsb."
    assert _pt.read_state_dict(archive(tmp_path, metadata)) == {}


def storage_pickle(key="0", kind="FloatStorage", tensors=(("w", 0, (1,), (1,)),)):
    """A state dict pickle of tensors on one storage, written by hand
    (protocol 0): ``(name, offset, size, stride)``."""
    out = b"ccollections\nOrderedDict\n)R"
    for name, offset, size, stride in tensors:
        tup = b"(" + b"".join(b"I%d\n" % v for v in size) + b"t"
        st = b"(" + b"".join(b"I%d\n" % v for v in stride) + b"t"
        pid = b"(S'storage'\nctorch\n" + kind.encode() + b"\nS'" + key.encode()
        pid += b"'\nS'cpu'\nI1\ntQ"
        out += b"S'" + name.encode() + b"'\n"
        out += b"ctorch._utils\n_rebuild_tensor_v2\n(" + pid
        out += b"I%d\n" % offset + tup + st + b"I00\n" + b"tR"
        out += b"s"
    return out + b"."


def test_storages_are_little_endian(tmp_path):
    data = np.array([1.5, -2.0], "<f4").tobytes()
    out = _pt.read_state_dict(
        archive(
            tmp_path, storage_pickle(tensors=(("w", 0, (2,), (1,)),)), **{"0": data}
        )
    )["w"]
    assert out.dtype == np.dtype("=f4") and out.tolist() == [1.5, -2.0]
    assert all(np.dtype(t).str[0] in "<|" for t in _pt._STORAGES.values())
    big = archive(tmp_path, storage_pickle(), byteorder_=b"big", **{"0": data})
    with pytest.raises(ValueError, match="not little-endian"):
        _pt.read_state_dict(big)
    little = archive(tmp_path, storage_pickle(), byteorder_=b"little", **{"0": data})
    assert _pt.read_state_dict(little)["w"].tolist() == [1.5]


def test_storages_are_checked(tmp_path):
    ok = archive(tmp_path, storage_pickle(), **{"0": np.ones(1, "f4").tobytes()})
    np.testing.assert_array_equal(_pt.read_state_dict(ok)["w"], [1.0])
    with pytest.raises(ValueError, match="has no archive/data/0"):
        _pt.read_state_dict(archive(tmp_path, storage_pickle()))
    with pytest.raises(ValueError, match="not whole values"):
        _pt.read_state_dict(archive(tmp_path, storage_pickle(), **{"0": b"12345"}))
    past = storage_pickle(tensors=(("w", 1, (2,), (1,)),))
    with pytest.raises(ValueError, match="reaches past its storage of 2"):
        _pt.read_state_dict(archive(tmp_path, past, **{"0": bytes(8)}))
    two = storage_pickle(tensors=(("a", 0, (1,), (1,)), ("b", 1, (1,), (1,))))
    got = _pt.read_state_dict(archive(tmp_path, two, **{"0": bytes(8)}))
    assert list(got) == ["a", "b"]


def test_a_storage_read_once_has_one_type(tmp_path):
    a = storage_pickle(tensors=(("a", 0, (1,), (1,)),))
    b = storage_pickle(kind="LongStorage", tensors=(("b", 0, (1,), (1,)),))
    # the two dicts' items in one: a's storage then b's, both key 0
    pkl = a[:-1] + b[len(b"ccollections\nOrderedDict\n)R") :]
    with pytest.raises(ValueError, match="storage 0 has two types"):
        _pt.read_state_dict(archive(tmp_path, pkl, **{"0": bytes(8)}))


@pytest.mark.parametrize(
    ("pkl", "match"),
    [
        (b"\x80\x02\x82\x01.", "opcode EXT1"),  # the extension registry
        (b"\x80\x02ccollections\nOrderedDict\n)\x81.", "opcode NEWOBJ"),
        (b"(ios\nsystem\nS'true'\no.", "opcode INST"),
        (b"\x80\x02}r\xff\xff\xff\x7f.", "memo index"),  # a 2**31 memo
        (b"\x80\x02h\x04.", "not a pickled state dict"),  # no memo 4
        (b"\x80\x02h\x05.", "memo index"),  # past the pickle's 5 bytes
        (b"\x80\x02}p-1\n.", "memo index"),  # PUT -1
        (b"\x80\x02C\x01x.", "opcode SHORT_BINBYTES"),
        (b"\x80\x02}\x94", "not a pickled state dict"),  # no STOP
    ],
)
def test_opcodes_are_checked_before_unpickling(tmp_path, pkl, match):
    with pytest.raises(ValueError, match=match):
        _pt.read_state_dict(archive(tmp_path, pkl))


def test_tensors_are_bounded_by_their_bytes(tmp_path, monkeypatch):
    # one value repeated 10**9 times by a zero stride
    huge = storage_pickle(tensors=(("w", 0, (10**9,), (0,)),))
    with pytest.raises(ValueError, match="larger than"):
        _pt.read_state_dict(archive(tmp_path, huge, **{"0": bytes(4)}))
    # tensors sharing one storage count against one budget
    monkeypatch.setattr(_pt, "MAX_STORAGE", 100)
    two = storage_pickle(tensors=(("a", 0, (20,), (0,)), ("b", 0, (20,), (0,))))
    with pytest.raises(ValueError, match="larger than the 16 bytes left"):
        _pt.read_state_dict(archive(tmp_path, two, **{"0": bytes(4)}))


def test_archives_are_checked(tmp_path, monkeypatch):
    path = tmp_path / "w.pt"
    write_pt(path, {"w": np.ones(3, "f4")})
    data = path.read_bytes()
    np.testing.assert_array_equal(_pt.read_state_dict(data)["w"], np.ones(3))
    with (
        zipfile.ZipFile(tmp_path / "z.pt", "w", zipfile.ZIP_DEFLATED) as zf,
        zipfile.ZipFile(path) as src,
    ):
        for name in src.namelist():
            zf.writestr(name, src.read(name))
    with pytest.raises(ValueError, match="compressed members"):
        _pt.read_state_dict(tmp_path / "z.pt")
    monkeypatch.setattr(_pt, "MAX_MEMBERS", 2)
    with pytest.raises(ValueError, match="has 3 members"):
        _pt.read_state_dict(path)
    monkeypatch.setattr(_pt, "MAX_ARCHIVE", 100)
    with pytest.raises(ValueError, match="too large"):
        _pt.read_state_dict(path)
    with pytest.raises(ValueError, match="the state dict is too large"):
        _pt.read_state_dict(data)


def test_sizes_are_limited(tmp_path, monkeypatch):
    path = archive(tmp_path, storage_pickle(), **{"0": bytes(400)})
    monkeypatch.setattr(_pt, "MAX_STORAGE", 100)
    with pytest.raises(ValueError, match="too large"):
        _pt.read_state_dict(path)
    monkeypatch.setattr(_pt, "MAX_PICKLE", 10)
    with pytest.raises(ValueError, match=r"data\.pkl is too large"):
        _pt.read_state_dict(path)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((1, 0, (1,), (1,)), "without a storage"),
        ((np.zeros((2, 2), "f4"), 0, (1,), (1,)), "without a storage"),
        ((np.zeros(4, "f4"), -1, (1,), (1,)), "offset"),
        ((np.zeros(4, "f4"), True, (1,), (1,)), "offset"),
        ((np.zeros(4, "f4"), 0, [1], (1,)), "size"),
        ((np.zeros(4, "f4"), 0, (1,), (-1,)), "stride"),
        ((np.zeros(4, "f4"), 0, (True,), (1,)), "size"),
        ((np.zeros(4, "f4"), 0, (1, 1), (1,)), "2 dimensions has 1 strides"),
        ((np.zeros(4, "f4"), 0, (1,) * 33, (1,) * 33), "at most 32"),
        ((np.zeros(4, "f4"), 0, (10**100, 0), (1, 1)), "larger than the"),
        ((np.zeros(4, "f4"), 0, (5,), (1,)), "reaches past"),
        ((np.zeros(4, "f4"), 0, (2, 2), (2, 2)), "reaches past"),
    ],
)
def test_tensors_are_checked(args, match):
    with pytest.raises(ValueError, match=match):
        _pt._tensor(*args, budget=[1 << 20])


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (b"not a zip", "not a PyTorch zip archive"),
        (None, "holds no single <root>/data.pkl"),
    ],
)
def test_files_that_are_not_archives(tmp_path, data, match):
    path = tmp_path / "w.pt"
    if data is None:
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("a/data.pkl", b"")
            zf.writestr("b/data.pkl", b"")
    else:
        path.write_bytes(data)
    with pytest.raises(ValueError, match=match):
        _pt.read_state_dict(path)
    with pytest.raises(ValueError, match="not a PyTorch zip archive"):
        _pt.read_state_dict(tmp_path / "missing.pt")


@pytest.mark.parametrize(
    ("pkl", "match"),
    [
        (b"garbage", "not a pickled state dict"),
        (b"\x80\x02s.", "not a pickled state dict"),  # SETITEM on nothing
        (pickle.dumps([1, 2]), "not a dict of tensors"),
        (pickle.dumps({"w": 1}), "not a dict of tensors"),
        (pickle.dumps({1: 1}), "not a dict of tensors"),
    ],
)
def test_pickles_that_are_not_state_dicts(tmp_path, pkl, match):
    with pytest.raises(ValueError, match=match):
        _pt.read_state_dict(archive(tmp_path, pkl))


def test_a_dict_holding_other_objects_is_refused(tmp_path):
    pkl = b"ccollections\nOrderedDict\n)RS'w'\n(lp0\ns."
    with pytest.raises(ValueError, match="not a dict of tensors"):
        _pt.read_state_dict(archive(tmp_path, pkl))
