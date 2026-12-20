"""Helpers of the deep-learning picker tests: PyTorch ``.pt`` files written
without PyTorch, random weights, and a registry entry for them. No trained
weight is involved."""

from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import pickle
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
from seis._seis import ml as _ml

from seis.pick import _registry


def _rebuild_tensor_v2(*args):
    """Named in pickles as ``torch._utils._rebuild_tensor_v2``; never run."""
    raise AssertionError


_TORCH = types.ModuleType("torch")
_UTILS = types.ModuleType("torch._utils")
_rebuild_tensor_v2.__module__ = "torch._utils"
_UTILS._rebuild_tensor_v2 = _rebuild_tensor_v2
_TORCH._utils = _UTILS
_STORAGES = {}
for _name in ("FloatStorage", "LongStorage", "DoubleStorage"):
    _STORAGES[_name] = type(_name, (), {"__module__": "torch"})
    setattr(_TORCH, _name, _STORAGES[_name])


@contextlib.contextmanager
def _fake_torch():
    """``torch`` and ``torch._utils`` modules holding the names a state
    dict's pickle refers to, so that pickle can name them."""
    saved = {k: sys.modules.get(k) for k in ("torch", "torch._utils")}
    sys.modules["torch"], sys.modules["torch._utils"] = _TORCH, _UTILS
    try:
        yield _rebuild_tensor_v2, _STORAGES
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class _Storage:
    def __init__(self, key: str, array: np.ndarray, cls):
        self.key, self.array, self.cls = key, array, cls


class _Tensor:
    def __init__(self, rebuild, storage: _Storage, shape, offset=0, stride=None):
        self.rebuild, self.storage = rebuild, storage
        self.shape, self.offset = tuple(shape), offset
        if stride is None:
            stride = tuple(int(np.prod(shape[i + 1 :])) for i in range(len(shape)))
        self.stride = tuple(stride)

    def __reduce__(self):
        return (
            self.rebuild,
            (
                self.storage,
                self.offset,
                self.shape,
                self.stride,
                False,
                collections.OrderedDict(),
            ),
        )


def write_pt(path: Path, state: dict[str, np.ndarray], *, raw: dict | None = None):
    """Write `state` as ``torch.save`` does (a zip of ``archive/data.pkl``
    and ``archive/data/<key>``). `raw` overrides entries of the archive
    (for broken files)."""
    files = {}
    with _fake_torch() as (rebuild, storages):
        kind = {
            np.dtype("float32"): storages["FloatStorage"],
            np.dtype("int64"): storages["LongStorage"],
            np.dtype("float64"): storages["DoubleStorage"],
        }
        tensors = collections.OrderedDict()
        for i, (name, value) in enumerate(state.items()):
            if isinstance(value, _Tensor):
                tensors[name] = value
                continue
            arr = np.asarray(value, order="C")  # 0-d stays 0-d
            storage = _Storage(str(i), arr.ravel(), kind[arr.dtype])
            tensors[name] = _Tensor(rebuild, storage, arr.shape)
            files[f"archive/data/{i}"] = arr.tobytes()

        class Pickler(pickle.Pickler):
            def persistent_id(self, obj):
                if isinstance(obj, _Storage):
                    return ("storage", obj.cls, obj.key, "cpu", obj.array.size)
                return None

        buf = io.BytesIO()
        Pickler(buf, protocol=2).dump(tensors)
    files["archive/data.pkl"] = buf.getvalue()
    files["archive/version"] = b"3\n"
    files.update(raw or {})
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)


def random_state(template: str, seed: int = 0) -> dict[str, np.ndarray]:
    """A state dict of random weights for `template` (variances positive,
    plus a ``num_batches_tracked`` as PyTorch saves one)."""
    rng = np.random.default_rng(seed)
    slots = _ml.template_slots(template)
    state = {}
    for name, shape in zip(slots["name"], slots["shape"], strict=True):
        if name.endswith("running_var"):
            state[name] = rng.uniform(0.5, 1.5, shape).astype(np.float32)
        else:
            state[name] = (0.1 * rng.standard_normal(shape)).astype(np.float32)
        if name.endswith("running_var"):
            stem = name[: -len("running_var")]
            state[stem + "num_batches_tracked"] = np.array(7, dtype=np.int64)
    return state


def sharpen(template: str, state: dict, annotate) -> dict:
    """The random weights `state`, whose probabilities hardly change, with
    other output layers: each probability swings about its median.
    `annotate` gives the probabilities of a state, a row for each output."""
    p = annotate(state)
    p = p[:, ~np.isnan(p).any(axis=0)].astype(np.float64)
    state = dict(state)
    if template == "phasenet":  # softmax, against the first
        z = np.log(p / p[0])
        outputs = [("out", np.full(len(z), 3 / z[1].std()), np.median(z, axis=1))]
    else:
        z = np.log(p / (1 - p))
        outputs = [
            (layer, 3 / x.std(), np.median(x))
            for layer, x in zip(
                ("conv_d", "pick_convs.0", "pick_convs.1"), z, strict=True
            )
        ]
    for layer, gain, middle in outputs:
        weight, bias = state[f"{layer}.weight"], state[f"{layer}.bias"]
        gain = np.broadcast_to(gain, bias.shape)
        state[f"{layer}.weight"] = (weight.T * gain).T.astype(np.float32)
        state[f"{layer}.bias"] = ((bias - middle) * gain).astype(np.float32)
    return state


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_entry(model: str, template: str, mirror: Path, seed: int = 0) -> dict:
    """Write random weights for `template` into `mirror/<model>/` as SeisBench
    serves them (``synthetic.pt.v1``) and return a registry entry for them,
    like the entry of the model's ``original``."""
    folder = mirror / model
    folder.mkdir(parents=True, exist_ok=True)
    pt = folder / "synthetic.pt.v1"
    write_pt(pt, random_state(template, seed))
    base = dict(_registry.WEIGHTS[(model, "original")])
    base.update(
        version="1",
        template=template,
        files={"pt": (pt.name, sha256(pt))},
        metadata=("synthetic.json.v1", "0" * 64),  # not downloaded
        training_data="none: random weights",
    )
    return base
