"""
PyTorch state dicts (``.pt`` files) read without PyTorch.

A ``.pt`` file of ``torch.save`` is a zip archive: ``<root>/data.pkl``, a
pickle of the state dict whose tensors refer to raw storages, and
``<root>/data/<key>``, the storages' bytes. The pickle is read by an unpickler
that builds nothing but ordered dicts and numpy arrays: any other global (a
class, a function, a module) is refused, so reading a file runs no code from
it.
"""

from __future__ import annotations

import collections
import io
import pickle
import zipfile

import numpy as np

#: torch's storage classes and their numpy types, little-endian as
#: ``torch.save`` writes them on every host seis builds for.
_STORAGES = {
    "FloatStorage": "<f4",
    "DoubleStorage": "<f8",
    "HalfStorage": "<f2",
    "LongStorage": "<i8",
    "IntStorage": "<i4",
    "BoolStorage": "|b1",
}


def _tensor(storage, offset, size, stride, *_rest) -> np.ndarray:
    """``torch._utils._rebuild_tensor_v2``: the tensor as a numpy array,
    copied out of its storage after checking that it lies inside it."""
    dtype = storage.dtype
    if 0 in size:
        return np.zeros(size, dtype.newbyteorder("="))
    last = offset + sum((n - 1) * s for n, s in zip(size, stride, strict=True))
    if min((offset, *size, *stride)) < 0 or last >= storage.size:
        raise ValueError(f"a tensor reaches past its storage of {storage.size} values")
    strides = [s * dtype.itemsize for s in stride]
    view = np.ndarray(size, dtype, storage, offset * dtype.itemsize, strides)
    return view.astype(dtype.newbyteorder("="))  # a copy


class _Unpickler(pickle.Unpickler):
    """Reads the ``data.pkl`` of an archive."""

    def __init__(self, archive: zipfile.ZipFile):
        pickles = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        if len(pickles) != 1:
            raise ValueError("no single <root>/data.pkl")
        super().__init__(io.BytesIO(archive.read(pickles[0])))
        self._archive = archive
        self._storages = pickles[0].removesuffix(".pkl")

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _tensor
        if module == "torch" and name in _STORAGES:
            return _STORAGES[name]
        raise ValueError(f"refused to load {module}.{name}")

    def persistent_load(self, pid):
        _, dtype, key, *_ = pid  # ("storage", type, key, device, values)
        return np.frombuffer(self._archive.read(f"{self._storages}/{key}"), dtype)


def read_state_dict(data: bytes) -> dict[str, np.ndarray]:
    """
    The tensors of the PyTorch state dict in `data`, the bytes of its file, as
    numpy arrays by name.

    Raises
    ------
    ValueError
        The bytes are not a zip archive of one pickled dict of tensors, or the
        pickle names a global other than those of an ordered dict, a tensor or
        a storage.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            state = _Unpickler(archive).load()
        if not isinstance(state, dict) or not all(
            isinstance(k, str) and isinstance(v, np.ndarray) for k, v in state.items()
        ):
            raise ValueError("not a dict of tensors by name")
    except Exception as e:
        raise ValueError(f"the weights are not a PyTorch state dict: {e}") from e
    return dict(state)
