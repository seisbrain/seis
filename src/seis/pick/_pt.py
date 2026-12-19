"""
PyTorch state dicts (``.pt`` files) read without PyTorch.

A ``.pt`` file of ``torch.save`` is a zip archive of uncompressed members:
``<root>/data.pkl``, a pickle of the state dict whose tensors refer to raw
storages, and ``<root>/data/<key>``, the storages' bytes. `read_state_dict`
reads it in three steps, each bounded:

1. the archive: its size, its number of members, and members stored
   uncompressed, as ``torch.save`` writes them;
2. the pickle's opcodes, listed without running them (`pickletools`): only
   the opcodes of a state dict are allowed (no extension codes, no object
   construction but ``REDUCE``) and memo indices stay below the pickle's
   length, which bounds its number of opcodes;
3. the pickle, by an unpickler that builds nothing but ordered dicts and
   numpy arrays: any other global (a class, a function, a module) is refused,
   so reading a file runs no code from it. An ordered dict is made empty and
   takes no state but ``_metadata``, so what the pickle builds grows with its
   length only, and the pickle is small. Every offset, size and stride is
   checked against its storage, and the arrays made against a budget, before
   an array is made.

Messages name no value of the pickle: its objects can share parts, and
printing them can be exponentially long.
"""

from __future__ import annotations

import collections
import io
import os
import pickle
import pickletools
import zipfile
from pathlib import Path

import numpy as np

#: torch's storage classes and their numpy types, little-endian as
#: ``torch.save`` writes them on every host seis builds for (a file says so
#: in its ``byteorder`` member, which older files lack).
_STORAGES = {
    "FloatStorage": "<f4",
    "DoubleStorage": "<f8",
    "HalfStorage": "<f2",
    "LongStorage": "<i8",
    "IntStorage": "<i4",
    "BoolStorage": "|b1",
}
#: The arrays' types: the same in the host's byte order.
_DTYPES = frozenset(np.dtype(t).newbyteorder("=") for t in _STORAGES.values())

#: The opcodes of a state dict's pickle (``torch.save`` writes protocol 2;
#: the protocol 0 forms of the same operations are allowed too).
_OPCODES = frozenset(
    {
        "PROTO", "FRAME", "STOP", "MARK",
        "GLOBAL", "STACK_GLOBAL", "REDUCE", "BUILD", "BINPERSID",
        "EMPTY_DICT", "DICT", "SETITEM", "SETITEMS",
        "EMPTY_LIST", "LIST", "APPEND", "APPENDS",
        "EMPTY_TUPLE", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3",
        "PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE", "GET", "BINGET", "LONG_BINGET",
        "NONE", "NEWTRUE", "NEWFALSE",
        "INT", "BININT", "BININT1", "BININT2", "LONG1", "BINFLOAT",
        "STRING", "BINUNICODE", "SHORT_BINUNICODE",
    }
)  # fmt: skip
_MEMO = frozenset({"PUT", "BINPUT", "LONG_BINPUT", "GET", "BINGET", "LONG_BINGET"})

#: Largest archive, ``data.pkl``, storages and arrays in all (bytes),
#: members of an archive and dimensions of a tensor: far above any picker's
#: (SeisBench's largest are 1.6 MB, 36 kB, 2 MB, 251 and 3).
MAX_ARCHIVE = 16 << 20
MAX_PICKLE = 1 << 20
MAX_STORAGE = 512 << 20
MAX_MEMBERS = 4096
MAX_DIMS = 32


class _Storage:
    """A storage class named in the pickle; no pickle can change it."""

    __slots__ = ("dtype",)

    def __init__(self, name: str):
        self.dtype = np.dtype(_STORAGES[name])

    def __setstate__(self, state):
        raise ValueError("refused to set the state of a storage class")


class _OrderedDict(collections.OrderedDict):
    """torch's ordered dicts, whose only state is a module's ``_metadata``
    (dropped)."""

    def __setstate__(self, state):
        if not (isinstance(state, dict) and set(state) <= {"_metadata"}):
            raise ValueError("an ordered dict with a state other than _metadata")


def _ints(value, what: str) -> tuple[int, ...]:
    if not (
        isinstance(value, tuple)
        and len(value) <= MAX_DIMS
        and all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value
        )
    ):
        raise ValueError(
            f"a tensor's {what} is not a tuple of at most {MAX_DIMS} counts"
        )
    return value


def _tensor(storage, offset, size, stride, budget: list[int]) -> np.ndarray:
    """``torch._utils._rebuild_tensor_v2``: the tensor as a numpy array,
    copied out of its storage after checking that it lies inside it and
    that its bytes fit the remaining `budget` (``[bytes]``, decreased)."""
    if not (
        isinstance(storage, np.ndarray)
        and storage.ndim == 1
        and storage.flags.c_contiguous
    ):
        raise ValueError("a tensor without a storage")
    size, stride = _ints(size, "size"), _ints(stride, "stride")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError("a tensor's offset is not a count")
    if len(size) != len(stride):
        raise ValueError(
            f"a tensor of {len(size)} dimensions has {len(stride)} strides"
        )
    nbytes = storage.dtype.itemsize
    for n in size:  # checked as it grows, before any number grows large
        nbytes *= n
        if nbytes > budget[0]:
            raise ValueError(f"a tensor larger than the {budget[0]} bytes left")
    count = nbytes // storage.dtype.itemsize
    budget[0] -= nbytes
    if count == 0:
        return np.zeros(size, dtype=storage.dtype.newbyteorder("="))
    last = offset + sum((n - 1) * s for n, s in zip(size, stride, strict=True))
    if last >= storage.size:
        raise ValueError(f"a tensor reaches past its storage of {storage.size} values")
    item = storage.dtype.itemsize
    view = np.lib.stride_tricks.as_strided(
        storage[offset:], shape=size, strides=[s * item for s in stride]
    )
    return view.astype(storage.dtype.newbyteorder("="))  # a copy


def _check_opcodes(name: str, data: bytes) -> None:
    """Refuse a pickle with any opcode a state dict does not need, or a memo
    index past its length (each opcode takes a byte at least), without
    running it; the opcodes are read one at a time and not kept."""
    ops = pickletools.genops(data)
    while True:
        try:
            op, arg, _ = next(ops)
        except StopIteration:
            return
        except Exception as e:
            raise ValueError(f"{name}: not a pickled state dict: {e}") from e
        if op.name not in _OPCODES:
            raise ValueError(f"{name}: refused the pickle opcode {op.name}")
        if op.name in _MEMO and not (isinstance(arg, int) and 0 <= arg < len(data)):
            raise ValueError(f"{name}: a memo index past the pickle")


def read_state_dict(source: str | os.PathLike | bytes) -> dict[str, np.ndarray]:
    """
    The tensors of the PyTorch state dict in `source` (a path, or the
    file's bytes), as numpy arrays by name.

    Raises
    ------
    ValueError
        The file is not a zip archive of one pickled dict of tensors within
        the limits above, or the pickle holds an opcode or names a global
        other than those of an ordered dict, a tensor or a storage.
    """
    name = "the state dict" if isinstance(source, bytes) else str(source)
    try:
        if isinstance(source, bytes):
            size = len(source)
            file = io.BytesIO(source)
        else:
            size = Path(source).stat().st_size
            file = source
        if size > MAX_ARCHIVE:
            raise ValueError(f"{name} is too large ({size} bytes)")
        zf = zipfile.ZipFile(file)
    except (zipfile.BadZipFile, OSError) as e:
        raise ValueError(f"{name} is not a PyTorch zip archive: {e}") from e
    with zf:
        members = zf.infolist()
        if len(members) > MAX_MEMBERS:
            raise ValueError(f"{name} has {len(members)} members")
        if any(m.compress_type != zipfile.ZIP_STORED for m in members):
            raise ValueError(f"{name} has compressed members")
        pickles = [m.filename for m in members if m.filename.endswith("data.pkl")]
        if len(pickles) != 1 or pickles[0].count("/") != 1:
            raise ValueError(f"{name} holds no single <root>/data.pkl")
        root = pickles[0][: -len("data.pkl")]
        order = f"{root}byteorder"
        if order in zf.namelist() and zf.read(order) != b"little":
            raise ValueError(f"{name} is not little-endian")
        storages: dict[str, np.ndarray] = {}
        budget = [MAX_STORAGE]  # bytes of storages and arrays left

        def read(member: str, limit: int) -> bytes:
            try:
                info = zf.getinfo(member)
            except KeyError as e:
                raise ValueError(f"{name} has no {member}") from e
            if info.file_size > limit:
                raise ValueError(
                    f"{name}: {member} is too large ({info.file_size} bytes)"
                )
            return zf.read(info)

        # functions of this call only: a pickle can set their attributes
        def tensor(storage, offset, size, stride, *_rest):
            return _tensor(storage, offset, size, stride, budget)

        def ordered_dict():
            return _OrderedDict()

        class Restricted(pickle.Unpickler):
            def find_class(self, module, cls):
                if (module, cls) == ("collections", "OrderedDict"):
                    return ordered_dict
                if (module, cls) == ("torch._utils", "_rebuild_tensor_v2"):
                    return tensor
                if module == "torch" and cls in _STORAGES:
                    return _Storage(cls)
                raise ValueError(f"{name}: refused to load {module[:80]}.{cls[:80]}")

            def persistent_load(self, pid):
                if not (
                    isinstance(pid, tuple)
                    and len(pid) == 5
                    and pid[0] == "storage"
                    and isinstance(pid[1], _Storage)
                    and isinstance(pid[2], str)
                    and pid[2].isdigit()
                ):
                    raise ValueError(
                        f"{name}: a persistent id that is not a storage's "
                        f"({type(pid).__name__})"
                    )
                dtype, key = pid[1].dtype, pid[2]
                if key in storages:  # torch shares storages between tensors
                    if storages[key].dtype != dtype:
                        raise ValueError(f"{name}: storage {key} has two types")
                    return storages[key]
                raw = read(f"{root}data/{key}", budget[0])
                budget[0] -= len(raw)
                if len(raw) % dtype.itemsize:
                    raise ValueError(f"{name}: storage {key} is not whole values")
                storages[key] = np.frombuffer(raw, dtype=dtype)
                return storages[key]

        data = read(pickles[0], MAX_PICKLE)
        _check_opcodes(name, data)
        try:
            state = Restricted(io.BytesIO(data)).load()
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"{name}: not a pickled state dict: {e}") from e
    if not isinstance(state, dict) or not all(
        isinstance(k, str) and isinstance(v, np.ndarray) for k, v in state.items()
    ):
        raise ValueError(f"{name} is not a dict of tensors by name")
    assert all(v.dtype in _DTYPES for v in state.values())  # storages' types
    return dict(state)
