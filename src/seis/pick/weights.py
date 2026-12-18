"""
The pretrained weights of `seis.pick.model_pick` and its siblings.

The weights are SeisBench's (Woollam et al., 2022) for PhaseNet and
EQTransformer: the originals of their authors, converted by SeisBench (MIT),
and the models SeisBench and others trained on public datasets. seis bundles
none of them. On first use a weight's file (``<weights>.pt.v<N>``) is
downloaded from SeisBench's host, or its mirror, into the cache, checked
against the SHA-256 that seis pins for it, and read without PyTorch into the
network seis ships for the architecture. All else seis needs of a weight
(its inputs, outputs and defaults) is in seis, taken from SeisBench's
metadata file, which seis does not download.

The cache is ``~/.cache/seis/models`` (``$XDG_CACHE_HOME/seis/models``
where that is set), or ``$SEIS_CACHE/models`` when ``SEIS_CACHE`` is set.
Its files are written as any other file, readable as the umask allows, so
one cache can serve several users. Offline, put the file there yourself:
the error names it, where to get it, and where it goes.

```python
from seis import pick

pick.weights.available()                         # every weight, and which are cached
pick.weights.info("phasenet", "stead")           # licence, training data, citations
pick.weights.fetch("eqtransformer", "original")  # download now, for later offline use
```
"""

from __future__ import annotations

import functools
import hashlib
import http.client
import os
import urllib.error
import urllib.request
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd

from seis._seis import common as _common
from seis.pick import _registry

MODELS = MappingProxyType({"phasenet": "original", "eqtransformer": "original"})
"""The models, each with the weights it uses unless told otherwise."""

#: Generic, so that no download identifies its user.
_USER_AGENT = "seis"
_TIMEOUT = 60.0
_CHUNK = 1 << 16
#: Larger than any picker's weights (bytes), as `seis.pick._pt` reads them.
_MAX_DOWNLOAD = 16 << 20


def cache_dir() -> Path:
    """
    The directory weights are cached in.

    Returns
    -------
    pathlib.Path
        ``$SEIS_CACHE/models`` when the environment variable ``SEIS_CACHE``
        is set, else ``$XDG_CACHE_HOME/seis/models``, else
        ``~/.cache/seis/models``. It need not exist yet.
    """
    root = os.environ.get("SEIS_CACHE")
    if root:
        return Path(root).expanduser() / "models"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "seis" / "models"


def _entry(model: str, weights: str | None) -> tuple[str, str, dict[str, Any]]:
    """The registry entry of ``(model, weights)``; ``ValueError`` naming the
    choices for anything else."""
    if not isinstance(model, str) or model not in MODELS:
        raise ValueError(f"unknown model {model!r}; use one of {sorted(MODELS)}")
    name = MODELS[model] if weights is None else weights
    if not isinstance(name, str):
        raise ValueError(f"weights must be a name of weights, got {name!r}")
    entry = _registry.WEIGHTS.get((model, name))
    if entry is None:
        known = sorted(w for m, w in _registry.WEIGHTS if m == model)
        why = _registry.EXCLUDED.get((model, name))
        reason = f" (not supported: {why})" if why else ""
        raise ValueError(
            f"unknown weights {name!r} of {model}{reason}; use one of {known}"
        )
    return model, name, entry


def _directory(model: str, weights: str, entry: dict[str, Any]) -> Path:
    """Each weight's file in a directory of its own."""
    return cache_dir() / model / f"{weights}.v{entry['version']}"


def _read(path: Path) -> bytes:
    """A cached file's bytes, read at once and at most `_MAX_DOWNLOAD`."""
    with path.open("rb") as f:
        data = f.read(_MAX_DOWNLOAD + 1)
    if len(data) > _MAX_DOWNLOAD:
        raise OSError(
            f"{path} is larger than {_MAX_DOWNLOAD} bytes: it is not the file "
            "seis pins; delete it to download it again"
        )
    return data


class _Redirects(urllib.request.HTTPRedirectHandler):
    """Redirects followed without reading their bodies, which urllib would
    read whole, whatever their size."""

    def http_error_302(self, req, fp, code, msg, headers):
        fp.close()
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


_OPENER = urllib.request.build_opener(_Redirects)


def _cached(directory: Path, entry: dict[str, Any]) -> bool:
    return all((directory / name).is_file() for name, _ in entry["files"].values())


def _download(url: str, dest: Path, sha256: str) -> None:
    """Download `url` into memory (it is small) and write it to `dest`
    atomically, only if its SHA-256 is `sha256`."""
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    data = bytearray()
    with _OPENER.open(request, timeout=_TIMEOUT) as response:
        while block := response.read(_CHUNK):
            data += block
            if len(data) > _MAX_DOWNLOAD:
                raise OSError(f"{url} is larger than {_MAX_DOWNLOAD} bytes")
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise OSError(f"{url} has SHA-256 {digest}, not the {sha256} seis pins")
    _common.write_file(dest, data)


def fetch(model: str, weights: str | None = None) -> Path:
    """
    Download a weight into the cache, unless it is there already.

    Parameters
    ----------
    model : str
        ``"phasenet"`` or ``"eqtransformer"``.
    weights : str, optional
        The weights' name (`available()`); `MODELS` gives each model's
        default.

    Returns
    -------
    pathlib.Path
        The directory holding the weight's file.

    Raises
    ------
    ValueError
        For an unknown model or weight.
    OSError
        When the file cannot be downloaded from SeisBench's host or its
        mirror (offline, say), or a cached or downloaded file is not the one
        seis pins (its SHA-256 differs). The message names the file, where
        to download it and where to put it.

    Examples
    --------
    ```python
    from seis import pick

    pick.weights.fetch("phasenet", "instance")
    ```
    """
    model, name, entry = _entry(model, weights)
    directory = _directory(model, name, entry)
    directory.mkdir(parents=True, exist_ok=True)
    failed = []
    for file, sha256 in entry["files"].values():
        dest = directory / file
        if dest.is_file():
            if hashlib.sha256(_read(dest)).hexdigest() == sha256:
                continue
            raise OSError(
                f"{dest} is not the file seis pins (SHA-256 {sha256}); delete it "
                "to download it again"
            )
        urls = [f"{root}{model}/{file}" for root in _registry.URLS]
        errors = []
        for url in urls:
            try:
                _download(url, dest, sha256)
                break
            except (OSError, urllib.error.URLError, http.client.HTTPException) as e:
                errors.append(f"{url}: {e}")
        else:
            failed.append((file, urls[0], errors))
    if failed:
        raise OSError(
            f"cannot download the {model} weights {name!r}:\n"
            + "".join(f"  {e}\n" for _, _, errors in failed for e in errors)
            + f"Download it and put it in {directory}/:\n"
            + "\n".join(f"  {url}" for _, url, _ in failed)
        )
    return directory


def available() -> pd.DataFrame:
    """
    The weights seis can run.

    Returns
    -------
    pandas.DataFrame
        One row per weight: ``model``, ``weights`` (its name),
        ``version``, ``sampling_rate`` (Hz), ``component_order``,
        ``training_data``, ``licence`` and ``cached`` (whether its file is
        in the cache).

    Examples
    --------
    ```python
    from seis import pick

    pick.weights.available().query("model == 'eqtransformer'")
    ```
    """
    rows = []
    for (model, name), e in _registry.WEIGHTS.items():
        rows.append(
            {
                "model": model,
                "weights": name,
                "version": e["version"],
                "sampling_rate": e["sampling_rate"],
                "component_order": e["component_order"],
                "training_data": e["training_data"],
                "licence": e["licence"],
                "cached": _cached(_directory(model, name, e), e),
            }
        )
    return pd.DataFrame(rows)


def info(model: str, weights: str | None = None) -> dict[str, Any]:
    """
    What a weight is: its licence, training data, citations and defaults.

    Parameters
    ----------
    model : str
        ``"phasenet"`` or ``"eqtransformer"``.
    weights : str, optional
        The weights' name (`available()`); `MODELS` gives each model's
        default.

    Returns
    -------
    dict
        ``model``, ``weights``, ``version``; ``licence`` and
        ``training_data`` (text); ``citations``, the keys of
        `seis.citations` to cite when using the weight (the model's paper,
        SeisBench's and the training data's); the model's inputs and
        outputs: ``component_order``, ``sampling_rate`` (Hz),
        ``window`` (s), ``labels`` (the classes of its probabilities, in
        order); ``defaults``, the keywords of `seis.pick.model_pick()` and
        its siblings as SeisBench sets them for the weight (``overlap``
        and ``blinding`` in s); ``files``, the file seis downloads and its
        SHA-256; ``directory``, where it is cached, and ``cached``.

    Examples
    --------
    ```python
    from seis import pick

    pick.weights.info("phasenet", "stead")["citations"]
    ```
    """
    model, name, e = _entry(model, weights)
    directory = _directory(model, name, e)
    return {
        "model": model,
        "weights": name,
        "version": e["version"],
        "licence": e["licence"],
        "training_data": e["training_data"],
        "citations": e["citations"],
        "component_order": e["component_order"],
        "sampling_rate": e["sampling_rate"],
        "window": e["in_samples"] / e["sampling_rate"],
        "labels": e["labels"],
        "defaults": dict(e["defaults"]),
        "files": dict(e["files"]),
        "directory": directory,
        "cached": _cached(directory, e),
    }


@functools.lru_cache(maxsize=8)
def _network(model: str, weights: str):
    """The network of a weight, built once per process."""
    from seis._seis import ml as _ml
    from seis.pick._pt import read_state_dict

    _, name, e = _entry(model, weights)
    file, sha256 = e["files"]["pt"]
    path = fetch(model, name) / file
    data = _read(path)  # checked and read as one, whatever changes the file
    if hashlib.sha256(data).hexdigest() != sha256:
        raise OSError(f"{path} changed: it is not the file seis pins any more")
    state = read_state_dict(data)
    names = [k for k in state if not k.endswith("num_batches_tracked")]
    return _ml.Network(e["template"], names, [state[k] for k in names])


__all__ = ["MODELS", "available", "cache_dir", "fetch", "info"]
