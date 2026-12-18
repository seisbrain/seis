"""
Write ``src/seis/pick/_registry.py``: the pretrained weights of
`seis.pick.model_pick` and its siblings, from SeisBench's own files.

For each supported weight of SeisBench's PhaseNet and EQTransformer (the
latest version on SeisBench's host), the registry records where SeisBench
serves its weights file and its SHA-256, the graph template of seis-ml it
fills, the model's inputs and outputs (components, rate, window,
normalisation, filter, labels) and SeisBench's defaults for annotating and
picking, all as SeisBench computes them from its metadata file (JSON),
whose SHA-256 is recorded too. seis downloads the weights file only: all it
needs of the metadata is in the registry, and the oracle tests check that
the two agree. Licences, training data and
citations are written here by hand, from the weights' docstrings.

Run with SeisBench 0.13.0 and PyTorch 2.6 or newer (CPU) installed, with
``SEISBENCH_CACHE_ROOT`` set to an empty directory of its own (SeisBench
downloads the weights there): ``python -I scripts/ml_registry.py``. No
weight is copied into seis.

SeisBench reads each weight with ``torch.load``, which since PyTorch 2.6
unpickles with ``weights_only=True`` (PyTorch's restricted unpickler). A
file the registry pins already is checked against its pin before SeisBench
reads it; a new file is read before it has a pin, so review the hashes the
script prints for new weights.
"""

from __future__ import annotations

import hashlib
import importlib.util
import pprint
import sys
from pathlib import Path

import seisbench
import seisbench.models as sbm
import torch

OUT = Path(__file__).resolve().parents[1] / "src" / "seis" / "pick" / "_registry.py"

#: Weights left out: another architecture than the templates.
EXCLUDED = {
    ("phasenet", "jma_wc"): "PhaseNetWC: twice the filters (filter_factor=2)",
    ("phasenet", "obs"): "four components (Z12H) with a hydrophone filter",
    ("eqtransformer", "obs"): "four components (Z12H) with a hydrophone filter",
}

SEISBENCH = ("woollam2022seisbench", "munchmeyer2022picker")
UNSTATED = (
    "none stated in SeisBench's metadata for the weights; seis downloads them "
    "from SeisBench and does not redistribute them"
)

#: Licences of weights that are not the originals, where their authors state
#: one.
LICENCES = {
    ("phasenet", "phasenet_sn"): (
        "CC BY 4.0: the model is in its authors' archive (Suzuki et al., "
        "doi:10.5281/zenodo.13854225); seis downloads SeisBench's copy and does "
        "not redistribute it"
    ),
}

#: Weight name: (training data, its citations, the weight's licence).
TRAINING = {
    "aq2009": ("AQ2009, the 2009 L'Aquila sequence (INGV)", ("bagagli2023aq2009",)),
    "diting": ("DiTing, a Chinese benchmark dataset", ("zhu2023ustcpickers",)),
    "ethz": ("ETHZ, Swiss Seismological Service picks", ()),
    "geofon": ("GEOFON, global teleseismic and regional picks", ()),
    "instance": ("INSTANCE, the Italian dataset", ("michelini2021instance",)),
    "iquique": (
        "Iquique, aftershocks of the 2014 Iquique earthquake",
        ("woollam2019iquique",),
    ),
    "jma": ("Japan Meteorological Agency picks", ("naoi2024jma",)),
    "lendb": ("LenDB, local earthquakes worldwide", ("magrini2020lendb",)),
    "neic": ("NEIC, global picks of the USGS", ("yeck2020neic",)),
    "phasenet_sn": ("S-net offshore Japan and land stations", ("suzuki2025snet",)),
    "pisdl": ("induced seismicity from several regions", ("heuel2025pisdl",)),
    "scedc": ("SCEDC, Southern California picks", ("scedc2013",)),
    "stead": ("STEAD, the Stanford Earthquake Dataset", ("mousavi2019stead",)),
    "volpick": ("volcano-tectonic and long-period earthquakes", ("zhong2024volpick",)),
}

ORIGINALS = {
    ("phasenet", "original"): (
        "Northern California picks (NCEDC)",
        ("zhu2019phasenet", "ncedc2014"),
        "MIT (the original PhaseNet, AI4EPS/PhaseNet); converted to SeisBench by "
        "J. Münchmeyer, S. Lapins, Y. Zhong and J. Zhu",
    ),
    ("eqtransformer", "original"): (
        "STEAD, the Stanford Earthquake Dataset",
        ("mousavi2020eqtransformer", "mousavi2019stead"),
        "MIT (the original conservative EQTransformer, smousavi05/EQTransformer); "
        "converted to SeisBench by J. Münchmeyer and C. Chamberlain",
    ),
    ("eqtransformer", "original_nonconservative"): (
        "STEAD, the Stanford Earthquake Dataset",
        ("mousavi2020eqtransformer", "mousavi2019stead"),
        "MIT (the original non-conservative EQTransformer, "
        "smousavi05/EQTransformer); converted to SeisBench by C. Chamberlain and "
        "J. Münchmeyer",
    ),
}

MODELS = {"phasenet": sbm.PhaseNet, "eqtransformer": sbm.EQTransformer}
PAPERS = {"phasenet": "zhu2019phasenet", "eqtransformer": "mousavi2020eqtransformer"}


def template(model: str, m) -> str:
    if model == "phasenet":
        assert m.kernel_size == 7 and m.in_channels == 3 and m.classes == 3
        return "phasenet"
    if m.original_compatible == "conservative":
        assert m.lstm_blocks == 3
        return "eqtransformer_conservative"
    if m.original_compatible == "non-conservative":
        assert m.lstm_blocks == 2
        return "eqtransformer_nonconservative"
    assert not m.original_compatible and m.lstm_blocks == 3
    return "eqtransformer"


def pinned() -> dict:
    """The weights the registry pins now (none before its first run)."""
    if not OUT.is_file():
        return {}
    spec = importlib.util.spec_from_file_location("_registry", OUT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WEIGHTS


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_pins(cls, name: str, old: dict | None) -> None:
    """Refuse cached files that differ from the registry's pins, before
    SeisBench reads them."""
    if old is None:
        return
    pt, js = cls._pretrained_path(name, old["version"])
    for path, (_, pin) in ((js, old["metadata"]), (pt, old["files"]["pt"])):
        if path.is_file():
            assert sha256(path) == pin, f"{path} is not pinned"


def entry(model: str, name: str, old: dict | None) -> dict:
    cls = MODELS[model]
    check_pins(cls, name, old)
    m = cls.from_pretrained(name)
    version = m.weights_version
    pt, js = cls._pretrained_path(name, version)
    files = {"pt": (pt.name, sha256(pt))}
    metadata = (js.name, sha256(js))
    if old is not None and old["version"] == str(version):
        same = files == old["files"] and metadata == old["metadata"]
        assert same, f"{model} {name}: the files changed"
    return {
        "version": str(version),
        "files": files,
        "metadata": metadata,
        **config(model, name, m),
    }


def config(model: str, name: str, m) -> dict:
    """The registry's entry for SeisBench's model `m` of weights `name`, but
    its files: what seis takes from SeisBench's metadata file."""
    args = {k: v[1] for k, v in m._annotate_args.items()}
    args.update(m.default_args)
    rate = float(m.sampling_rate)
    labels = tuple(m.labels)
    phases = [p for p in labels if p in "PS"]
    thresholds = {
        f"{p.lower()}_threshold": float(args.get(f"{p}_threshold", args["*_threshold"]))
        for p in phases
    }
    if model == "eqtransformer":
        thresholds["detection_threshold"] = float(args["detection_threshold"])
    overlap = args["overlap"]
    if overlap < 1:
        overlap = int(overlap * m.in_samples)
    filt = None
    if m.filter_args is not None:
        assert m.filter_args in (["bandpass"], ("bandpass",)), m.filter_args
        k = m.filter_kwargs
        filt = (
            float(k["freqmin"]),
            float(k["freqmax"]),
            int(k["corners"]),
            bool(k["zerophase"]),
        )
    assert not getattr(m, "norm_detrend", False)
    assert not getattr(m, "norm_amp_per_comp", False)
    if (model, name) in ORIGINALS:
        data, data_cites, licence = ORIGINALS[(model, name)]
    else:
        data, data_cites = TRAINING[name]
        licence = LICENCES.get((model, name), UNSTATED)
    cites = tuple(dict.fromkeys((PAPERS[model], *SEISBENCH, *data_cites)))
    return {
        "template": template(model, m),
        "labels": labels,
        "component_order": m.component_order,
        "sampling_rate": rate,
        "in_samples": int(m.in_samples),
        "norm": m.norm,
        "norm_axes": "window" if model == "eqtransformer" else "channel",
        "taper": model == "eqtransformer",
        "filter": filt,
        "defaults": {
            **thresholds,
            "overlap": overlap / rate,
            "blinding": (args["blinding"][0] / rate, args["blinding"][1] / rate),
            "stacking": args["stacking"],
            "batch_size": int(args["batch_size"]),
            "strict": bool(args["strict"]),
            "flexible_horizontal_components": bool(
                args["flexible_horizontal_components"]
            ),
            "zerophase_resample": bool(args["zerophase_resample"]),
        },
        "training_data": data,
        "licence": licence,
        "citations": cites,
    }


def main():
    assert seisbench.__version__ == "0.13.0", seisbench.__version__
    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    assert (major, minor) >= (2, 6), f"torch {torch.__version__}: weights_only"
    old = pinned()
    weights = {}
    for model, cls in MODELS.items():
        for name in sorted(cls.list_pretrained(remote=True)):
            if (model, name) in EXCLUDED:
                continue
            e = weights[(model, name)] = entry(model, name, old.get((model, name)))
            new = "" if (model, name) in old else " (new: review its hashes)"
            print(model, name, e["version"], e["files"], new, flush=True)
    urls = (seisbench.remote_model_root, seisbench.backup_remote_root + "models/v3/")
    text = (
        '"""The pretrained weights of the deep-learning pickers (generated by\n'
        "``scripts/ml_registry.py`` from SeisBench "
        f"{seisbench.__version__}; do not edit).\n\n"
        "``URLS``: SeisBench's host and its mirror, each followed by\n"
        "``<model>/<file>``. ``WEIGHTS``: by ``(model, weights)``, the file seis\n"
        "downloads (name and SHA-256), SeisBench's metadata file the entry is\n"
        "computed from (``metadata``: name and SHA-256; not downloaded), the\n"
        "graph template, the model's inputs and outputs, SeisBench's defaults\n"
        "(seconds for ``overlap`` and ``blinding``), and the training data,\n"
        "licence and citations. ``EXCLUDED``: SeisBench's weights that need\n"
        'another architecture.\n"""\n\n'
        f"URLS = {pprint.pformat(urls, width=80)}\n\n"
        f"WEIGHTS = {pprint.pformat(weights, width=80, sort_dicts=False)}\n\n"
        f"EXCLUDED = {pprint.pformat(EXCLUDED, width=80)}\n"
    )
    OUT.write_text(text)
    print("wrote", OUT, len(weights), "weights", file=sys.stderr)


if __name__ == "__main__":
    main()
