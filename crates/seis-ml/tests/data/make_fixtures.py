"""
Write the fixtures of seis-ml's differential tests (in this directory).

``seisbench_cases.txt``: messy synthetic streams, annotated and classified by
SeisBench 0.13.0 itself with stand-in networks instead of trained ones, so
that no weight is involved: ``y = x**2 / (1 + x**2)`` of input channel
``k % channels`` for class ``k`` (exact float32 operations, so the network
adds no rounding of its own). Window lengths are shortened to keep the files
small; everything else (merging, filters, resampling, sanitising, grouping,
slicing, windows, normalisation, blinding, stacking, trimming, triggers) is
SeisBench's and ObsPy's code. ``npsort_cases.rs``: the order numpy 2.5 sorts
object arrays in (see ``src/npsort.rs``). ``network_cases.txt``: PyTorch's
output of each SeisBench network of the graph templates (``../templates``),
with synthetic weights (``template::tests::synthetic_weights``) on synthetic windows, every
``STRIDE``-th sample. ``torch_sums.txt``: PyTorch's float32 sum and mean of
rows (``annotate::torch_sum``).

Run with SeisBench 0.13.0, PyTorch (CPU), ObsPy and onnx installed:
``python -I make_fixtures.py``.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import obspy
import onnx
import seisbench
import seisbench.models as sbm
import torch

HERE = Path(__file__).resolve().parent
T0 = obspy.UTCDateTime("2021-03-04T05:06:07")
DTYPES = {np.dtype("float64"): 12, np.dtype("float32"): 11, np.dtype("int32"): 5}


class FakePhaseNet(sbm.PhaseNet):
    def forward(self, x, logits=False):
        y = x * x
        return y / (1 + y)


class FakeEQTransformer(sbm.EQTransformer):
    def forward(self, x, logits=False):
        y = x * x
        y = y / (1 + y)
        return y[:, 0], y[:, 1], y[:, 2]


def f32(x) -> str:
    return " ".join(np.format_float_positional(np.float32(v), unique=True) if np.isfinite(v) else str(float(v)) for v in x)


def f64(x) -> str:
    return " ".join(repr(float(v)) for v in x)


def tr(sta, cha, start, n, sr=100.0, *, dtype=np.float64, rng, net="XX", loc="", scale=1000.0, nan=None):
    data = np.round(rng.normal(0.0, scale, n), 1)
    # A few large arrivals so that triggers fire.
    for k in range(0, n, max(n // 3, 1)):
        data[k : k + 5] *= 20.0
    if nan is not None:
        data[nan] = np.nan
    data = data.astype(dtype) if dtype != np.int32 else np.round(data).astype(np.int32)
    return obspy.Trace(
        data, {"network": net, "station": sta, "location": loc, "channel": cha, "starttime": T0 + start, "sampling_rate": sr}
    )


def model(kind, **attrs):
    m = FakePhaseNet(phases="NPS") if kind == "phasenet" else FakeEQTransformer()
    order = attrs.pop("component_order", None)
    if order is not None:
        m._component_order = order
    for k, v in attrs.items():
        setattr(m, k, v)
    m.pred_sample = (0, m.in_samples)
    return m.eval()


def cases():
    """(name, model kind, model attributes, annotate arguments, traces)."""
    rng = np.random.default_rng(42)
    pn = dict(in_samples=101, sampling_rate=100)
    eqt = dict(in_samples=120, sampling_rate=100)
    base = dict(overlap=50, blinding=(10, 10), stacking="avg", batch_size=4)
    ebase = dict(overlap=60, blinding=(10, 10), stacking="max", batch_size=4)
    out = []
    z = lambda *a, **k: tr(*a, rng=rng, **k)  # noqa: E731

    out.append(("clean", "phasenet", pn, base, [z("A", c, 0, 300) for c in "HHZ HHN HHE".split()]))
    out.append(
        (
            "fractional_int32",
            "phasenet",
            pn,
            base,
            [z("A", "HHZ", 0.0033, 400, dtype=np.int32), z("A", "HHN", 0.5071, 350, dtype=np.int32), z("A", "HHE", 0.0, 300, dtype=np.int32)],
        )
    )
    out.append(
        (
            "gaps",
            "phasenet",
            pn,
            {**base, "blinding": (0, 0)},
            [
                z("A", "HHZ", 0, 150),
                z("A", "HHZ", 2.0, 200),
                z("A", "HHN", 0, 250),
                z("A", "HHE", 0, 250),
                z("A", "HHN", 3.0, 100),
                z("A", "HHE", 3.0, 100),
                z("A", "HHZ", 6.0, 50),
                z("A", "HHN", 6.2, 40),
            ],
        )
    )
    zz = z("A", "HHZ", 0, 300)
    nn = z("A", "HHN", 0, 300)
    clash = nn.copy()
    clash.stats.starttime += 1.0
    clash.data = clash.data * 2 + 1
    out.append(("overlaps", "phasenet", pn, base, [zz, zz.slice(T0 + 1.0, T0 + 2.5).copy(), nn, clash, z("A", "HHE", 0, 300)]))
    out.append(("missing", "phasenet", pn, base, [z("A", "HHZ", 0, 300), z("A", "HHX", 0, 400), z("B", "EHZ", 1.0, 200)]))
    out.append(
        (
            "rates",
            "phasenet",
            pn,
            base,
            [z("A", c, 0, 600, sr=200.0) for c in "HHZ HHN HHE".split()]
            + [z("B", c, 0.013, 120, sr=40.0) for c in "HHZ HHN HHE".split()]
            + [z("C", "HHZ", 0, 100, sr=200.0), z("C", "HHZ", 3.0, 300)],
        )
    )
    out.append(
        (
            "z12",
            "phasenet",
            pn,
            base,
            [z("A", c, 0, 300) for c in "HHZ HH1 HH2".split()] + [z("B", c, 0, 300) for c in "HHZ HHN HHE HH1".split()],
        )
    )
    out.append(("strict", "phasenet", pn, {**base, "strict": True}, [z("A", "HHZ", 0, 400), z("A", "HHN", 1.0, 300), z("A", "HHE", 0, 400)]))
    out.append(("not_flexible", "phasenet", pn, {**base, "flexible_horizontal_components": False}, [z("A", c, 0, 300) for c in "HHZ HH1 HH2".split()]))
    out.append(("nan", "phasenet", pn, base, [z("A", "HHZ", 0, 400, nan=slice(120, 130)), z("A", "HHN", 0, 400), z("A", "HHE", 0, 400)]))
    out.append(("peak_enz", "phasenet", {**pn, "norm": "peak", "component_order": "ENZ"}, {**base, "overlap": 0.5}, [z("A", c, 0, 330) for c in "HHZ HHN HHE".split()]))
    pieces = []
    t = 0.0
    for k in range(12):
        n = int(rng.integers(20, 90))
        pieces.append(z("A", "HHZ", t + 0.0004 * k, n, scale=100.0))
        t += n / 100.0 + float(rng.choice([0.0, 0.01, 0.3]))
    pieces += [z("A", "HHN", 0.0, int(t * 100) - 50), z("A", "HHE", 1.2345, int(t * 100) - 300)]
    big = [p.copy() for p in pieces]
    for p in big:
        p.stats.starttime += 1.1e8
    out.append(("fragments", "phasenet", pn, base, pieces))
    out.append(("fragments_far_epoch", "phasenet", pn, base, big))
    bp = dict(filter_args=("bandpass",), filter_kwargs=dict(freqmin=1, freqmax=45, corners=2, zerophase=True))
    out.append(("eqt", "eqtransformer", {**eqt, **bp}, ebase, [z("A", c, 0.0021, 400) for c in "HHZ HHN HHE".split()]))
    out.append(
        (
            "eqt_rates",
            "eqtransformer",
            {**eqt, **bp, "norm": "peak"},
            {**ebase, "blinding": (0, 0)},
            [z("A", c, 0, 300, sr=50.0) for c in "HHZ HHN HHE".split()] + [z("B", c, 0, 1200, sr=200.0) for c in "HHZ HHN HHE".split()],
        )
    )
    out.append(("eqt_avg", "eqtransformer", eqt, {**ebase, "stacking": "avg"}, [z("A", c, 0, 500) for c in "HHZ HHN".split()]))
    # Fourier resampling of float32 data (ObsPy's FFT then runs in float32).
    out.append(("rates_f32", "phasenet", pn, base, [z("A", c, 0.004, 160, sr=40.0, dtype=np.float32) for c in "HHZ HHN HHE".split()]))
    # One channel at two rates: resampled, the 40 Hz trace (zeros) equals
    # the 100 Hz one exactly and is kept; then a DC offset with small
    # fluctuations in float32 and a constant component, where PyTorch's
    # float32 mean leaves rounding residuals that the normalisation
    # amplifies (bit for bit in annotate::torch_sum).
    flat40 = obspy.Trace(np.zeros(160), {"network": "XX", "station": "A", "channel": "HHZ", "starttime": T0, "sampling_rate": 40.0})
    flat100 = obspy.Trace(np.zeros(400), {"network": "XX", "station": "A", "channel": "HHZ", "starttime": T0, "sampling_rate": 100.0})
    out.append(("mixed_rate_records", "phasenet", pn, base, [flat40, flat100, z("A", "HHN", 0, 400), z("A", "HHE", 0, 400)]))
    dc = [z("A", c, 0, 400, dtype=np.float32, scale=1.0) for c in "HHZ HHN".split()]
    for t in dc:
        t.data = (t.data + np.float32(1e5)).astype(np.float32)
    const = obspy.Trace(np.full(400, 0.1, np.float32), {"network": "XX", "station": "A", "channel": "HHE", "starttime": T0, "sampling_rate": 100.0})
    out.append(("dc_offset", "phasenet", pn, base, dc + [const]))
    out.append(("dc_offset_eqt", "eqtransformer", {**eqt, "norm": "peak"}, ebase, [t.copy() for t in dc] + [const.copy()]))
    # A NaN under EQTransformer's peak normalisation and window std.
    out.append(("eqt_nan", "eqtransformer", {**eqt, "norm": "peak"}, ebase, [z("A", "HHZ", 0, 400, nan=slice(200, 201)), z("A", "HHN", 0, 400), z("A", "HHE", 0, 400)]))
    out.append(("eqt_nan_std", "eqtransformer", eqt, ebase, [z("A", "HHZ", 0, 400, nan=slice(200, 201)), z("A", "HHN", 0, 400), z("A", "HHE", 0, 400)]))
    return out


class Collect(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def spec_line(m, kind):
    norm_axes = "window" if kind == "eqtransformer" and m.norm == "std" else "channel"
    if m.filter_args:
        k = m.filter_kwargs
        filt = f"{k['freqmin']} {k['freqmax']} {k['corners']} {int(k['zerophase'])}"
    else:
        filt = "none"
    return f"spec {m.component_order} {m.in_samples} {m.sampling_rate!r} {m.norm} {norm_axes} {int(kind == 'eqtransformer')} {filt}"


def main():
    torch.set_num_threads(1)
    assert seisbench.__version__ == "0.13.0", seisbench.__version__
    lines = [f"# written by make_fixtures.py with SeisBench {seisbench.__version__}, ObsPy {obspy.__version__}, numpy {np.__version__}"]
    for name, kind, attrs, args, traces in cases():
        m = model(kind, **attrs)
        st = obspy.Stream(traces)
        args = {"strict": False, "flexible_horizontal_components": True, **args}
        thresholds = {"P_threshold": 0.6, "S_threshold": 0.5, "detection_threshold": 0.7}
        log = Collect()
        seisbench.logger.addHandler(log)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ann = m.annotate(st, **args)
            out = m.classify(st, **args, **thresholds)
        seisbench.logger.removeHandler(log)
        msgs = log.messages + [str(w.message) for w in caught]
        notes = {
            "short": any("fragments shorter" in x for x in msgs),
            "mismatch": any("did not agree" in x for x in msgs),
            "highpass": any("high-pass instead" in x for x in msgs),
            "both": any("has both" in x for x in msgs),
        }
        labels = list(m.labels)
        overlap = args["overlap"]
        lines.append(f"case {name} {kind} {','.join(labels)}")
        lines.append(spec_line(m, kind))
        lines.append(
            f"params {overlap!r} {args['blinding'][0]} {args['blinding'][1]} {args['stacking']} {int(args['strict'])} {int(args['flexible_horizontal_components'])}"
        )
        lines.append("notes " + " ".join(f"{k}={int(v)}" for k, v in notes.items()))
        for t in traces:
            s = t.stats
            lines.append(
                f"trace {s.network} {s.station} {s.location or '-'} {s.channel} {s.starttime.ns} {s.sampling_rate!r} {DTYPES[t.data.dtype]} {s.calib!r} {f64(t.data)}"
            )
        for a in ann:
            s = a.stats
            label = s.channel.split("_", 1)[1]
            lines.append(f"annotation {s.network} {s.station} {s.location or '-'} {labels.index(label)} {s.starttime.ns} {s.sampling_rate!r} {len(a.data)} {f32(a.data)}")
        rules = []
        for phase in labels:
            if phase in "PS":
                rules.append((labels.index(phase), thresholds[f"{phase}_threshold"], "pick"))
        if kind == "eqtransformer":
            rules.append((labels.index("Detection"), thresholds["detection_threshold"], "detection"))
        for r in rules:
            lines.append(f"rule {r[0]} {r[1]!r} {r[2]}")
        for p in out.picks:
            lines.append(f"pick {p.trace_id} {p.phase} {p.start_time.ns} {p.end_time.ns} {p.peak_time.ns} {f32([p.peak_value])}")
        for d in getattr(out, "detections", None) or []:
            lines.append(f"detection {d.trace_id} {d.start_time.ns} {d.end_time.ns} {f32([d.peak_value])}")
        print(name, len(ann), "annotations", len(out.picks), "picks", notes, flush=True)
    (HERE / "seisbench_cases.txt").write_text("\n".join(lines) + "\n")
    npsort()
    sums()
    networks()


#: Template: SeisBench class and constructor arguments (as in
#: ``../templates/make_templates.py``).
NETWORKS = {
    "phasenet": (sbm.PhaseNet, {"in_channels": 3, "classes": 3}),
    "eqtransformer": (sbm.EQTransformer, {"lstm_blocks": 3}),
    "eqtransformer_conservative": (
        sbm.EQTransformer,
        {"lstm_blocks": 3, "original_compatible": "conservative"},
    ),
    "eqtransformer_nonconservative": (
        sbm.EQTransformer,
        {"lstm_blocks": 2, "original_compatible": "non-conservative"},
    ),
}
STRIDE = 37
MASK = (1 << 64) - 1


class Lcg:
    """``template::tests``'s sequence: uniform float32 in [0, 1)."""

    def __init__(self, state):
        self.state = state

    def __call__(self, n):
        out = np.empty(n, np.float32)
        s = self.state
        for i in range(n):
            s = (s * 6364136223846793005 + 1442695040888963407) & MASK
            out[i] = s >> 40
        self.state = s
        return out / np.float32(1 << 24)


def slots(path):
    m = onnx.load(str(path))
    for t in m.graph.initializer:
        empty = not (t.raw_data or t.float_data or t.int32_data or t.int64_data
                     or t.double_data or t.uint64_data or t.string_data or t.external_data)
        if empty and int(np.prod(t.dims)) != 0:
            yield t.name, tuple(t.dims)


def sums():
    """PyTorch's float32 sum and mean of rows (``annotate::torch_sum``)."""
    torch.set_num_threads(1)
    lines = [f"# written by make_fixtures.py with PyTorch {torch.__version__} ({torch.backends.cpu.get_cpu_capability()})"]
    rows = [(n, off, scale) for n in (1, 3, 5, 7, 8, 9, 31, 64, 101, 120, 3001, 6000, 20001) for off, scale in ((0.0, 1.0), (1e5, 10.0), (-3e4, 1e3), (0.1, 0.0))]
    for seed, (n, off, scale) in enumerate(rows, start=1):
        u = Lcg(seed)(n)
        x = np.float32(off) + np.float32(scale) * (np.float32(2) * u - np.float32(1))
        t = torch.from_numpy(x.reshape(1, 1, n))
        total = t.sum(axis=-1).item()
        mean = t.mean(axis=-1).item()
        lines.append(f"sum {n} {off!r} {scale!r} {seed} {f32([total])} {f32([mean])}")
    (HERE / "torch_sums.txt").write_text("\n".join(lines) + "\n")


def networks():
    torch.set_num_threads(1)
    lines = [f"# written by make_fixtures.py with SeisBench {seisbench.__version__}, PyTorch {torch.__version__}"]
    for name, (cls, args) in NETWORKS.items():
        model = cls(**args).eval()
        lcg = Lcg(0x2545F4914F6CDD1D)
        state = {}
        for key, shape in slots(HERE.parent.parent / "templates" / f"{name}.onnx"):
            u = lcg(int(np.prod(shape)))
            suffix = key.rsplit(".", 1)[-1]
            if suffix in ("running_var", "gamma") or (suffix == "weight" and len(shape) == 1):
                v = np.float32(0.5) + u
            elif len(shape) > 1 and suffix in ("weight", "weight_ih", "weight_hh", "Wx", "Wt", "Wa"):
                bound = np.sqrt(np.float32(6) / np.float32(np.prod(shape[1:])))
                v = (np.float32(2) * u - np.float32(1)) * bound
            else:
                v = np.float32(0.2) * (u - np.float32(0.5))
            state[key] = torch.from_numpy(v.reshape(shape))
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and all(k.endswith("num_batches_tracked") for k in missing), (missing, unexpected)
        c, n = model.in_channels, model.in_samples
        x = np.float32(4) * Lcg(0x9E3779B97F4A7C15)(2 * c * n) - np.float32(2)
        x = x.reshape(2, c, n)
        # A third window: the second with its first component NaN, as
        # normalisation leaves a component with a NaN.
        nan = x[1].copy()
        nan[0] = np.nan
        x = np.concatenate([x, nan[None]])
        with torch.no_grad():
            y = model(torch.from_numpy(x))
        y = (torch.stack(y, dim=1) if isinstance(y, tuple) else y).numpy()
        picked = y[:, :, ::STRIDE]
        lines.append(f"network {name} {y.shape[1]} {STRIDE} {f32(picked.ravel())}")
        assert np.isnan(y[2]).all() and np.isfinite(y[:2]).all()
        print(name, y.shape, "range", float(y[:2].min()), float(y[:2].max()), "std", float(y[:2].std()), flush=True)
    (HERE / "network_cases.txt").write_text("\n".join(lines) + "\n")


class Key:
    def __init__(self, k, i):
        self.k, self.i = k, i

    def __lt__(self, o):
        return self.k < o.k

    def __gt__(self, o):
        return self.k > o.k

    def __eq__(self, o):
        return self.k == o.k

    __hash__ = None


def npsort():
    rng = np.random.default_rng(7)
    rows = []
    sizes = [0, 1, 2, 5, 16, 17, 18, 19, 30, 64, 100, 250, 399]
    for n in sizes:
        for spread in (3, 40, 10_000):
            keys = rng.integers(0, spread, n).tolist()
            rows.append(keys)
    rows.append(sorted(rng.integers(0, 50, 200).tolist()))
    rows.append(sorted(rng.integers(0, 50, 200).tolist(), reverse=True))
    rows.append(adversary(300))
    text = ["// written by make_fixtures.py with numpy " + np.__version__, "&["]
    for keys in rows:
        arr = np.empty(len(keys), dtype=object)
        arr[:] = [Key(k, i) for i, k in enumerate(keys)]
        arr.sort()
        text.append(f"    (&{keys}, &{[o.i for o in arr]}),")
    text.append("]")
    (HERE / "npsort_cases.rs").write_text("\n".join(text) + "\n")


def adversary(n):
    """McIlroy's adversary against numpy's quicksort: keys that drive it to
    its depth limit, so that the heapsort fallback runs."""
    gas = n
    val = [gas] * n
    state = {"solid": 0, "candidate": 0}

    class A:
        def __init__(self, i):
            self.i = i

        def cmp(self, o):
            x, y = self.i, o.i
            if val[x] == gas and val[y] == gas:
                if x == state["candidate"]:
                    val[x] = state["solid"]
                else:
                    val[y] = state["solid"]
                state["solid"] += 1
            if val[x] == gas:
                state["candidate"] = x
            elif val[y] == gas:
                state["candidate"] = y
            return val[x] - val[y]

        def __lt__(self, o):
            return self.cmp(o) < 0

        def __gt__(self, o):
            return self.cmp(o) > 0

    arr = np.empty(n, dtype=object)
    arr[:] = [A(i) for i in range(n)]
    arr.sort()
    return [v // 2 for v in val]


if __name__ == "__main__":
    import sys

    {"networks": networks, "sums": sums}.get(sys.argv[1] if sys.argv[1:] else "", main)()
