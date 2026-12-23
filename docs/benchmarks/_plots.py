"""
Figures and tables of the benchmark pages, drawn from the committed CSVs
(``docs/benchmarks/data``, written by
``seis benchmark --out docs/benchmarks/data``) when the docs build:
rebuilding the docs never reruns a benchmark. The programs' titles and
cases come from the installed seis (``seis.benchmark._programs``).

Every figure is drawn twice, for the site's light and dark themes (the
page cell sets ``renderings: [light, dark]``). Each program has its own
colour (``docs/assets/programs.css``) and marker shape (circles for seis,
squares for the original); the line style gives the threads: dashed for
one thread, solid for several. Filled markers are a whole call, hollow
ones the original's own run or seis's engine alone.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
import matplotlib.figure
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from seis.benchmark import _harness as harness

#: Per theme: text, secondary text, grid and the page background.
THEMES = {
    "light": {
        "text": "#1d2b36",
        "muted": "#5b6670",
        "grid": "#e3e6e9",
        "surface": "#fcfeff",
    },
    "dark": {
        "text": "#e6e9ec",
        "muted": "#9aa4ad",
        "grid": "#2c333b",
        "surface": "#1a1a1a",
    },
}

#: The palette entry (``--program-<entry>``) of a series name that is not
#: the name in lower case.
PALETTE_ENTRY = {
    "hyp2000": "hypoinverse",
    "ObsPy + SciPy": "obspy",
    "SeisDvv.jl": "seisdvv",
}


def _palette() -> dict[str, dict[str, str]]:
    """The program colours of ``docs/assets/programs.css``, by theme: the
    rule of ``:root`` is the light theme, the one of ``.quarto-dark`` the
    dark one."""
    css = Path(__file__).resolve().parents[1] / "assets" / "programs.css"
    text = re.sub(r"/\*.*?\*/", "", css.read_text(), flags=re.S)
    entry = re.compile(r"--program-([\w-]+):\s*(#[0-9a-fA-F]{6})\s*;")
    out = {}
    for selector, body in re.findall(r"([^{}]+)\{([^}]*)\}", text):
        theme = "dark" if "quarto-dark" in selector else "light"
        out[theme] = dict(entry.findall(body))
    assert out.keys() == THEMES.keys() and out["light"].keys() == out["dark"].keys()
    return out


PALETTE = _palette()


def colour(name: str, theme: str) -> str:
    """The colour of the program ``name`` (``seis``, or an original's
    `original_name`) in ``theme``."""
    key = PALETTE_ENTRY.get(name, name.lower())
    try:
        return PALETTE[theme][key]
    except KeyError:
        raise KeyError(
            f"no colour for {name!r}: add --program-{key} to docs/assets/programs.css"
        ) from None


def _rc(theme: str) -> dict:
    t = THEMES[theme]
    return {
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,
        "text.color": t["text"],
        "axes.labelcolor": t["text"],
        "axes.edgecolor": t["muted"],
        "xtick.color": t["muted"],
        "ytick.color": t["muted"],
        "xtick.labelcolor": t["text"],
        "ytick.labelcolor": t["text"],
        "grid.color": t["grid"],
        "grid.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.labelcolor": t["text"],
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "lines.linewidth": 2.0,
        "lines.markersize": 6.5,
    }


def show(draw: Callable[..., mpl.figure.Figure], *args, **kwargs) -> None:
    """Display ``draw(*args, theme=...)`` for the light theme, then the
    dark one (the two renderings of the cell)."""
    from IPython.display import display

    for theme in ("light", "dark"):
        with plt.rc_context(_rc(theme)):
            fig = draw(*args, theme=theme, **kwargs)
            display(fig)
            plt.close(fig)


# ------------------------------------------------------------------ data


def data_dir() -> Path:
    return Path(__file__).resolve().parent / "data"


def machine() -> dict:
    return json.loads((data_dir() / "machine.json").read_text())


def _load(value) -> str:
    return "unknown" if value is None else f"{value:.1f}"


def raw(program: str) -> pd.DataFrame:
    """The raw rows of ``program``: one per timed repetition and scope."""
    return pd.read_csv(data_dir() / f"{program}.csv", keep_default_na=False).assign(
        seconds=lambda d: pd.to_numeric(d["seconds"], errors="coerce")
    )


def summary(program: str) -> pd.DataFrame:
    """Median, minimum, maximum and count of the timings of each case,
    size, implementation, scope and thread count."""
    df = raw(program)
    ok = df[df["status"] == "ok"]
    keys = ["case", "size", "implementation", "scope", "threads"]
    out = ok.groupby(keys)["seconds"].agg(["median", "min", "max", "count"])
    return out.reset_index()


def _program(program: str):
    import importlib

    return importlib.import_module(f"seis.benchmark._programs.{program}")


def _ncpu(s: pd.DataFrame) -> int:
    return int(s["threads"].max()) if len(s) else 1


def _reference_scope(s: pd.DataFrame) -> str:
    """The original's timing a speedup is taken against: its own run
    (``native``) where the harness measured one, else its Python call."""
    orig = s[s["implementation"] == "original"]
    return "native" if (orig["scope"] == "native").any() else "call"


def _median(s: pd.DataFrame, impl: str, scope: str, threads: int, size) -> float:
    rows = s[
        (s["implementation"] == impl)
        & (s["scope"] == scope)
        & (s["threads"] == threads)
        & (s["size"] == size)
    ]
    return float(rows["median"].iloc[0]) if len(rows) else math.nan


def realistic(s: pd.DataFrame, spec: harness.Case) -> int:
    """The case's realistic size, or the largest measured where that was
    not measured (a ``--quick`` run)."""
    sizes = set(s["size"])
    return spec.realistic if spec.realistic in sizes or not sizes else max(sizes)


def speedups() -> pd.DataFrame:
    """For every program and case with an original: the original's time
    (own run where measured, else call) over seis's call, at the
    realistic size, on one thread and on all threads."""
    from seis.benchmark import PROGRAMS

    rows = []
    for program in PROGRAMS:
        mod = _program(program)
        if mod.ORIGINAL is None or not (data_dir() / f"{program}.csv").exists():
            continue
        s = summary(program)
        threaded = getattr(mod, "ORIGINAL_THREADED", False)
        quick = machine()["programs"].get(program, {}).get("quick", False)
        for case, spec in mod.CASES.items():
            c = s[s["case"] == case]
            if not len(c):
                continue
            n = _ncpu(c)
            size = realistic(c, spec)
            scope = _reference_scope(c)
            ref = _median(c, "original", scope, 1, size)
            # A threaded original (PyOcto) runs on as many threads.
            ref_all = _median(c, "original", scope, n, size) if threaded else ref
            label = (
                mod.TITLE
                if len(mod.CASES) == 1
                else f"{mod.TITLE}: {spec.label or case}"
            )
            rows.append(
                {
                    "program": mod.TITLE,
                    "case": spec.label or case,
                    "label": label + (" (quick run)" if quick else ""),
                    "size": f"{size:,} {spec.unit}",
                    "reference": scope,
                    "original_s": ref,
                    "original_all_s": ref_all,
                    "one": ref / _median(c, "seis", "call", 1, size),
                    "all": ref_all / _median(c, "seis", "call", n, size),
                    "threads": n,
                }
            )
    most = max((r["threads"] for r in rows), default=1)
    for r in rows:
        if 1 < r["threads"] < most:
            r["label"] += f" ({_threads(r['threads'])})"
    return pd.DataFrame(rows)


# --------------------------------------------------------------- figures


def _times(x: float) -> str:
    if not math.isfinite(x):
        return "n/a"
    if x >= 10:
        return f"{x:,.0f}×"
    if x >= 1:
        return f"{x:.1f}×"
    return f"{x:.2f}×"


def _seconds(x, _=None) -> str:
    if x >= 1:
        return f"{x:g} s"
    if x >= 1e-3:
        return f"{x * 1e3:g} ms"
    return f"{x * 1e6:g} µs"


def speedup_figure(theme: str = "light") -> mpl.figure.Figure:
    """Horizontal bars of `speedups`, on a log axis around 1×: bars to
    the right are faster than the original, to the left slower. Bars in
    seis's colour, hatched for one thread (the bars' counterpart of a
    dashed line), solid for all threads."""
    t = THEMES[theme]
    seis = colour("seis", theme)
    df = speedups().iloc[::-1].reset_index(drop=True)
    finite = df[["one", "all"]].to_numpy() if len(df) else np.empty((0, 2))
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        fig, ax = plt.subplots(figsize=(7.0, 1.5), layout="constrained")
        ax.text(
            0.5,
            0.5,
            "No comparable measurements",
            ha="center",
            va="center",
            color=t["text"],
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        return fig
    n = len(df)
    fig, ax = plt.subplots(figsize=(7.0, 0.36 * n + 1.3), layout="constrained")
    h = 0.36
    for k, (col, hatch, label) in enumerate(
        [
            ("one", "////", "seis, 1 thread"),
            ("all", None, f"seis, {int(df['threads'].max())} threads"),
        ]
    ):
        y = df.index + (-h / 2 - 0.02 if k else h / 2 + 0.02)
        values = df[col].to_numpy()
        ax.barh(
            y,
            values - 1,
            left=1,
            height=h,
            color=seis,
            hatch=hatch,
            edgecolor=t["surface"],
            linewidth=0,
            label=label,
        )
        for yi, v in zip(y, values, strict=True):
            if math.isfinite(v):
                ax.text(
                    v * (1.08 if v >= 1 else 1 / 1.08),
                    yi,
                    _times(v),
                    va="center",
                    ha="left" if v >= 1 else "right",
                    fontsize=8.5,
                    color=t["text"],
                )
    ax.set_xscale("log")
    ax.axvline(1, color=t["muted"], linewidth=1)
    ax.set_yticks(df.index, df["label"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    lo = min(finite.min(), 0.5)
    hi = max(finite.max(), 2)
    ax.set_xlim(lo / 3, hi * 4)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: _times(x)))
    ax.set_xlabel("speedup over the original (log scale)")
    ax.legend(loc="lower right", ncols=2, bbox_to_anchor=(1, 1.0))
    return fig


def _count(x, _=None) -> str:
    return f"{x:,.0f}" if x >= 1 else f"{x:g}"


def _log_axes(ax, x_count: bool = True) -> None:
    """Log axes with plain labels: counts on x, seconds on y; no labels on
    the minor ticks."""
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(_seconds))
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    if x_count:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(_count))
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def original_name(program: str, case: str) -> str:
    mod = _program(program)
    return getattr(mod, "SHORT_BY_CASE", {}).get(case, mod.SHORT)


def _series(s: pd.DataFrame, impl: str, scope: str, threads: int) -> pd.DataFrame:
    return s[
        (s["implementation"] == impl)
        & (s["scope"] == scope)
        & (s["threads"] == threads)
    ].sort_values("size")


def _style(threads: int) -> str:
    """The line style of a series on ``threads`` threads."""
    return "--" if threads == 1 else "-"


#: The marker of seis's series and of the original's: the program is told
#: by its shape as well as its colour.
SHAPE = {"seis": "o", "original": "s"}


def _marker(colour: str, hollow: bool, surface: str, shape: str = "o") -> dict:
    """A marker of ``shape`` in ``colour``, ringed by the page background
    (``surface``) where it crosses a line; or a larger hollow outline,
    drawn after the filled markers so that both show where they
    coincide."""
    if hollow:
        return {
            "marker": shape,
            "markersize": 9,
            "markerfacecolor": "none",
            "markeredgecolor": colour,
            "markeredgewidth": 1.5,
        }
    return {
        "marker": shape,
        "markerfacecolor": colour,
        "markeredgecolor": surface,
        "markeredgewidth": 1.0,
    }


def _line(ax, d, colour, label, threads, surface, shape, hollow=False):
    if not len(d):
        return
    yerr = [d["median"] - d["min"], d["max"] - d["median"]]
    ax.errorbar(
        d["size"],
        d["median"],
        yerr=yerr,
        color=colour,
        linestyle=_style(threads),
        capsize=2.5,
        elinewidth=1,
        label=label,
        **_marker(colour, hollow, surface, shape),
    )


def _threads(n: int) -> str:
    return f"{n} thread{'s' if n > 1 else ''}"


def _original_label(name: str, scope: str, native: bool, threads: int) -> str:
    """The original's series: its own run (scope ``native``) or its Python
    call; a call is named so only where the own run (``native``) was
    timed too."""
    what = {"native": ", own run", "call": ", Python call" if native else ""}[scope]
    return f"{name}{what}, {_threads(threads)}"


def case_figure(program: str, case: str, theme: str = "light") -> mpl.figure.Figure:
    """Left: runtime against input size (log-log) for the original and
    seis; right, where seis runs on more than two thread counts: seis's
    runtime against threads at the realistic size, with ideal scaling and
    the original's time for reference. Points are medians, bars the range
    of the repetitions. Each program has its colour and marker shape;
    dashed lines are one thread, solid several; hollow markers the
    original's own run or seis's engine alone."""
    t = THEMES[theme]
    surface = t["surface"]
    seis = colour("seis", theme)
    mod = _program(program)
    spec = mod.CASES[case]
    s = summary(program)
    s = s[s["case"] == case]
    n = _ncpu(s)
    size = realistic(s, spec)
    threads = s[
        (s["implementation"] == "seis") & (s["scope"] == "call") & (s["size"] == size)
    ].sort_values("threads")
    two = getattr(mod, "PARALLEL", True) and threads["threads"].nunique() > 2
    fig, axes = plt.subplots(
        1,
        2 if two else 1,
        figsize=(9.0, 4.4) if two else (5.6, 4.6),
        layout="constrained",
        squeeze=False,
    )
    ax = axes[0, 0]
    name = original_name(program, case) if mod.ORIGINAL else ""
    theirs_colour = colour(name, theme) if mod.ORIGINAL else ""
    scope = _reference_scope(s)
    native = scope == "native"
    # The scaling panel shows 1 and all threads; the thread panel the rest.
    orig_threads = sorted(
        set(s.loc[s["implementation"] == "original", "threads"]) & {1, n}
    )
    for th in orig_threads:
        # The hollow own run after the call: see `_marker`.
        for timed in ("call", "native"):
            _line(
                ax,
                _series(s, "original", timed, th),
                theirs_colour,
                _original_label(name, timed, native, th),
                th,
                surface,
                SHAPE["original"],
                hollow=timed == "native",
            )
    ours = SHAPE["seis"]
    _line(ax, _series(s, "seis", "call", 1), seis, "seis, 1 thread", 1, surface, ours)
    if n > 1:
        _line(
            ax,
            _series(s, "seis", "call", n),
            seis,
            f"seis, {_threads(n)}",
            n,
            surface,
            ours,
        )
        _line(
            ax,
            _series(s, "seis", "engine", n),
            seis,
            f"seis engine, {_threads(n)}",
            n,
            surface,
            ours,
            hollow=True,
        )
    _log_axes(ax)
    ax.set_xlabel(spec.unit)
    ax.set_ylabel("wall time")
    ax.set_title("Runtime against input size")
    if two:
        ax = axes[0, 1]
        d = threads.set_index("threads")["median"]
        lo = threads.set_index("threads")["min"]
        hi = threads.set_index("threads")["max"]
        ax.errorbar(
            d.index,
            d,
            yerr=[d - lo, hi - d],
            color=seis,
            capsize=2.5,
            elinewidth=1,
            label=f"seis, {d.index[0]} to {_threads(d.index[-1])}",
            **_marker(seis, False, surface, SHAPE["seis"]),
        )
        base = d.iloc[0] * d.index[0]
        # Dotted: dashes are one thread.
        ax.plot(
            d.index,
            base / d.index,
            color=t["muted"],
            linestyle=":",
            linewidth=1.5,
            label="ideal",
        )
        theirs = (
            s[
                (s["implementation"] == "original")
                & (s["scope"] == scope)
                & (s["size"] == size)
            ]
            .set_index("threads")["median"]
            .sort_index()
        )
        ref = _median(s, "original", scope, 1, size)
        if len(theirs) > 1:
            ax.plot(
                theirs.index,
                theirs,
                color=theirs_colour,
                label=f"{name}, {theirs.index[0]} to {_threads(theirs.index[-1])}",
                **_marker(theirs_colour, scope == "native", surface, SHAPE["original"]),
            )
        elif math.isfinite(ref):
            # The same measurement as the left panel's one-thread line.
            ax.axhline(
                ref,
                color=theirs_colour,
                linestyle=_style(1),
                label=_original_label(name, scope, native, 1),
            )
        _log_axes(ax, x_count=False)
        if len(theirs) <= 1 and math.isfinite(ref):
            # Room for the reference line, which autoscaling ignores.
            bottom = min(lo.min(), (base / d.index).min()) / 1.5
            ax.set_ylim(bottom, max(hi.max(), ref) * 2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(list(d.index), [str(i) for i in d.index])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlabel("threads")
        ax.set_title(f"Threads at {size:,} {spec.unit}")
    # One legend for both panels, below them, so it never covers a line.
    handles: dict = {}
    for a in axes.flat:
        for h, label in zip(*a.get_legend_handles_labels(), strict=True):
            handles.setdefault(label, h)
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="outside lower center",
        ncols=3 if two else 2,
        fontsize=8.5,
        # Long enough to show the dashes on both sides of the marker.
        handlelength=4.5,
    )
    return fig


# ---------------------------------------------------------------- tables


def _label(impl: str, scope: str) -> str:
    if impl == "seis":
        return "seis engine" if scope == "engine" else "seis"
    return "original, own run" if scope == "native" else "original"


def case_table(program: str, case: str) -> str:
    """The summary of ``case`` as a collapsible HTML table."""
    s = summary(program)
    s = s[s["case"] == case]
    rows = []
    for r in s.sort_values(["size", "implementation", "scope", "threads"]).itertuples():
        rows.append(
            "<tr>"
            f"<td>{r.size:,}</td>"
            f"<td>{html.escape(_label(r.implementation, r.scope))}</td>"
            f"<td>{r.threads}</td><td>{r.median:.4g}</td><td>{r.min:.4g}</td>"
            f"<td>{r.max:.4g}</td><td>{r.count}</td>"
            "</tr>"
        )
    unit = _program(program).CASES[case].unit
    head = (
        f"<tr><th>{html.escape(unit)}</th><th>implementation</th><th>threads</th>"
        "<th>median (s)</th><th>min (s)</th><th>max (s)</th><th>runs</th></tr>"
    )
    return (
        "<details class='bench-table'><summary>Numbers</summary>\n"
        f"<table class='table table-sm'><thead>{head}</thead><tbody>"
        + "".join(rows)
        + "</tbody></table></details>\n"
    )


def problems(program: str) -> str:
    """Markdown list of the measurements that did not run, else ''."""
    df = raw(program)
    bad = df[df["status"] != "ok"].drop_duplicates(
        ["case", "size", "implementation", "threads", "status"]
    )
    if not len(bad):
        return ""
    lines = [
        f"- {r.case}, {r.size:,} {r.unit}, {r.implementation} on {r.threads} "
        f"thread(s): {r.status}"
        for r in bad.itertuples()
    ]
    return "**Not measured:**\n\n" + "\n".join(lines) + "\n"


def load_note(program: str) -> str:
    """When the program was timed, with which libraries, the 1-minute load
    average around the run, and whether it ran under load."""
    run = machine()["programs"].get(program, {})
    if not run:
        return ""
    software = run.get("software", {})
    libraries = [
        f"{name} {software[name]}"
        for name in ("Python", "NumPy", "SciPy", "ObsPy")
        if software.get(name)
    ]
    text = " · ".join(
        [
            f"Measured {run['date'][:10]}",
            *([f"with {_and(libraries)}"] if libraries else []),
            f"1-minute load average {_load(run['load_start'])} (start) → "
            f"{_load(run['load_end'])} (end)",
        ]
    )
    if run.get("under_load"):
        text += " · **measured under load**"
    if run.get("quick"):
        text += " · **quick run**"
    return text + "."


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def slower(program: str) -> str:
    """A paragraph naming, from the data, the cases, thread counts and
    sizes at which seis's whole call is slower than the original (its own
    run where measured, else its Python call; a threaded original on as
    many threads); '' where it never is."""
    mod = _program(program)
    if mod.ORIGINAL is None or not (data_dir() / f"{program}.csv").exists():
        return ""
    s = summary(program)
    threaded = getattr(mod, "ORIGINAL_THREADED", False)
    parts = []
    for case, spec in mod.CASES.items():
        c = s[s["case"] == case]
        n, scope = _ncpu(c), _reference_scope(c)
        where = []
        for threads in sorted({1, n}):
            sizes = [
                size
                for size in sorted(set(c["size"]))
                if _median(c, "seis", "call", threads, size)
                > _median(c, "original", scope, threads if threaded else 1, size)
            ]
            if sizes:
                unit = spec.unit.removesuffix("s") if sizes == [1] else spec.unit
                at = _and([f"{x:,}" for x in sizes])
                where.append(f"on {_threads(threads)} at {at} {unit}")
        if where:
            name = f"for {spec.label or case} " if len(mod.CASES) > 1 else ""
            parts.append(name + _and(where))
    if not parts:
        return ""
    return f"\nseis's whole call is slower than the original {'; '.join(parts)}.\n"


def why(program: str, case: str, text: str) -> str:
    """``text`` with the case's numbers filled in from the data:
    ``{one}`` and ``{all}`` (speed-ups on one and on all threads, as in
    the summary), ``{threads}``, and ``{original_per}`` and ``{seis_per}``
    (the original's and seis's one-thread time per unit of the case's
    size, at the realistic size)."""
    mod = _program(program)
    spec = mod.CASES[case]
    s = summary(program)
    c = s[s["case"] == case]
    size = realistic(c, spec)
    every = speedups()
    r = every[
        (every["program"] == mod.TITLE) & (every["case"] == (spec.label or case))
    ].iloc[0]
    seis1 = _median(c, "seis", "call", 1, size)
    return text.format(
        one=_times(r["one"]),
        all=_times(r["all"]),
        threads=int(r["threads"]),
        original_per=_seconds(float(f"{r['original_s'] / size:.2g}")),
        seis_per=_seconds(float(f"{seis1 / size:.2g}")),
    )


def _ref_seconds(r: dict) -> str:
    """The original's time; for a threaded original also on all threads."""
    one = f"{r['original_s']:.4g}"
    if r["original_all_s"] == r["original_s"] or not math.isfinite(r["original_all_s"]):
        return one
    return f"{one} (1 thread), {r['original_all_s']:.4g} ({r['threads']} threads)"


def speedup_table() -> str:
    """`speedups` as a collapsible HTML table."""
    df = speedups()
    n = int(df["threads"].max()) if len(df) else 1

    def every(r):
        fewer = f" on {_threads(r['threads'])}" if 1 < r["threads"] < n else ""
        return _times(r["all"]) + fewer

    rows = "".join(
        "<tr>"
        f"<td>{html.escape(r['program'])}</td><td>{html.escape(r['case'])}</td>"
        f"<td>{html.escape(r['size'])}</td>"
        f"<td>{'own run' if r['reference'] == 'native' else 'Python call'}</td>"
        f"<td>{_ref_seconds(r)}</td><td>{_times(r['one'])}</td><td>{every(r)}</td>"
        "</tr>"
        for r in df.to_dict("records")
    )
    head = (
        "<tr><th>program</th><th>case</th><th>size</th><th>original timed</th>"
        "<th>original (s)</th><th>seis, 1 thread</th>"
        f"<th>seis, {n} threads</th></tr>"
    )
    return (
        "<details class='bench-table'><summary>Speed-ups by case</summary>\n"
        f"<table class='table table-sm'><thead>{head}</thead><tbody>{rows}"
        "</tbody></table></details>\n"
    )


REPOSITORY = "https://github.com/seisbrain/seis"


def _commit(r: dict) -> str:
    """The commit of a run, linked (else the installed version), with its
    date."""
    full = r.get("commit") or ""
    if full:
        label = f"[{full[:7]}]({REPOSITORY}/commit/{full})"
    elif r.get("version"):
        label = f"seis {r['version']}"
    else:
        label = "unknown commit"
    if r.get("dirty"):
        label += " plus local changes"
    if r.get("package", "seis") != "seis":
        label += f" (before the package was renamed from {r['package']})"
    return f"{label}, {r['date'][:10]}"


def _per_run(runs: dict, describe) -> str:
    """``describe(run)`` if every program gives the same, else each value
    with its programs."""
    by: dict[str, list[str]] = {}
    for name, r in runs.items():
        by.setdefault(describe(r), []).append(_program(name).TITLE)
    if len(by) == 1:
        return next(iter(by))
    return "; ".join(f"{k} ({', '.join(v)})" for k, v in by.items())


def _cpu(model: str) -> str:
    """A CPU model name without trademarks, generation and clock."""
    for pattern in (
        r"\(R\)",
        r"\(TM\)",
        r"\d+(st|nd|rd|th) Gen",
        r"\s\d+-Core",
        r"\bCore\b",
        r"\bCPU\b",
        r"\bProcessor\b",
        r"@.*$",
    ):
        model = re.sub(pattern, " ", model)
    return " ".join(model.split())


def _hardware(r: dict) -> str:
    m, sw = r["machine"], r.get("software", {})
    cores = f"{m['physical_cores']} cores, " if m.get("physical_cores") else ""
    parts = [f"{_cpu(m['cpu'])} ({cores}{m['logical_cpus']} threads)"]
    if m.get("memory_gb"):
        parts.append(f"{m['memory_gb']} GB RAM")
    parts.append(m["os"])
    if sw.get("Python"):
        parts.append("Python " + ".".join(sw["Python"].split(".")[:2]))
    return ", ".join(parts)


def provisional_note() -> str:
    """A callout saying the results are provisional: measured during
    development, program by program, on the commits the run details name;
    the final run measures every program on one commit."""
    runs = machine()["programs"]
    # A run from an installed wheel has no commit, only a version.
    n = len({r.get("commit") or r.get("version") for r in runs.values()})
    when = "on one development commit" if n == 1 else f"on {n} development commits"
    return (
        "::: {.callout-note}\n"
        f"Provisional results, measured program by program {when} "
        "([run details](#commit-hardware-and-software)). Before the first "
        "release, every program will be measured again on one commit.\n"
        ":::\n"
    )


def run_summary() -> str:
    """The commit (linked) and date of the measurements, and the hardware,
    as Markdown; per program where they differ."""
    runs = machine()["programs"]
    if not runs:
        return ""
    return (
        f"**Commit:** {_per_run(runs, _commit)}.\n\n"
        f"**Hardware:** {_per_run(runs, _hardware)}.\n"
    )


#: Rows of the software table: label and the `seis.benchmark._versions` names.
SOFTWARE = (
    ("seis", ("seis",)),
    ("Python and libraries", ("Python", "NumPy", "SciPy", "ObsPy", "pandas")),
    ("Rust", ("Rust",)),
    ("Hypoinverse", ("Hypoinverse",)),
    ("NonLinLoc", ("NonLinLoc",)),
    ("GrowClust", ("GrowClust",)),
    ("HypoDD", ("hypoDD", "ph2dt")),
    ("HASH", ("HASH",)),
    ("ISOLA", ("ISOLA",)),
    ("REAL", ("REAL",)),
    ("Computer Programs in Seismology", ("Computer Programs in Seismology",)),
    ("PyOcto", ("PyOcto",)),
    ("FilterPicker", ("FilterPicker",)),
    ("SourceSpec", ("SourceSpec",)),
    ("SeisDvv.jl", ("SeisDvv.jl", "Julia")),
    ("Compilers of the originals", ("C compiler", "Fortran compiler")),
)


def software_table() -> str:
    """The versions recorded when each run started, as a Markdown table."""
    runs = machine()["programs"]
    if not runs or not any("software" in r for r in runs.values()):
        return ""

    def row(names):
        def describe(r):
            sw = r.get("software", {})
            values = [
                f"{n.removesuffix(' compiler')} {sw[n]}"
                if len(names) > 1
                else str(sw[n])
                for n in names
                if sw.get(n)
            ]
            return ", ".join(values) or "not installed"

        return describe

    def recorded(names):
        """The runs that looked for one of ``names``: older ones did not
        look for every program."""
        return {
            k: r
            for k, r in runs.items()
            if any(n in r.get("software", {}) for n in names)
        }

    lines = [
        (label, _per_run(here, row(names)))
        for label, names in SOFTWARE
        if (here := recorded(names))
    ]
    return "| Software | Version |\n|---|---|\n" + "".join(
        f"| {k} | {v} |\n" for k, v in lines
    )


def load_table() -> str:
    """Dates, load averages and run kinds of the measurements."""
    runs = machine()["programs"]
    if not runs:
        return ""
    loads = [
        x
        for r in runs.values()
        for x in (r["load_start"], r["load_end"])
        if x is not None
    ]
    text = (
        f"1-minute load average {min(loads):.1f} to {max(loads):.1f} during the runs"
        if loads
        else "Load average unknown"
    )
    if any(r.get("under_load") for r in runs.values()):
        text += ". Some runs were **measured under load**"
    if any(r.get("quick") for r in runs.values()):
        text += ". Some are **quick runs** (see their pages)"
    return text + "."
