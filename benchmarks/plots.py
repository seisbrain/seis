"""
Figures and tables of the benchmark pages, drawn from the committed CSVs
(``docs/benchmarks/data``) when the docs build: rebuilding the docs never
reruns a benchmark.

Every figure is drawn twice, for the site's light and dark themes (the
page cell sets ``renderings: [light, dark]``). Colours are the first
three slots of a colourblind-checked categorical palette, each series
also told apart by its marker and line style.
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
import matplotlib.figure
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

from benchmarks import harness

#: Per theme: text, secondary text, grid, and the series colours.
THEMES = {
    "light": {
        "text": "#1d2b36",
        "muted": "#5b6670",
        "grid": "#e3e6e9",
        "seis": "#257de0",
        "seis1": "#00b894",
        "original": "#f47230",
    },
    "dark": {
        "text": "#e6e9ec",
        "muted": "#9aa4ad",
        "grid": "#2c333b",
        "seis": "#338ced",
        "seis1": "#00a888",
        "original": "#e76624",
    },
}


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
    return harness.DATA


def machine() -> dict:
    return json.loads((data_dir() / "machine.json").read_text())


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

    return importlib.import_module(f"benchmarks.programs.{program}")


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
    from benchmarks.programs import PROGRAMS

    rows = []
    for program in PROGRAMS:
        mod = _program(program)
        if mod.ORIGINAL is None or not (data_dir() / f"{program}.csv").exists():
            continue
        s = summary(program)
        threaded = getattr(mod, "ORIGINAL_THREADED", False)
        for case, spec in mod.CASES.items():
            c = s[s["case"] == case]
            if not len(c):
                continue
            n = _ncpu(c)
            size = realistic(c, spec)
            scope = _reference_scope(c)
            ref = _median(c, "original", scope, 1, size)
            rows.append(
                {
                    "program": mod.TITLE,
                    "case": spec.label or case,
                    "label": mod.TITLE
                    if len(mod.CASES) == 1
                    else f"{mod.TITLE}: {spec.label or case}",
                    "size": f"{size:,} {spec.unit}",
                    "reference": scope,
                    "original_s": ref,
                    "one": ref / _median(c, "seis", "call", 1, size),
                    # A threaded original (PyOcto) runs on as many threads.
                    "all": _median(c, "original", scope, n if threaded else 1, size)
                    / _median(c, "seis", "call", n, size),
                    "threads": n,
                }
            )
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
    the right are faster than the original, to the left slower."""
    t = THEMES[theme]
    df = speedups().iloc[::-1].reset_index(drop=True)
    n = len(df)
    fig, ax = plt.subplots(figsize=(7.0, 0.36 * n + 1.3), layout="constrained")
    h = 0.36
    for k, (col, colour, label) in enumerate(
        [
            ("one", t["seis1"], "seis, 1 thread"),
            ("all", t["seis"], f"seis, {int(df['threads'].max())} threads"),
        ]
    ):
        y = df.index + (-h / 2 - 0.02 if k else h / 2 + 0.02)
        values = df[col].to_numpy()
        ax.barh(y, values - 1, left=1, height=h, color=colour, label=label)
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
    lo = min(df[["one", "all"]].min().min(), 0.5)
    hi = max(df[["one", "all"]].max().max(), 2)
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


def _line(ax, d, colour, label, marker, style="-", hollow=False):
    if not len(d):
        return
    yerr = [d["median"] - d["min"], d["max"] - d["median"]]
    ax.errorbar(
        d["size"],
        d["median"],
        yerr=yerr,
        color=colour,
        linestyle=style,
        marker=marker,
        markerfacecolor="none" if hollow else colour,
        capsize=2.5,
        elinewidth=1,
        label=label,
    )


def case_figure(program: str, case: str, theme: str = "light") -> mpl.figure.Figure:
    """Left: runtime against input size (log-log) for the original and
    seis; right: seis's runtime against threads at the realistic size,
    with ideal scaling and the original's time for reference. Points are
    medians, bars the range of the repetitions."""
    t = THEMES[theme]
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
    # The scaling panel shows 1 and all threads; the thread panel the rest.
    orig_threads = sorted(
        set(s.loc[s["implementation"] == "original", "threads"]) & {1, n}
    )
    for th in orig_threads:
        many = th > 1
        tag = ""
        if len(orig_threads) > 1:
            tag = f", {th} thread{'s' if th > 1 else ''}"
        _line(
            ax,
            _series(s, "original", "native", th),
            t["original"],
            f"{name}, own run{tag}",
            "s",
            hollow=many,
        )
        _line(
            ax,
            _series(s, "original", "call", th),
            t["original"],
            f"{name}, Python call{tag}"
            if (s["scope"] == "native").any()
            else f"{name}{tag}",
            "s",
            style="--" if (s["scope"] == "native").any() else "-",
            hollow=many or (s["scope"] == "native").any(),
        )
    _line(ax, _series(s, "seis", "call", 1), t["seis1"], "seis, 1 thread", "^")
    if n > 1:
        _line(ax, _series(s, "seis", "call", n), t["seis"], f"seis, {n} threads", "o")
        _line(
            ax,
            _series(s, "seis", "engine", n),
            t["seis"],
            f"seis engine, {n} threads",
            "o",
            style=":",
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
            color=t["seis"],
            marker="o",
            capsize=2.5,
            elinewidth=1,
            label="seis",
        )
        base = d.iloc[0] * d.index[0]
        ax.plot(
            d.index,
            base / d.index,
            color=t["muted"],
            linestyle="--",
            linewidth=1.2,
            label="ideal",
        )
        theirs = (
            s[
                (s["implementation"] == "original")
                & (s["scope"] == _reference_scope(s))
                & (s["size"] == size)
            ]
            .set_index("threads")["median"]
            .sort_index()
        )
        ref = _median(s, "original", _reference_scope(s), 1, size)
        if len(theirs) > 1:
            ax.plot(
                theirs.index,
                theirs,
                color=t["original"],
                marker="s",
                label=name,
            )
        elif math.isfinite(ref):
            ax.axhline(
                ref, color=t["original"], linewidth=1.5, label=f"{name}, 1 thread"
            )
            # Room above the line, which autoscaling ignores.
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, max(hi, ref * 2))
        _log_axes(ax, x_count=False)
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
    """The 1-minute load average around the program's run, and whether
    it ran under load."""
    run = machine()["programs"].get(program, {})
    if not run:
        return ""
    text = (
        f"Measured {run['date'][:10]}; 1-minute load average "
        f"{run['load_start']:.1f} at the start, {run['load_end']:.1f} at the end"
    )
    if run.get("under_load"):
        text += " (**measured under load**: other work was running)"
    if run.get("quick"):
        text += " (**quick run**: small sizes, 2 repetitions)"
    return text + "."


def speedup_table() -> str:
    """`speedups` as a collapsible HTML table."""
    df = speedups()
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(r['program'])}</td><td>{html.escape(r['case'])}</td>"
        f"<td>{html.escape(r['size'])}</td>"
        f"<td>{'own run' if r['reference'] == 'native' else 'Python call'}</td>"
        f"<td>{r['original_s']:.4g}</td><td>{_times(r['one'])}</td><td>{_times(r['all'])}</td>"
        "</tr>"
        for r in df.to_dict("records")
    )
    n = int(df["threads"].max()) if len(df) else 1
    head = (
        "<tr><th>program</th><th>case</th><th>size</th><th>original timed</th>"
        "<th>original (s)</th><th>seis, 1 thread</th>"
        f"<th>seis, {n} threads</th></tr>"
    )
    return (
        "<details class='bench-table'><summary>Numbers</summary>\n"
        f"<table class='table table-sm'><thead>{head}</thead><tbody>{rows}"
        "</tbody></table></details>\n"
    )


def _commits(runs) -> str:
    """The commits measured: one, or each with its programs."""
    by: dict[str, list[str]] = {}
    for name, r in runs:
        label = f"commit {r['commit'][:10]}"
        if r.get("dirty"):
            label += " with uncommitted changes"
        if r.get("package", "seis") != "seis":
            label += f" (when the package was still named {r['package']})"
        by.setdefault(label, []).append(_program(name).TITLE)
    if len(by) == 1:
        return next(iter(by))
    return "; ".join(f"{k}: {', '.join(v)}" for k, v in by.items())


def machine_table() -> str:
    """The machine and software of the measurements, as Markdown."""
    m = machine()["machine"]
    p = m["packages"]
    rows = [
        ("CPU", f"{m['cpu']}, {m['logical_cpus']} logical CPUs"),
        ("Memory", f"{m['memory_gb']} GB"),
        ("OS", m["os"]),
        ("seis", f"{_commits(machine()['programs'].items())}, release build"),
        ("Python", m["python"]),
        ("Rust", m["rust"] or "unknown"),
        ("gfortran (originals)", m["gfortran"] or "unknown"),
        ("Julia (SeisDvv.jl)", m["julia"] or "not installed"),
        (
            "Python packages",
            ", ".join(f"{k} {v}" for k, v in p.items() if v is not None),
        ),
    ]
    runs = machine()["programs"].values()
    if runs:
        dates = sorted(r["date"][:10] for r in runs)
        loads = [x for r in runs for x in (r["load_start"], r["load_end"])]
        span = dates[0] if dates[0] == dates[-1] else f"{dates[0]} to {dates[-1]}"
        load = f"1-minute load average {min(loads):.1f} to {max(loads):.1f}"
        if any(r.get("under_load") for r in runs):
            load += "; some programs were **measured under load** (see their pages)"
        rows.append(("Measured", f"{span}; {load}"))
    return "| | |\n|---|---|\n" + "".join(f"| {k} | {v} |\n" for k, v in rows)
