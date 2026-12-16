"""
One module per comparison. Each module imports its aseis package once, at
the top, under the alias the docs use, so a package move changes one line.

A module defines ``TITLE``, ``ORIGINAL`` (the reference implementation, or
``None`` when there is none), ``CASES`` (name to `benchmarks.harness.Case`),
``setup(case, size)``, ``run_aseis(case, inputs, threads)`` and
``run_original(case, inputs, threads)``; optionally ``missing()`` (why the
original cannot run, else ``None``), ``prepare(case, inputs, impl)`` (a
fresh, untimed copy of in-place inputs before each repetition),
``PARALLEL`` (default true: aseis runs in parallel, so it gets a
thread-scaling curve) and ``ORIGINAL_THREADED`` (the original takes a
thread count too).
"""

#: The programs in the order of the docs.
PROGRAMS = (
    "waveform",
    "inventory",
    "xcorr",
    "dvv",
    "pick",
    "polarity",
    "pyocto",
    "hypoinverse",
    "nonlinloc",
    "growclust",
    "hypodd",
    "hash",
    "source",
)
