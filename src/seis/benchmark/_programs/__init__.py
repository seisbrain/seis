"""
One module per comparison. Each module imports its seis package once, at
the top, under the alias the docs use, so a package move changes one line.

A module defines ``TITLE``, ``ORIGINAL`` (the reference implementation, or
``None`` when there is none), ``CASES`` (name to `seis.benchmark._harness.Case`),
``setup(case, size)``, ``run_seis(case, inputs, threads)`` and
``run_original(case, inputs, threads)``; optionally ``missing()`` (why the
original cannot run, else ``None``), ``missing_case(case)`` (the same for
one case), ``run_original_batch(case, inputs, threads, reps)`` (the
original's timings of ``reps`` runs, measured by the original itself),
``prepare(case, inputs, impl)`` (a fresh, untimed copy of in-place inputs
before each repetition),
``PARALLEL`` (default true: seis runs in parallel, so it gets a
thread-scaling curve) and ``ORIGINAL_THREADED`` (the original takes a
thread count too).
"""

#: The programs in the order of the docs.
PROGRAMS = (
    "waveform",
    "inventory",
    "xcorr",
    "cluster",
    "dvv",
    "pick",
    "polarity",
    "octo",
    "real",
    "hypoinverse",
    "nonlinloc",
    "growclust",
    "hypodd",
    "hash",
    "isola",
    "source",
    "taup",
    "surface",
    "specfem2d",
    "satsi",
    "etas",
)
