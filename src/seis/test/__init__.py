"""
The self-test, and test helpers for the bindings.

`test()` runs short checks of most programs in a few seconds, to
check an installation without the test suite:

```python
from seis import test

test.test()
```

The other functions are helpers of seis's own tests: zero-copy and
thread-pool checks for the bindings. The original programs, run as
oracles for the differential tests, are in `seis.test.reference`.
Example datasets are in `seis.examples`.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from seis.test._selftest import test


def assert_strings_moved(func, *args, **kwargs):
    """
    Call ``func(*args, **kwargs)`` (a binding returning a dict of columns,
    or one column) and assert that every text column of its result was
    moved, not copied: it is a pyarrow ``large_string`` array whose buffers
    were allocated by Rust (pyarrow's memory pool did not grow during the
    call, so pyarrow copied nothing), and ``pd.array(col, dtype="str")``
    wraps the same buffers. Numeric columns are checked as numpy moves
    (``owndata`` False, with a base). Returns the result.
    """
    import pyarrow as pa

    before = pa.total_allocated_bytes()
    result = func(*args, **kwargs)
    grown = pa.total_allocated_bytes() - before
    columns = result if isinstance(result, dict) else {"result": result}
    texts = 0
    for name, col in columns.items():
        if isinstance(col, pa.Array):
            assert col.type == pa.large_string(), f"{name}: {col.type}"
            # ArrowStringArray's private _pa_array; the stubs know only ExtensionArray
            wrapped = pd.array(col, dtype="str")._pa_array.chunk(0)  # ty: ignore[missing-attribute]
            same = [b.address for b in wrapped.buffers()[1:]]
            assert same == [b.address for b in col.buffers()[1:]], name
            texts += 1
        elif isinstance(col, np.ndarray):
            assert col.flags.owndata is False and col.base is not None, name
    assert texts, "the result has no text column"
    assert grown == 0, f"pyarrow allocated {grown} bytes: a text column was copied"
    return result


#: The names of the threads of seis's rayon pool (``seis-<i>``).
POOL_THREAD = re.compile(r"seis-[0-9]+")


def thread_census() -> dict[str, int]:
    """
    Linux only: the threads of this process by kind, from
    ``/proc/self/task/*/comm``, the main thread not counted. ``"seis"``:
    workers of seis's rayon pool (``seis-<i>``); ``"unnamed"``: threads
    with the process's own name, as rayon's global pool workers (which
    have no name) and threads of C libraries have; ``"named"``: the rest.
    """
    tasks = Path("/proc/self/task")
    if not tasks.is_dir():
        raise RuntimeError("thread_census needs Linux (/proc/self/task)")
    main = (tasks / str(os.getpid()) / "comm").read_text().strip()
    census = Counter({"seis": 0, "unnamed": 0, "named": 0})
    for task in tasks.iterdir():
        if task.name == str(os.getpid()):
            continue
        try:
            name = (task / "comm").read_text().strip()
        except FileNotFoundError:  # (the thread ended meanwhile)
            continue
        if POOL_THREAD.fullmatch(name):
            census["seis"] += 1
        else:
            census["unnamed" if name == main else "named"] += 1
    return dict(census)


# A pool worker names itself when it first runs; until then it has the
# process's name, as a worker of rayon's global pool keeps for good. So the
# census after the call is retaken until no new unnamed thread is left and
# the pool's workers are all named, or ``settle`` seconds pass: a worker
# that starts late is waited for, a global pool still fails.
_POOL_CHECK = """
import json, pickle, sys, time
from seis.test import thread_census
given = pickle.loads(sys.stdin.buffer.read())
before = thread_census()
names = {"__name__": "__pool_check__", **given}
exec(compile(sys.argv[1], "<pool check>", "exec"), names)
threads, deadline = int(sys.argv[2]), time.monotonic() + float(sys.argv[3])
after = thread_census()
while (
    after["unnamed"] > before["unnamed"] or after["seis"] < threads
) and time.monotonic() < deadline:
    time.sleep(0.01)
    after = thread_census()
print(json.dumps([before, after]))
"""


def assert_runs_on_seis_pool(
    code: str,
    *,
    given: dict | None = None,
    threads: int = 2,
    env: dict | None = None,
    timeout: float = 300,
    settle: float = 5.0,
) -> dict[str, int]:
    r"""
    Linux only: run ``code`` (Python source calling seis) in a new Python
    process with ``RAYON_NUM_THREADS=threads`` and assert that its parallel
    work ran on seis's pool, not rayon's global one: afterwards the
    process has ``threads`` ``seis-<i>`` threads and no unnamed thread
    that was not there before ``code`` ran (rayon's global pool, built on
    first use in a new process, leaves its unnamed workers running).
    Returns the census after the call (`thread_census()`). A pool worker
    names itself when it first runs, so a census that finds one still
    unnamed (or too few ``seis-<i>`` threads) is retaken for up to
    ``settle`` seconds before the check fails.

    A program test passes the calls of its entry points, and in ``given``
    their inputs by name (pickled). Inputs that ``code`` made itself would
    count too, where seis makes them on its pool:

    ```python
    from seis import core, examples
    from seis.test import assert_runs_on_seis_pool

    ex = examples.load()
    assert_runs_on_seis_pool(
        "import seis.source.hash as hash\n"
        "hash.focal_mechanisms(catalog, stations, model)\n",
        given={"catalog": ex.catalog, "model": ex.model,
               "stations": core.channel_table(ex.inventory)},
        threads=3,
    )
    ```

    ``_pool_threads()`` alone cannot show this: it builds seis's pool
    itself, whatever the program's binding used.
    """
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",  # (no library threads to confuse)
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        **(env or {}),
        "RAYON_NUM_THREADS": str(threads),
    }
    proc = subprocess.run(
        [sys.executable, "-c", _POOL_CHECK, code, str(threads), str(settle)],
        input=pickle.dumps(given or {}),
        capture_output=True,
        env=env,
        timeout=timeout,
    )
    assert proc.returncode == 0, proc.stderr.decode()[-3000:]
    before, after = json.loads(proc.stdout.strip().splitlines()[-1])
    assert before["seis"] == 0, "reading the inputs started seis's pool"
    new = after["unnamed"] - before["unnamed"]
    assert new == 0, (
        f"{new} unnamed thread(s) appeared: parallel work ran outside seis's pool "
        "(use common::detach, not py.detach)"
    )
    assert after["seis"] == threads, (
        f"{after['seis']} seis pool threads, not {threads}: the code ran no "
        "parallel work on seis's pool"
    )
    return after


__all__ = [
    "POOL_THREAD",
    "assert_runs_on_seis_pool",
    "assert_strings_moved",
    "test",
    "thread_census",
]
