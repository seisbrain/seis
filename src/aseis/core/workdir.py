"""Working directories for program runs."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def working_directory(path: str | os.PathLike | None = None) -> Generator[Path]:
    """
    Yield a directory for a program run.

    With ``path`` None a temporary directory is created and removed
    afterwards; otherwise ``path`` is created if needed and kept, which is
    useful for inspecting the files a program read and wrote.
    """
    if path is None:
        with tempfile.TemporaryDirectory(prefix="aseis-") as tmp:
            yield Path(tmp)
    else:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        yield out
