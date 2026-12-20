"""How far a long call is, shown where someone looks on."""

from __future__ import annotations

import sys
import time

#: A call shorter than this (s) shows nothing.
_AFTER = 1.0


class Progress:
    """A count on one line of a terminal or a notebook, from the second
    after the start on: ``120 of 4000 patches written (3 %)``."""

    def __init__(self, total: int, what: str):
        self.total, self.what = total, what
        self._start = time.monotonic()
        self._shown = False
        self._watched = sys.stderr is not None and (
            sys.stderr.isatty() or type(sys.stderr).__module__.startswith("ipykernel")
        )

    def __enter__(self) -> Progress:
        return self

    def update(self, done: int) -> None:
        """Say that ``done`` of them are."""
        if self._watched and time.monotonic() - self._start >= _AFTER:
            share = 100 * done // self.total
            text = f"\r{done} of {self.total} {self.what} ({share} %)"
            print(text, end="", file=sys.stderr, flush=True)
            self._shown = True

    def __exit__(self, *_) -> None:
        if self._shown:
            print(file=sys.stderr)
