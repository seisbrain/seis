"""How much memory this process can still take."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

#: Where Linux shows a process, the memory and the groups that limit it.
_ROOT = Path("/")


def free_memory() -> int | None:
    """The bytes of memory that can be used before the system swaps, or
    before a group this process is in (a container, a job of a cluster, a
    unit of systemd) is stopped; None where the system does not say."""
    if sys.platform == "win32":
        return _windows()
    try:
        free = [_kilobytes(_ROOT / "proc/meminfo")["MemAvailable"] * 1024]
    except (OSError, KeyError, ValueError):  # (macOS, or an old Linux)
        try:
            free = [os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")]
        except (OSError, ValueError):
            return None
    return max(0, min([*free, *_left(_ROOT)]))


def _kilobytes(path: Path) -> dict[str, int]:
    """The numbers of a file of lines as `name: 12 kB` or `name 12`."""
    lines = (line.replace(":", " ").split() for line in path.read_text().splitlines())
    return {words[0]: int(words[1]) for words in lines if len(words) > 1}


def _left(root: Path) -> Iterator[int]:
    """What each memory group of this process has left of its limit, from
    the group up to the one that holds them all, of either version of
    Linux's control groups."""
    try:
        groups = (root / "proc/self/cgroup").read_text().splitlines()
    except OSError:
        return
    for line in groups:
        _, controllers, path = line.split(":", 2)
        if not controllers:
            top, names, prefix = "", ("memory.max", "memory.current"), ""
        elif "memory" in controllers.split(","):
            names = ("memory.limit_in_bytes", "memory.usage_in_bytes")
            top, prefix = "memory", "total_"
        else:
            continue
        inner = PurePosixPath(path.lstrip("/"))
        if ".." in inner.parts:  # (a group outside of those shown here)
            inner = PurePosixPath()
        for group in (inner, *inner.parents):
            folder = root / "sys/fs/cgroup" / top / group
            try:
                limit, used = ((folder / name).read_text().strip() for name in names)
                if limit == "max":
                    continue
                # (pages of files are given back before the limit is reached)
                held = _kilobytes(folder / "memory.stat")
                pages = sum(
                    held.get(f"{prefix}{kind}_file", 0)
                    for kind in ("active", "inactive")
                )
                yield int(limit) - (int(used) - pages)
            except (OSError, ValueError):  # (one that sets no limit)
                continue


def _windows() -> int | None:
    """The free physical memory, as Windows states it."""
    if sys.platform != "win32":  # (for the type checker)
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            *(
                (name, ctypes.c_ulonglong)
                for name in (
                    "total_physical",
                    "free_physical",
                    "total_page_file",
                    "free_page_file",
                    "total_virtual",
                    "free_virtual",
                    "free_extended_virtual",
                )
            ),
        ]

    status = Status(length=ctypes.sizeof(Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.free_physical
