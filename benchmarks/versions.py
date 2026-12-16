"""
The hardware and software of a benchmark run, recorded when it starts.

Versions come from installed package metadata, the programs' own banners
or ``--version`` output, the vendored sources (``vendor/README.md``,
NonLinLoc's ``GridLib.h``) and the reference build's CMake records.
Nothing that identifies the machine or its user is kept: no host or user
names, no paths, no kernel build strings.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path

from benchmarks import harness

#: Python packages: the seis stack, then the PyPI originals.
PACKAGES = {
    "seis": "seis",
    "NumPy": "numpy",
    "SciPy": "scipy",
    "ObsPy": "obspy",
    "pandas": "pandas",
    "xarray": "xarray",
    "PyOcto": "pyocto",
    "FilterPicker": "filterpicker",
    "SourceSpec": "sourcespec",
}


def _output(command: list[str], stdin: str = "") -> str:
    """stdout and stderr of ``command``, run in an empty directory (some
    programs write logs there), or "" where it cannot run."""
    try:
        with tempfile.TemporaryDirectory(prefix="seis-version-") as tmp:
            done = subprocess.run(
                command,
                input=stdin,
                capture_output=True,
                text=True,
                timeout=60,
                cwd=tmp,
            )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout + done.stderr


def _search(pattern: str, text: str) -> str | None:
    found = re.search(pattern, text)
    return found.group(1) if found else None


def _package(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _bin(name: str) -> str:
    return str(Path(os.environ.get("SEIS_BIN_DIR", "")) / name)


def _vendored() -> dict[str, str]:
    """Program to version from the table of ``vendor/README.md``: a
    version, or the upstream commit (shortened)."""
    out = {}
    try:
        text = (harness.ROOT / "vendor" / "README.md").read_text()
    except OSError:
        return out
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[1] not in ("Program", "---"):
            version = cells[3]
            commit = _search(r"commit ([0-9a-f]{40})", version)
            out[cells[1]] = f"commit {commit[:10]}" if commit else version
    return out


def _nonlinloc_version() -> str | None:
    path = harness.ROOT / "vendor" / "nonlinloc" / "src" / "include" / "GridLib.h"
    try:
        return _search(r'#define\s+PVER\s+"([^"]+)"', path.read_text())
    except OSError:
        return None


def _compilers() -> dict[str, str | None]:
    """The C and Fortran compilers of the reference build (its CMake
    records next to ``SEIS_BIN_DIR``), else those on the PATH."""
    out: dict[str, str | None] = {"C": None, "Fortran": None}
    bin_dir = os.environ.get("SEIS_BIN_DIR")
    if bin_dir:
        root = Path(bin_dir).resolve().parent.parent / "cmake" / "CMakeFiles"
        for lang in out:
            for f in sorted(root.glob(f"*/CMake{lang}Compiler.cmake")):
                text = f.read_text()
                ident = _search(rf'CMAKE_{lang}_COMPILER_ID "([^"]+)"', text)
                version = _search(rf'CMAKE_{lang}_COMPILER_VERSION "([^"]+)"', text)
                if ident and version:
                    out[lang] = f"{ident} {version}"
    fallback = {"C": "gcc", "Fortran": "gfortran"}
    for lang, name in fallback.items():
        if out[lang] is None:
            version = _search(
                r"(\d+\.\d+\.\d+)\s*$", _output([name, "--version"]).split("\n")[0]
            )
            out[lang] = f"GNU {version}" if version else None
    return out


def _seisdvv() -> str | None:
    try:
        from seis.test.reference.dvv import core
    except ImportError:
        return None
    if core.project() is None:
        return None
    return f"commit {core.SEISDVV_COMMIT[:10]}"


def software() -> dict[str, str | None]:
    """Name to version of everything a run uses, None where absent."""
    out: dict[str, str | None] = {"Python": platform.python_version()}
    out |= {label: _package(name) for label, name in PACKAGES.items()}
    out["Rust"] = _search(r"rustc (\S+)", _output(["rustc", "--version"]))
    vendored = _vendored()
    banner = _output([_bin("hyp2000")], stdin="stop\n")
    out["Hypoinverse"] = _search(r"VERSION (\S+)", banner)
    out["HASH"] = vendored.get("HASH")
    out["GrowClust"] = (
        vendored.get("GrowClust") if Path(_bin("growclust")).exists() else None
    )
    nll = _nonlinloc_version()
    if Path(_bin("NLLoc")).exists() and nll:
        commit = vendored.get("NonLinLoc")
        out["NonLinLoc"] = f"{nll} ({commit})" if commit else nll
    else:
        out["NonLinLoc"] = None
    hypodd = _search(r"hypoDD \(v([^)]+)\)", _output([_bin("hypoDD")]))
    commit = vendored.get("HypoDD")
    out["hypoDD"] = f"{hypodd} ({commit})" if hypodd and commit else hypodd
    out["ph2dt"] = _search(r"ph2dt \(v([^)]+)\)", _output([_bin("ph2dt")]))
    out["SeisDvv.jl"] = _seisdvv()
    julia = _output([os.environ.get("SEIS_JULIA", "julia"), "--version"])
    out["Julia"] = _search(r"julia version (\S+)", julia)
    for lang, version in _compilers().items():
        out[f"{lang} compiler"] = version
    return out


def _physical_cores() -> int | None:
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return None
    cores = set()
    for block in text.split("\n\n"):
        package = _search(r"physical id\s*:\s*(\d+)", block)
        core = _search(r"core id\s*:\s*(\d+)", block)
        if package is not None and core is not None:
            cores.add((package, core))
    return len(cores) or None


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _memory_gb() -> int | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    except (ValueError, OSError, AttributeError):
        return None


def hardware(logical_cpus: int) -> dict:
    """CPU model, core counts, memory and OS (name and major.minor only)."""
    release = ".".join(re.findall(r"\d+", platform.release())[:2])
    return {
        "cpu": _cpu_model(),
        "physical_cores": _physical_cores(),
        "logical_cpus": logical_cpus,
        "memory_gb": _memory_gb(),
        "os": f"{platform.system()} {release}".strip(),
    }
