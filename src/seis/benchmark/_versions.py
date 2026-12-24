"""
The hardware and software of a benchmark run, recorded when it starts.

Versions come from installed package metadata, the programs' own banners
or ``--version`` output, the vendored sources the reference programs were
built from (``vendor/README.md``, NonLinLoc's ``GridLib.h``) and the
reference build's CMake records.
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
from importlib import import_module
from pathlib import Path

from seis.benchmark._programs import _python

#: Python packages: the seis stack, then the PyPI originals.
PACKAGES = {
    "seis": "seis",
    "NumPy": "numpy",
    "SciPy": "scipy",
    "ObsPy": "obspy",
    "pandas": "pandas",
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


def _bin(name: str) -> str | None:
    """The path of a reference program, found as `seis.test.reference`
    finds it, else None."""
    from seis.exceptions import ProgramNotFoundError
    from seis.test.reference._programs import program_path

    try:
        return str(program_path(name))
    except ProgramNotFoundError:
        return None


def _banner(name: str, pattern: str, stdin: str = "") -> str | None:
    """``pattern``'s group in what reference program ``name`` prints, None
    where it is missing."""
    path = _bin(name)
    return None if path is None else _search(pattern, _output([path], stdin))


def checkout() -> Path | None:
    """The root of the source checkout seis runs from (an editable
    install), else None."""
    root = Path(__file__).resolve().parents[3]
    if (root / ".git").exists() and (root / "src" / "seis").is_dir():
        return root
    return None


def _cmake() -> Path | None:
    """The CMake folder of the reference build the reference programs come
    from (``scripts/build_reference.sh``), else None."""
    from seis.test.reference import _programs

    found = _programs.available_programs()
    if not found:
        return None
    return next(iter(found.values())).resolve().parents[2] / "cmake"


def sources() -> Path | None:
    """The source tree with ``vendor/``: the one the reference build was
    made from, else the checkout seis runs from, else None."""
    cmake = _cmake()
    if cmake is not None:
        try:
            text = (cmake / "CMakeCache.txt").read_text()
        except OSError:
            text = ""
        root = _search(r"CMAKE_HOME_DIRECTORY:INTERNAL=(.+)", text)
        if root and (Path(root) / "vendor").is_dir():
            return Path(root)
    return checkout()


def _vendored() -> dict[str, str]:
    """Program to version from the table of ``vendor/README.md``: a
    version, or the upstream commit (shortened)."""
    out = {}
    root = sources()
    if root is None:
        return out
    try:
        text = (root / "vendor" / "README.md").read_text()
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
    root = sources()
    if root is None:
        return None
    path = root / "vendor" / "nonlinloc" / "src" / "include" / "GridLib.h"
    try:
        return _search(r'#define\s+PVER\s+"([^"]+)"', path.read_text())
    except OSError:
        return None


def _compilers() -> dict[str, str | None]:
    """The C and Fortran compilers of the reference build (its CMake
    records next to ``SEIS_BIN_DIR``), else those on the PATH."""
    out: dict[str, str | None] = {"C": None, "Fortran": None}
    cmake = _cmake()
    if cmake is not None:
        root = cmake / "CMakeFiles"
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


#: The ISOLA release `scripts/build_reference.sh` builds.
ISOLA_RELEASE = "ISOLA-BaBoo 2024 (doi:10.5281/zenodo.16745285)"

#: The SPECFEM2D that ``cmake/specfem2d`` downloads and builds.
SPECFEM2D_RELEASE = "8.1.0 (commit dc4b65367c)"

#: The originals' entries of `software`, besides `PACKAGES`.
ORIGINALS = (
    "Hypoinverse",
    "HASH",
    "ISOLA",
    "REAL",
    "Computer Programs in Seismology",
    "SPECFEM2D",
    "GrowClust",
    "NonLinLoc",
    "hypoDD",
    "ph2dt",
    "SeisDvv.jl",
    "Julia",
    "pySATSI",
    "etas",
    "C compiler",
    "Fortran compiler",
)


def software(originals: bool = True) -> dict[str, str | None]:
    """Name to version of everything a run uses, None where absent; without
    ``originals`` the original programs are not looked for (None)."""
    out: dict[str, str | None] = {"Python": platform.python_version()}
    out |= {label: _package(name) for label, name in PACKAGES.items()}
    out["Rust"] = _search(r"rustc (\S+)", _output(["rustc", "--version"]))
    if not originals:
        return out | dict.fromkeys(ORIGINALS)
    vendored = _vendored()
    out["Hypoinverse"] = _banner("hyp2000", r"VERSION (\S+)", stdin="stop\n")
    out["HASH"] = vendored.get("HASH") if _bin("hash_seis") else None
    # Built from the Zenodo release whose MD5 cmake/isola checks.
    out["ISOLA"] = ISOLA_RELEASE if _bin("isola_nocova") else None
    out["SPECFEM2D"] = SPECFEM2D_RELEASE if _bin("xspecfem2D") else None
    out["GrowClust"] = vendored.get("GrowClust") if _bin("growclust") else None
    # (their rows of the table say more than the name)
    for name, program in (
        ("REAL", "REAL"),
        ("Computer Programs in Seismology", "srfdis96"),
    ):
        version = next((v for k, v in vendored.items() if name in k), None)
        out[name] = version if _bin(program) else None
    nll = _nonlinloc_version()
    if _bin("NLLoc") and nll:
        commit = vendored.get("NonLinLoc")
        out["NonLinLoc"] = f"{nll} ({commit})" if commit else nll
    else:
        out["NonLinLoc"] = None
    hypodd = _banner("hypoDD", r"hypoDD \(v([^)]+)\)")
    commit = vendored.get("HypoDD")
    out["hypoDD"] = f"{hypodd} ({commit})" if hypodd and commit else hypodd
    out["ph2dt"] = _banner("ph2dt", r"ph2dt \(v([^)]+)\)")
    out["SeisDvv.jl"] = _seisdvv()
    julia = _output([os.environ.get("SEIS_JULIA", "julia"), "--version"])
    out["Julia"] = _search(r"julia version (\S+)", julia)
    for name in ("satsi", "etas"):
        program = import_module(f"seis.benchmark._programs.{name}")
        out[program.SHORT] = _python.version(program.VARIABLE, program.SHORT)
    for lang, version in _compilers().items():
        out[f"{lang} compiler"] = version
    return out


#: Where Linux describes the CPUs.
CPUINFO = Path("/proc/cpuinfo")


def _cpuinfo() -> str:
    try:
        return CPUINFO.read_text()
    except OSError:
        return ""


def _physical_cores() -> int | None:
    cores = set()
    for block in _cpuinfo().split("\n\n"):
        package = _search(r"physical id\s*:\s*(\d+)", block)
        core = _search(r"core id\s*:\s*(\d+)", block)
        if package is not None and core is not None:
            cores.add((package, core))
    return len(cores) or None


def _cpu_model() -> str:
    model = _search(r"(?m)^model name\s*:\s*(.+)$", _cpuinfo())
    return model.strip() if model else (platform.processor() or platform.machine())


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
