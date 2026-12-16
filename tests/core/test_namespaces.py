"""The namespaces of ``import seis``: task namespaces and program
subpackages imported on first access and listed by ``dir()`` (finding 32)."""

from __future__ import annotations

import subprocess
import sys

import pytest

import seis

#: Task namespaces and the program subpackages each imports on access.
PROGRAMS = {
    "associate": ["octo"],
    "locate": ["growclust", "hypodd", "hypoinverse", "nonlinloc"],
    "pick": ["seisbench"],
    "source": ["hash"],
}


def test_import_seis_alone_reaches_every_namespace():
    """In a fresh interpreter: ``import seis`` imports no task namespace
    nor ObsPy, and ``seis.<task>.<program>`` works without further
    imports."""
    code = (
        "import sys, seis\n"
        "loaded = [m for m in ('seis.locate', 'seis.waveform', 'obspy') "
        "if m in sys.modules]\n"
        "assert not loaded, loaded\n"
        "print(seis.locate.hypoinverse.locate.__name__, "
        "seis.associate.octo.associate.__name__, "
        "seis.source.hash.focal_mechanisms.__name__, seis.read.__name__)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["locate", "associate", "focal_mechanisms", "read"]


def test_dir_lists_the_lazy_names():
    names = dir(seis)
    for name in ("read", "Stream", "Trace", "Inventory", "read_inventory"):
        assert name in names
    for name in ("associate", "core", "io", "locate", "pick", "source", "waveform"):
        assert name in names
    for task, programs in PROGRAMS.items():
        module = getattr(seis, task)
        assert set(programs) <= set(dir(module))
        for program in programs:
            assert getattr(module, program).__name__ == f"seis.{task}.{program}"
    # the namespace's own names stay listed
    assert "catalog_differential_times" in dir(seis.locate)


@pytest.mark.parametrize("module", [seis, seis.locate, seis.associate])
def test_unknown_names_raise_attribute_errors(module):
    with pytest.raises(AttributeError, match="has no attribute 'nope'"):
        module.nope  # noqa: B018
