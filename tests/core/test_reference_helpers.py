"""
Tests of the core helpers that run the original programs: program lookup,
Fortran fields, working directories.
"""

from __future__ import annotations

import math
import os
import stat
import sys
from pathlib import Path

import pytest

from seis.exceptions import ProgramError, ProgramNotFoundError
from seis.test.reference import _programs as programs
from seis.test.reference import _workdir as workdir
from seis.test.reference.hypoinverse import _fortran as fortran


class TestPrograms:
    def test_lookup(self, tmp_path, monkeypatch):
        # The platform's executable name (growclust.exe on Windows).
        exe = tmp_path / programs._executable_name("growclust")
        exe.write_bytes(b"")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv(programs.BIN_DIR_ENV, str(tmp_path))
        assert programs.bin_dirs()[0] == tmp_path
        assert programs.program_path("growclust") == exe
        assert programs.available_programs()["growclust"] == exe

    @pytest.mark.skipif(os.name == "nt", reason="Windows has no execute bit")
    def test_lookup_needs_the_execute_bit(self, tmp_path, monkeypatch):
        (tmp_path / "growclust").write_bytes(b"")
        monkeypatch.setenv(programs.BIN_DIR_ENV, str(tmp_path))
        assert "growclust" not in programs.available_programs()

    def test_run(self, tmp_path, monkeypatch):
        # This Python stands in for the program, on every platform.
        monkeypatch.setattr(programs, "program_path", lambda name: Path(sys.executable))
        script = (
            "import sys; print('out'); print('err', file=sys.stderr); "
            "sys.exit(int(sys.argv[1]) if len(sys.argv) > 1 else 0)"
        )
        proc = programs.run_program("growclust", ["-c", script], cwd=tmp_path)
        assert proc.stdout.strip() == "out"
        with pytest.raises(ProgramError, match="exit code 3") as info:
            programs.run_program("growclust", ["-c", script, "3"], cwd=tmp_path)
        assert info.value.returncode == 3 and "err" in str(info.value)
        assert (
            programs.run_program(
                "growclust", ["-c", script, "3"], cwd=tmp_path, check=False
            ).returncode
            == 3
        )

    def test_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv(programs.BIN_DIR_ENV, str(tmp_path))
        with pytest.raises(ProgramNotFoundError, match="not bundled"):
            programs.program_path("hypoDD")
        with pytest.raises(ProgramNotFoundError, match="was not found"):
            programs.program_path("hash_seis")
        assert programs.package_bin_dir().name == "bin"

    def test_executable_name(self, monkeypatch):
        assert programs._executable_name("x") == ("x.exe" if os.name == "nt" else "x")


class TestFortran:
    def test_fields(self):
        assert fortran.implied(1.25, 5, 2) == "  125"
        assert fortran.implied(None, 3, 1) == "   "
        assert fortran.implied(math.nan, 3, 1) == "   "
        with pytest.raises(ValueError, match="does not fit"):
            fortran.implied(1000.0, 3, 1)
        line = "  125 1.5   abc  xy"
        assert fortran.read_field(line, 1, 5, 2) == 1.25
        assert fortran.read_field(line, 6, 9) == 1.5
        assert math.isnan(fortran.read_field(line, 10, 11))
        assert math.isnan(fortran.read_field(line, 12, 14))
        assert fortran.read_text(line, 17, 19) == "xy"


class TestWorkdir:
    def test_temporary_and_kept(self, tmp_path):
        with workdir.working_directory() as tmp:
            assert tmp.is_dir()
        assert not tmp.exists()
        kept = tmp_path / "a" / "b"
        with workdir.working_directory(kept) as path:
            assert path == kept and kept.is_dir()
        assert kept.is_dir()


def test_reference_growclust_takes_production_arguments():
    """Finding 32: the oracle's ``relocate`` takes its arguments as
    ``seis.locate.growclust.relocate`` does, so that a comparison script
    can switch between them."""
    import inspect

    import seis.locate.growclust as grow
    from seis.test.reference import growclust as reference

    def leading(function):
        params = inspect.signature(function).parameters.values()
        positional = [p.name for p in params if p.kind is p.POSITIONAL_OR_KEYWORD]
        keyword = {p.name for p in params if p.kind is p.KEYWORD_ONLY}
        return positional, "differential_times" in keyword

    assert leading(reference.relocate) == leading(grow.relocate)
    assert leading(grow.relocate) == (
        ["catalog", "stations", "velocity_model"],
        True,
    )
