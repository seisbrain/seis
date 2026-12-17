"""The ``seis`` command line: its subcommands, ``--help``, ``--version``,
``seis test`` and the installed console script."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
import sysconfig
from pathlib import Path

import pandas as pd
import pytest

import seis
from seis import _cli
from seis.test import _selftest


def console_script() -> Path:
    """The ``seis`` script of this environment."""
    name = "seis.exe" if os.name == "nt" else "seis"
    path = Path(sysconfig.get_path("scripts")) / name
    assert path.is_file(), f"the seis console script is not installed: {path}"
    return path


def test_help_lists_every_subcommand(capsys):
    with pytest.raises(SystemExit) as exit_:
        _cli.main(["--help"])
    assert exit_.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: seis ")
    for command in ("test", "benchmark", "citations"):
        assert f"    {command} " in out


@pytest.mark.parametrize("command", ["test", "benchmark", "citations"])
def test_each_subcommand_has_help(capsys, command):
    with pytest.raises(SystemExit) as exit_:
        _cli.main([command, "--help"])
    assert exit_.value.code == 0
    assert capsys.readouterr().out.startswith(f"usage: seis {command} ")


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_:
        _cli.main(["--version"])
    assert exit_.value.code == 0
    assert capsys.readouterr().out == f"seis {seis.__version__}\n"


@pytest.mark.parametrize("argv", [[], ["nope"]])
def test_a_missing_or_unknown_command_is_an_error(capsys, argv):
    with pytest.raises(SystemExit) as exit_:
        _cli.main(argv)
    assert exit_.value.code == 2
    assert "seis: error:" in capsys.readouterr().err


@pytest.mark.parametrize(("status", "code"), [("ok", 0), ("skipped", 0), ("FAILED", 1)])
def test_seis_test_exits_with_the_status(monkeypatch, status, code):
    def fake():
        return pd.DataFrame({"check": ["a", "b"], "status": ["ok", status]})

    monkeypatch.setattr(_selftest, "test", fake)
    assert _cli.main(["test"]) == code


def test_python_m_seis_runs_the_command_line(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["seis", "--version"])
    with pytest.raises(SystemExit) as exit_:
        runpy.run_module("seis", run_name="__main__")
    assert exit_.value.code == 0
    assert capsys.readouterr().out == f"seis {seis.__version__}\n"


def test_the_console_script_runs_the_self_test():
    done = subprocess.run(
        [str(console_script()), "test"], capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert ", 0 FAILED, " in done.stdout


def test_the_console_script_reports_its_version_and_errors():
    script = str(console_script())
    done = subprocess.run([script, "--version"], capture_output=True, text=True)
    assert (done.returncode, done.stdout) == (0, f"seis {seis.__version__}\n")
    done = subprocess.run([script, "nope"], capture_output=True, text=True)
    assert done.returncode == 2
    assert "invalid choice: 'nope'" in done.stderr


def test_help_does_not_import_the_heavy_modules():
    code = (
        "import sys\n"
        "from seis import _cli\n"
        "_cli.parser()\n"
        "heavy = ['numpy', 'pandas', 'obspy', 'xarray', 'seis._seis']\n"
        "print([m for m in heavy if m in sys.modules])\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"
