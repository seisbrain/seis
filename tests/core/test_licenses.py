"""Third-party licence notices ship with every distribution."""

from importlib.metadata import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_every_ported_programs_licence_is_in_the_package_metadata():
    shipped = set(metadata("seis").get_all("License-File"))
    notices = {p.relative_to(ROOT).as_posix() for p in ROOT.glob("crates/*/LICENSE-*")}

    assert notices, "no third-party licence files found under crates/"
    assert notices | {"LICENSE"} <= shipped
