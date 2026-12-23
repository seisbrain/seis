"""Third-party licence notices ship with every distribution."""

from importlib.metadata import distribution
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Notices of code ported into the extension; listed explicitly so that a
# deleted or renamed file fails here instead of silently leaving the glob.
REQUIRED = [
    "LICENSE",
    "THIRD_PARTY_LICENSES.txt",
    "crates/seis-catalog/LICENSE-ETAS",
    "crates/seis-catalog/LICENSE-FAULTNVC",
    "crates/seis-hspec96/LICENSE-CPS",
    "crates/seis-specfem2d/LICENSE-SPECFEM2D",
    "crates/seis-surface/LICENSE-CPS",
    "crates/seis-isola/LICENSE-ISOLA",
    "crates/seis-octo/LICENSE-PYOCTO",
    "crates/seis-pick/LICENSE-FILTERPICKER",
    "crates/seis-real/LICENSE-REAL",
    "crates/seis-waveform/LICENSE-NUMPY",
    "crates/seis-waveform/LICENSE-SCIPY",
    "crates/seis-xcorr/LICENSE-DETEX",
    "src/seis/core/LICENSE-OBSPLUS",
]
NOTICES = sorted(
    {
        *REQUIRED,
        *(p.relative_to(ROOT).as_posix() for p in ROOT.glob("crates/*/LICENSE-*")),
    }
)


@pytest.mark.parametrize("path", NOTICES)
def test_notice_is_shipped_unchanged(path):
    dist = distribution("seis")

    assert path in dist.metadata.get_all("License-File")
    text = dist.read_text(f"licenses/{path}")
    if path.startswith("src/") and not (ROOT / "src").exists():
        # CI tests an installed wheel with src/ removed
        assert "GNU LESSER GENERAL PUBLIC LICENSE" in text
    else:
        assert text == (ROOT / path).read_text()
