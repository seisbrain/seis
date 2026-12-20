"""Write THIRD_PARTY_LICENSES.txt: the licence texts of the Rust crates
compiled into seis's extension.

The crates are the runtime (normal) dependencies of ``seis-py`` on every
platform seis builds wheels for; build scripts, proc macros and their
dependencies run only at compile time and are left out. Each crate's
top-level licence and notice files are copied; ``-sys`` crates also
contribute the licence files of the C sources they bundle. Identical texts
are printed once, under the list of crates that carry them.

Usage::

    python scripts/third_party_notices.py          # rewrite the file
    python scripts/third_party_notices.py --check  # fail if it is stale

Needs ``cargo`` and the crates' sources (``cargo fetch --locked``).
"""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "THIRD_PARTY_LICENSES.txt"
MANIFEST = ROOT / "crates" / "seis-py" / "Cargo.toml"
# The targets of the wheel matrix in .github/workflows/test.yaml.
TARGETS = [
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-musl",
    "x86_64-apple-darwin",
    "aarch64-apple-darwin",
    "x86_64-pc-windows-msvc",
]
PREFIXES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT")
#: Crates published without their licence files, and the crate of the same
#: repository (and licence) whose files they carry, as reviewed by hand:
#: their sources are of one release of the repository.
LICENCE_FROM = {"tract-extra": "tract-core", "nom-language": "nom"}
#: Crates published without licence files whose siblings have none either,
#: and the folder of `scripts/licences` with those of their repository at the
#: commit they were published from (their ``.cargo_vcs_info.json``).
LICENCE_COPY = {
    (name, "0.13.0"): "netcdf-rust-b3b1fff" for name in ("hdf5-core", "hdf5-reader")
}


def _metadata(target):
    out = subprocess.run(
        [
            "cargo",
            "metadata",
            "--format-version=1",
            "--locked",
            f"--filter-platform={target}",
            f"--manifest-path={MANIFEST}",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out)


def _runtime_crates(meta):
    """Third-party packages linked into seis-py for one target."""
    packages = {p["id"]: p for p in meta["packages"]}
    deps = {n["id"]: n["deps"] for n in meta["resolve"]["nodes"]}
    workspace = set(meta["workspace_members"])
    root = next(i for i in workspace if packages[i]["name"] == "seis-py")
    seen, stack = set(), [root]
    while stack:
        for dep in deps[stack.pop()]:
            pkg = packages[dep["pkg"]]
            normal = any(k["kind"] is None for k in dep["dep_kinds"])
            macro = all(
                "proc-macro" in t["kind"]
                for t in pkg["targets"]
                if "lib" in t["kind"] or "proc-macro" in t["kind"]
            )
            if normal and not macro and dep["pkg"] not in seen:
                seen.add(dep["pkg"])
                stack.append(dep["pkg"])
    return [packages[i] for i in seen if i not in workspace]


def _licence_files(pkg):
    base = Path(pkg["manifest_path"]).parent
    files = [
        p for p in base.iterdir() if p.is_file() and p.name.upper().startswith(PREFIXES)
    ]
    if pkg["name"].endswith("-sys"):
        files += [
            p
            for p in base.rglob("*")
            if p.is_file()
            and p.parent != base
            and p.name.upper().startswith(PREFIXES)
            and "test" not in p.parts
        ]
    return sorted(files)


def render():
    crates = {}
    for target in TARGETS:
        for pkg in _runtime_crates(_metadata(target)):
            crates[(pkg["name"], pkg["version"])] = pkg
    texts = defaultdict(list)
    missing = []
    for key in sorted(crates):
        pkg = crates[key]
        files, source = _licence_files(pkg), pkg
        if not files and pkg["name"] in LICENCE_FROM:
            # Published without its licence files: those of the reviewed
            # sibling, if it is here with the same repository and licence.
            for other in crates.values():
                if (
                    other["name"] == LICENCE_FROM[pkg["name"]]
                    and other.get("repository") == pkg.get("repository")
                    and other["license"] == pkg["license"]
                ):
                    files, source = _licence_files(other), other
                    break
        if not files and key in LICENCE_COPY:
            folder = ROOT / "scripts" / "licences" / LICENCE_COPY[key]
            files = sorted(folder.iterdir())
        if not files:
            missing.append(f"{pkg['name']} {pkg['version']}")
        for path in files:
            base = Path(source["manifest_path"]).parent
            copied = not path.is_relative_to(base)
            rel = path.name if copied else path.relative_to(base).as_posix()
            label = f"{pkg['name']} {pkg['version']} ({pkg['license']}): {rel}"
            if copied:
                label += f" of {pkg['repository']}"
            elif source is not pkg:
                label += f" of {source['name']} {source['version']}, same repository"
            texts[path.read_text(encoding="utf-8", errors="replace").strip()].append(
                label
            )
    if missing:
        sys.exit(f"no licence file found for: {', '.join(missing)}")
    lines = [
        "Third-party software compiled into seis's extension module",
        "",
        f"{len(crates)} Rust crates, linked into seis._seis on at least one of:",
        ", ".join(TARGETS) + ".",
        "Generated by scripts/third_party_notices.py; do not edit.",
    ]
    for text, labels in sorted(texts.items(), key=lambda item: item[1][0]):
        lines += ["", "=" * 78, *labels, "=" * 78, "", text]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="fail if the file is out of date"
    )
    args = parser.parse_args()
    text = render()
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            sys.exit(
                f"{OUT.name} is out of date: run python scripts/third_party_notices.py"
            )
        return
    OUT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
