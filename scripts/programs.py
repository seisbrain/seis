"""Keep every list of seis's programs the same as docs/programs.toml.

Lists that are only lists are written from that file, between two marker lines:
the sidebars of docs/great-docs.yml, the licence table of docs/about/00-seis.qmd
and the import aliases of docs/user_guide/basics.qmd. Those that are code, or
text for readers, are written by hand and compared with the file, both ways.

Usage::

    python scripts/programs.py          # write the lists, say what is missing
    python scripts/programs.py --check  # only say what is out of date or missing

Exits with status 1 while anything is missing. Needs only Python 3.11 or newer.
"""

import argparse
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = "docs/programs.toml"
TEXTS = ("name", "does", "task", "package", "import", "about", "original", "licence")
LISTS = ("functions", "crates", "papers", "selftest", "oracle_tests", "benchmarks")

# What the places written by hand hold besides the programs.
CRATES = {f"seis-{n}" for n in ("check", "core", "eikonal", "py", "testsupport", "xml")}
GUIDES = {"basics", "check_picks", "citations", "earth_models", "installation"}
GUIDES |= {"workflow"}
ABOUT = {"00-seis", "conventions", "shared_methods"}
#: The tasks whose programs the tutorial's "Which program?" helps to choose.
CHOICES = {"Picking", "Association", "Location", "Source"}


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def found(path, pattern):
    """What the group of ``pattern`` finds in the file ``path``, line by line."""
    return re.findall(pattern, read(path), re.M)


def names(pattern):
    """The names, without a suffix, of the files or folders of ``pattern``."""
    return [path.stem for path in ROOT.glob(pattern)]


def load():
    programs = tomllib.loads(read(LIST))
    kinds = dict.fromkeys(TEXTS, str) | dict.fromkeys(LISTS, list)
    for entry, program in programs.items():
        if {key: type(value) for key, value in program.items()} != kinds:
            wrong = sorted(kinds.keys() ^ program.keys()) or "a value of a wrong type"
            sys.exit(f"{LIST}: [{entry}] lacks, or should not have, {wrong}")
    return programs


def sidebar(pages, indent):
    """The sections of a sidebar, from its (task, page) pairs."""
    lines = []
    for task in dict.fromkeys(task for task, _ in pages):
        lines += [f"- section: {task}", "  contents:"]
        lines += dict.fromkeys(f"    - {page}.qmd" for t, page in pages if t == task)
    return [indent + line for line in lines]


def licences(programs):
    lines = ["| Program | Original | Licence of the original |", "|---|---|---|"]
    for p in programs.values():
        if p["original"]:
            link = f"[{p['name']}]({p['about']}.qmd)"
            lines.append(f"| {link} | {p['original']} | {p['licence']} |")
    return ["", *lines, ""]


def imports(programs):
    does = {}
    for p in programs.values():
        does.setdefault(p["import"], []).append(p["does"])
    lines = [f"| `{how}` | {'; '.join(what)} |" for how, what in does.items()]
    return ["", "| Import | Module |", "|---|---|", *lines, "", ": {.table-stack}", ""]


def written(programs):
    """The new text of each file with a list that this script writes."""
    guides = [(p["task"], entry) for entry, p in programs.items()]
    about = [(p["task"], p["about"]) for p in programs.values() if p["about"]]
    texts = {}
    for path, block, lines in [
        ("docs/great-docs.yml", "guides", sidebar(guides, "  ")),
        ("docs/great-docs.yml", "about pages", sidebar(about, "      ")),
        ("docs/about/00-seis.qmd", "licences", licences(programs)),
        ("docs/user_guide/basics.qmd", "imports", imports(programs)),
    ]:
        text = texts.get(path) or read(path)
        marked = rf"programs\.py writes the {block} .*\n((?:.*\n)*?).*programs\.py: end"
        start, end = re.search(marked, text).span(1)
        texts[path] = text[:start] + "\n".join([*lines, ""]) + text[end:]
    return texts


def init(package):
    return read(f"src/{package.replace('.', '/')}/__init__.py")


def lazy(package):
    """The modules that ``package`` imports on first access."""
    return re.findall(r'"(\w+)"', re.search(r"modules=\(([^)]*)\)", init(package))[1])


def by_hand(programs):
    """Each place written by hand: where, the names it has, those the programs
    need there, and those it has besides (None: it may have any)."""
    values = programs.values()
    need = {key: {name for p in values for name in p[key]} for key in LISTS}
    crates = need["crates"]
    yield "crates/", names("crates/seis-*"), crates, CRATES
    for path, pattern in [
        ("Cargo.toml", r'^  "crates/(.+)",$'),
        ("crates/seis-py/Cargo.toml", r"^(seis-\w+) = "),
    ]:
        yield path, found(path, pattern), crates, CRATES
    bindings = {name.removeprefix("seis-") for name in crates}
    path, other = "crates/seis-py/src/lib.rs", {"common", "patch"}
    yield f"{path} (mod)", found(path, r"^mod (\w+);"), bindings, other
    added = found(path, r'add_submodule\(m, "(\w+)"')
    yield f"{path} (add_submodule)", added, bindings, other
    # (what is left of seis-waveform reads no bytes; its callers are fuzzed)
    fuzzed = bindings - {"waveform"}
    yield "fuzz/", names("fuzz/*"), fuzzed, {"core", "support"}

    packages = {p["package"] for p in values} - {"seis"}
    parents = sorted({package.rpartition(".")[0] for package in packages})
    modules = {f"{parent}.{name}" for parent in parents for name in lazy(parent)}
    besides = {name for name in modules if name.count(".") == 1}  # namespaces
    besides |= {"seis.source.core", "seis.synthetic.wholespace"}
    yield "modules= of the __init__.py of a task", modules, packages, besides
    documented = (modules | packages) - {"seis.source.core"}
    for parent in parents:
        named = re.findall(r"`(seis\.[\w.]+)`", init(parent).split('"""')[1])
        needed = {name for name in documented if name.startswith(f"{parent}.")}
        yield f"the docstring of {parent}", named, needed, None

    path = "src/seis/citations/references.bib"
    yield path, found(path, r"^@\w+\{(.+),$"), need["papers"], None
    path = "src/seis/test/_selftest.py"
    checks = found(path, r'^    \("(.+)", _check_\w+\),$')
    yield f"{path} (CHECKS)", checks, need["selftest"], {"example data"}
    path = "src/seis/benchmark/_programs/__init__.py"
    yield path, found(path, r'^    "(\w+)",$'), need["benchmarks"], set()
    tests = {name.removeprefix("test_") for name in names("tests/oracle_tests/test_*")}
    yield "tests/oracle_tests/", tests, need["oracle_tests"], {"benchmark"}

    yield "docs/user_guide/", names("docs/user_guide/*.qmd"), set(programs), GUIDES
    about = {p["about"] for p in values} - {""}
    yield "docs/about/", names("docs/about/*.qmd"), about, ABOUT
    originals = {entry for entry, p in programs.items() if p["original"]}
    path = "docs/index.qmd"
    cards = found(path, r"^\[.*\]\(user-guide/(\w+)\.qmd\)\{\.gd-cta-card\}")
    yield f"{path} (cards)", cards, originals, set()
    path = "docs/user_guide/workflow.qmd"
    table = read(path).split("## Which program?")[1].split("\n## ")[0]
    choices = {entry for entry, p in programs.items() if p["task"] in CHOICES}
    linked = re.findall(r"\]\((\w+)\.qmd\)", table)
    yield f"{path} (Which program?)", linked, choices, None
    path = "docs/great-docs.yml"
    functions = {f"{p['package']}.{name}" for p in values for name in p["functions"]}
    listed = {f"seis.{name}" for name in found(path, r"^ +- (?:name: )?([\w.]+)$")}
    yield f"{path} (reference)", listed, functions, None


def missing(programs):
    """What the places written by hand lack, and what the list lacks."""
    for where, has, needed, besides in by_hand(programs):
        count = Counter(has)
        yield from (f"{where} lacks {name}" for name in sorted(needed - count.keys()))
        if besides is not None:
            for name in sorted(count.keys() - needed - besides):
                yield f"{LIST} lacks {name}, which {where} has"
            twice = [name for name in count if count[name] > 1]
            yield from (f"{where} has {name} twice" for name in twice)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="write nothing")
    check = parser.parse_args().check
    programs = load()
    problems = []
    for path, text in written(programs).items():
        if check and text != read(path):
            problems.append(f"{path} is out of date: run python scripts/programs.py")
        elif text != read(path):
            (ROOT / path).write_text(text, encoding="utf-8")
    if problems := [*problems, *missing(programs)]:
        sys.exit("\n".join(problems))


if __name__ == "__main__":
    main()
