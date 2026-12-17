"""``seis citations``: what a project should cite (`seis.citations.scan`)."""

from __future__ import annotations

from seis.citations._bib import STYLES


def add(commands) -> None:
    sub = commands.add_parser(
        "citations",
        help="list what to cite for the seis functions a project uses",
        description="Read Python files, marimo and Jupyter notebooks (without "
        "running them), find the seis functions, classes and modules they use, "
        "and list the references to cite for them: the original programs, their "
        "papers and the methods, with the uses that need each. Method calls on "
        "objects (st.filter()) are not followed; the function that made the "
        "object is the use. Exits with status 0, also when nothing is found.",
    )
    sub.add_argument(
        "paths",
        nargs="*",
        default=["."],
        metavar="PATH",
        help="files, directories (searched recursively) or glob patterns "
        "(default: the current directory)",
    )
    sub.add_argument(
        "--format",
        choices=STYLES,
        default="text",
        help="output format (default: text)",
    )
    sub.add_argument("--output", metavar="FILE", help="write to FILE, not stdout")
    sub.set_defaults(run=run, parser=sub)


def _where(path: str, cell, line: int) -> str:
    return f"{path}[cell {cell}]:{line}" if cell is not None else f"{path}:{line}"


def report(paths, style: str = "text") -> str:
    """The references ``paths`` need, with their uses, in ``style``."""
    import json
    import os

    from seis.citations import _bib, _scan
    from seis.citations._marks import keys_of

    found, uses, errors = _scan.scan_paths(paths)
    by_key: dict[str, dict[str, list[str]]] = {}
    for use in uses:
        for key in keys_of(use.name):
            names = by_key.setdefault(key, {})
            names.setdefault(use.name, [])
            where = _where(use.path, use.cell, use.line)
            if where not in names[use.name]:
                names[use.name].append(where)
    order = sorted(by_key, key=lambda key: key != _bib.SEIS)  # seis first
    refs = _bib.lookup(order)
    files = sorted({os.fspath(u.path) for u in uses})
    seis_files = sorted({u.path for u in uses if u.name.split(".")[0] == "seis"})
    summary = (
        f"{len(uses)} uses in {len(files)} of {len(found)} files; "
        f"cite {len(refs)} references."
        if refs
        else f"No use of seis or ObsPy found in {len(found)} files."
    )

    def listed(key: str) -> list[tuple[str, list[str]]]:
        if key == _bib.SEIS:
            return [("every use of seis", seis_files)]
        return list(by_key[key].items())

    if style == "json":
        out = {
            "files": [os.fspath(p) for p in found],
            "references": [
                {**entry, "uses": by_key[entry["key"]]} for entry in _bib.as_json(refs)
            ],
            "errors": [{"where": w, "message": m} for w, m in errors],
        }
        return json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    lines: list[str] = []
    if style == "bibtex":
        lines.append(f"% seis citations: {summary}")
        for ref in refs:
            lines.append("")
            for name, where in listed(ref.key):
                lines.append(f"% {name}: {', '.join(where)}")
            lines.append(_bib.bibtex(ref))
    else:
        md = style == "markdown"
        lines.append(f"seis citations: {summary}")
        for i, ref in enumerate(refs, start=1):
            lines.append("")
            lines.append(f"- {_bib.markdown(ref)}" if md else f"{i}. {ref.text()}")
            for name, where in listed(ref.key):
                label = f"`{name}`" if md and ref.key != _bib.SEIS else name
                text = f"{label}: {', '.join(where)}"
                lines.append(f"    - {text}" if md else f"   {text}")
        lines.append("")
        lines.append(
            "Method calls on objects (st.filter()) are not followed: the function "
            "or class that made the object is cited."
        )
    if errors:
        mark = "% " if style == "bibtex" else ""
        lines.append("")
        lines.append(f"{mark}Not read, left out:")
        lines += [f"{mark}    {where}: {message}" for where, message in errors]
    return "\n".join(lines) + "\n"


def run(args) -> int:
    try:
        text = report(args.paths, args.format)
    except ValueError as e:
        args.parser.error(str(e))
    if args.output is None:
        print(text, end="")
    else:
        from pathlib import Path

        try:
            Path(args.output).write_text(text, encoding="utf-8")
        except OSError as e:
            args.parser.error(f"--output: cannot write {args.output}: {e.strerror}")
        print(f"seis citations: wrote {args.output}")
    return 0
