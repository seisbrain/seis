"""The bibliography shipped with seis (``references.bib``) and its formats."""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass, field
from importlib import resources
from types import MappingProxyType

#: The ObsPy papers its developers ask users to cite.
OBSPY = ("beyreuther2010", "megies2011", "krischer2015")

#: seis's eikonal solvers: Podvin-Lecomte ("plfd") and factored fast
#: marching ("fmm"), for the functions that take ``solver=``.
EIKONAL = ("podvin1991", "sethian1996", "fomel2009", "treister2016")

#: The key of seis's own entry; its version is the installed one.
SEIS = "seis"

STYLES = ("text", "markdown", "bibtex", "json")

#: What a reference alone does not say: printed after it in text and
#: Markdown, and as ``remark`` in JSON.
REMARKS = {
    "woollam2022seisbench": "Also cite the paper of each SeisBench model used, "
    "given by its `citation` attribute.",
}


@dataclass(frozen=True)
class Reference:
    """
    One entry of seis's bibliography.

    Parameters
    ----------
    key : str
        The BibTeX key (``"lomax2000"``).
    kind : str
        The BibTeX entry type (``"article"``, ``"software"``, ...).
    fields : Mapping[str, str]
        The BibTeX fields as written (LaTeX markup kept), read-only.
    """

    key: str
    kind: str
    fields: MappingProxyType = field(repr=False)

    @property
    def doi(self) -> str | None:
        """The DOI, or None."""
        return self.fields.get("doi")

    def text(self) -> str:
        """The reference as plain text, in an author-year style."""
        return _text(self)


def _braced(text: str, start: int) -> tuple[str, int]:
    """The text inside the braces opening at ``start``, and the index after
    the closing brace."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
    raise ValueError(f"unbalanced braces after character {start}")


def _quoted(text: str, start: int) -> tuple[str, int]:
    """The text inside the double quotes opening at ``start`` (braces in it
    may hold quotes), and the index after the closing quote."""
    depth = 0
    for i in range(start + 1, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        elif text[i] == '"' and depth == 0:
            return text[start + 1 : i], i + 1
    raise ValueError(f"unclosed quote after character {start}")


#: BibTeX's month macros, written without braces (``month = jan``).
MONTHS = frozenset(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
)

ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,")
FIELD = re.compile(r"\s*(\w+)\s*=\s*")
BARE = re.compile(r"[^,\s}]*")  # always matches


def parse(text: str) -> dict[str, Reference]:
    """The entries of a BibTeX text, by key, in the order written."""
    out: dict[str, Reference] = {}
    pos = 0
    while (m := ENTRY.search(text, pos)) is not None:
        kind, key = m.group(1).lower(), m.group(2)
        body, pos = _braced(text, text.index("{", m.start()))
        fields: dict[str, str] = {}
        i = body.index(",") + 1
        while (f := FIELD.match(body, i)) is not None:
            j = f.end()
            if body[j] == "{":
                value, i = _braced(body, j)
            elif body[j] == '"':
                value, i = _quoted(body, j)
            else:  # a bare word or number (month = jan)
                end = BARE.match(body, j)
                assert end is not None  # BARE matches the empty string
                value, i = end.group(0), end.end()
            fields[f.group(1).lower()] = re.sub(r"\s+", " ", value).strip()
            i = body.find(",", i) + 1 or len(body)
        if key in out:
            raise ValueError(f"duplicate bibliography key {key!r}")
        out[key] = Reference(key, kind, MappingProxyType(fields))
    return out


@functools.cache
def bibliography() -> MappingProxyType:
    """seis's bibliography: every entry by key, read once."""
    text = (
        resources.files("seis.citations")
        .joinpath("references.bib")
        .read_text(encoding="utf-8")
    )
    entries = parse(text)
    seis = entries[SEIS]
    from seis import __version__

    fields = {**seis.fields, "version": __version__}
    entries[SEIS] = Reference(SEIS, seis.kind, MappingProxyType(fields))
    return MappingProxyType(entries)


def lookup(keys) -> tuple[Reference, ...]:
    """The references of ``keys`` (keys or references), once each, in order."""
    bib = bibliography()
    out: dict[str, Reference] = {}
    for key in keys:
        if isinstance(key, Reference):
            key = key.key
        if key not in bib:
            raise KeyError(f"{key!r} is not in seis's bibliography")
        out.setdefault(key, bib[key])
    return tuple(out.values())


# --- plain text ---------------------------------------------------------

ACCENTS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303"}


def plain(value: str) -> str:
    """LaTeX markup of a field as Unicode text."""
    import unicodedata

    value = re.sub(
        r"\\(['`^\"~])\{?([A-Za-z])\}?",
        lambda m: unicodedata.normalize("NFC", m.group(2) + ACCENTS[m.group(1)]),
        value,
    )
    value = re.sub(r"\\\.\{?I\}?", "\u0130", value)
    value = value.replace("\\&", "&").replace("\\S", "\u00a7")
    value = value.replace("---", "\u2014").replace("--", "\u2013")
    value = re.sub(r"\$_?\{?([^$}]*)\}?\$", r"\1", value)  # M$_L$ -> ML
    return value.replace("{", "").replace("}", "")


def _authors(names: str) -> str:
    """BibTeX authors as ``Family, G. I.``, joined with commas and ``&``."""
    out = []
    for name in re.split(r"\s+and\s+", names):
        name = name.strip()
        if name.startswith("{") and name.endswith("}"):  # an organization
            out.append(plain(name))
            continue
        family, _, given = (part.strip() for part in name.partition(","))
        initials = " ".join(
            "-".join(f"{p[0]}." for p in word.split("-") if p)
            for word in plain(given).replace(".", ". ").split()
        )
        out.append(f"{plain(family)}, {initials}" if initials else plain(family))
    if len(out) == 1:
        return out[0]
    return ", ".join(out[:-1]) + ", & " + out[-1]


def _text(ref: Reference) -> str:
    f = {k: plain(v) for k, v in ref.fields.items()}
    title = f.get("title", "").rstrip(".")
    end = "" if title.endswith(("?", "!")) else "."
    parts = [f"{_authors(ref.fields['author'])} ({f.get('year', 'n.d.')})."]
    kind = ref.kind
    if kind == "article":
        source = f.get("journal", "")
        if "volume" in f:
            source += f", {f['volume']}"
            if "number" in f:
                source += f"({f['number']})"
        if "pages" in f:
            source += f", {f['pages']}"
        parts += [f"{title}{end}", f"{source}."]
    elif kind in ("incollection", "inproceedings"):
        parts.append(f"{title}{end}")
        where = "In "
        if "editor" in ref.fields:
            editors = ref.fields["editor"]
            eds = "Eds." if " and " in editors else "Ed."
            where += f"{_authors(editors)} ({eds}), "
        where += f.get("booktitle", "")
        if "pages" in f:
            where += f" (pp. {f['pages']})"
        parts.append(where + ".")
    elif kind == "book":
        edition = f" ({f['edition']}nd ed.)" if f.get("edition") == "2" else ""
        parts.append(f"{title}{edition}{end}")
    elif kind == "techreport":
        number = " ".join(x for x in (f.get("type"), f.get("number")) if x)
        parts.append(f"{title} ({number})." if number else f"{title}{end}")
        parts.append(f"{f['institution']}.")
    elif kind == "software":
        version = f" (version {f['version']})" if "version" in f else ""
        parts.append(f"{title}{version} [Software].")
    else:  # manual, misc
        parts.append(f"{title}{end}")
    for name in ("note", "address", "publisher", "organization"):
        if name in f and kind not in ("article", "techreport"):
            if name == "address" and "publisher" in f:
                continue
            parts.append(f"{f[name]}.")
    if ref.doi:
        parts.append(f"https://doi.org/{ref.doi}")
    elif "url" in f:
        parts.append(f["url"])
    if ref.doi and kind == "software" and "url" in f:
        parts.append(f["url"])
    if ref.key in REMARKS:
        parts.append(f"({REMARKS[ref.key]})")
    return " ".join(p for p in parts if p.strip(". "))


def bibtex(ref: Reference) -> str:
    """The reference as a BibTeX entry, after its remark as a comment."""
    width = max(len(k) for k in ref.fields)
    lines = [
        f"  {k:<{width}} = {v if v in MONTHS else f'{{{v}}}'}"
        for k, v in ref.fields.items()
    ]
    remark = f"% {REMARKS[ref.key]}\n" if ref.key in REMARKS else ""
    return f"{remark}@{ref.kind}{{{ref.key},\n" + ",\n".join(lines) + "\n}"


def markdown(ref: Reference) -> str:
    """The reference as Markdown, its DOI or URL as a link."""
    text = _text(ref)
    for target in (f"https://doi.org/{ref.doi}", ref.fields.get("url")):
        if target:
            text = text.replace(target, f"<{target}>", 1)
    return text


def as_json(refs) -> list[dict]:
    """The references as JSON-ready dicts: key, type (BibTeX's), text,
    remark (where there is one) and fields (BibTeX's)."""
    out = []
    for r in refs:
        entry = {"key": r.key, "type": r.kind, "text": _text(r)}
        if r.key in REMARKS:
            entry["remark"] = REMARKS[r.key]
        out.append(entry | {"fields": dict(r.fields)})
    return out


def render(refs, style: str) -> str:
    """References in one of `STYLES`."""
    if style == "text":
        return "\n\n".join(_text(r) for r in refs)
    if style == "markdown":
        return "\n".join(f"- {markdown(r)}" for r in refs)
    if style == "bibtex":
        return "\n\n".join(bibtex(r) for r in refs)
    if style == "json":
        return json.dumps(as_json(refs), indent=2, ensure_ascii=False)
    raise ValueError(f"style: unknown style {style!r}; use one of {list(STYLES)}")
