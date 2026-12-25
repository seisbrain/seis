"""
Readers and writers of NonLinLoc text and binary files: control files,
NLLOC_OBS observations, hypocenter-phase (``.hyp``) files, scatter
(``.scat``) files and grid headers.

`read_inputs()` reads a control file, with the observations that it names, as
the inputs of `seis.locate.nonlinloc.locate()`, and `write_obs()` writes the
picks of a catalog. `read_control()`, `read_obs()`, `read_hyp()`,
`read_scatter()` and `read_grid_header()` read one file as written (raw). A
reader takes a ``path`` (a path, ``bytes`` or a file object, compressed or
not) or ``text=`` (not the binary scatter files). Writers take the ``path``
last: a path (written atomically) or a binary file object. NonLinLoc grids are
read and written by `seis.io.read_grid()` and `seis.io.write_grid()`, and
`seis.io.read_events()` reads observations as a catalog.

Times are float seconds since 1970-01-01 (UTC, no leap seconds).
Coordinates, lengths and velocities read from or written to the files are
converted between the files' km and km/s and seis's m and m/s, except by
`read_control()` and `write_control()`, whose statements are the file's
fields as written.
"""

from __future__ import annotations

from glob import glob
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from seis._seis import common as _common
from seis._seis import nonlinloc as _nll
from seis.core import tables as T
from seis.core._keys import is_path
from seis.core._objects import unique_keys
from seis.core.grid import _label_codes
from seis.core.select import phase_kind
from seis.core.stations import StationsLike
from seis.core.times import epoch_seconds, to_datetime64
from seis.io._format import Format
from seis.io._source import (
    Source,
    open_source,
    source_text,
    text_arrays,
    write_bytes,
    write_text,
)
from seis.locate.nonlinloc import _catalog

CONTROL_FIELDS = {k: tuple(v) for k, v in _nll.CONTROL_FIELDS.items()}
"""Field names of the parsed control statements, by keyword."""


def _root(path, root) -> str | None:
    """
    The directory of relative ``INCLUDE`` files: ``root``, else NLLoc's
    working directory (the current one) for a file on disk, else none
    (text, bytes or a file object).
    """
    if root is not None:
        if not isinstance(root, str | Path):
            raise TypeError(f"root: must be a str or Path, got {type(root).__name__}")
        return str(root)
    return str(Path.cwd()) if is_path(path) else None


def read_control(
    path=None, *, text: str | None = None, root=None
) -> list[tuple[str, dict]]:
    """
    Read the statements of a NonLinLoc control file as written.

    Statements listed in `CONTROL_FIELDS` have named fields (``LAYER``
    gives ``depth``, ``vp``, ``vp_grad``...); others a single ``text``
    field. Comments are left out: lines starting with ``#``, and the rest
    of a statement from a word starting with ``#`` (free text, such as
    ``LOCCOM``, keeps it). ``INCLUDE <file>`` is replaced by the statements
    of that file, as NLLoc reads it.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        Control file: a path, its contents, or a binary or text file object
        (compressed or not); give ``path`` or ``text``.
    text : str, optional
        Control-file text, instead of ``path``.
    root : str or Path, optional
        Directory that relative ``INCLUDE`` paths are relative to. By
        default the current directory for a path, as NLLoc opens them
        relative to its working directory; contents or text with a
        relative ``INCLUDE`` need it.

    Returns
    -------
    list of (str, dict)
        `(keyword, fields)` of each statement, in file order, with the
        values as written (NonLinLoc's km and km/s: a syntax tree of the
        file, which `write_control()` writes back; `read_inputs()` gives the
        inputs of `seis.locate.nonlinloc.locate()`).

    Raises
    ------
    FileNotFoundError
        An `INCLUDE` file is missing (other read errors raise their
        `OSError`).
    ValueError
        A statement does not parse, or a relative ``INCLUDE`` in contents
        or text has no ``root``.
    """
    text = source_text(path, text=text)
    return [(k, dict(v)) for k, v in _nll.parse_control(text, root=_root(path, root))]


def write_control(statements, path) -> None:
    """
    Write a control file, the inverse of `read_control()`.

    Parameters
    ----------
    statements : sequence of (str, dict)
        ``(keyword, fields)`` statements, as `read_control()` gives, one
        per line.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    write_text(path, _nll.format_control([(k, dict(v)) for k, v in statements]))


def read_inputs(path, root=None) -> dict:
    """
    Read a control file as the keywords of `seis.locate.nonlinloc.locate()`.

    It reads the observations that the file names (``LOCFILES``) too. The
    velocity model or the travel-time grids you read on their own:

    ```python
    import seis.io as sio
    import seis.locate.nonlinloc as nll

    inputs = nll.io.read_inputs("nlloc.in")
    model = sio.read_velocity_model("nlloc.in", "nonlinloc.layer")
    located = nll.locate(**inputs, velocity_model=model)
    ```

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object
        Control file: a path, its contents, or a binary or text file object
        (compressed or not).
    root : str or Path, optional
        Directory of the relative paths in the file (``INCLUDE`` and
        ``LOCFILES``). By default the current directory for a path, NLLoc's
        working directory; contents with a relative path need it.

    Returns
    -------
    dict
        - ``catalog`` (`seis.core.tables.EventTables`): the events of the
          observations, by their ``PUBLIC_ID`` or else their number, with their
          picks. A pick that NLLoc does not use, of a ``*`` or ``$`` phase, a
          ``BOX`` error, the weight 0 or a ``LOCEXCLUDE``, is rejected.
        - ``stations`` (pandas.DataFrame): those of ``GTSRCE``, with ``network``,
          ``station``, ``location``, ``latitude``, ``longitude`` (degrees) and
          ``elevation`` (m). A label ``NET_STA_LOC`` is the three codes, any
          other a station code.
        - the options and the ``settings`` of the ``LOC*`` statements and
          ``TRANS``.

    Raises
    ------
    FileNotFoundError
        A file that the control file names is missing.
    ValueError
        For a statement that does not parse, and for one that changes the
        locations and that `locate()` has no counterpart of, such as
        ``LOCINCLUDE``; the message names it.
    """
    root = _root(path, root)
    c = _nll.control_inputs(source_text(path), root=root)
    projection = c["projection"]
    if projection.kind == "identity":
        raise ValueError(
            "TRANS: the file has none (or NONE), which gives the stations no "
            "latitudes and longitudes"
        )
    if not c["station"]:
        raise ValueError("GTSRCE: the file has no stations")
    if c["obs_type"] != "NLLOC_OBS":
        raise ValueError(f"LOCFILES: seis reads NLLOC_OBS, not {c['obs_type']}")
    files = Path(root or ".") / c["obs_files"]
    paths = sorted(glob(str(files)))
    if not paths:
        raise FileNotFoundError(f"LOCFILES: no file {files}")
    phase_ids = c["phase_ids"]
    obs = [read_obs(p, qual2err=c["qual2err"], phase_ids=phase_ids) for p in paths]
    lat, lon = projection.to_latlon(c["station_xyz"][:, 0], c["station_xyz"][:, 1])
    stations = _codes(c["station"]).assign(
        latitude=lat, longitude=lon, elevation=-c["station_xyz"][:, 2]
    )
    params = c["params"]
    # LOCGAU is for GAU_ANALYTIC, and LOCGAU2 for the EDT methods
    analytic = params["method"] == "GAU_ANALYTIC"
    del params["model_uncertainty" if analytic else "sigma_time"]
    names = ("vp_vs_ratio", "model_uncertainty", "min_picks")
    return {
        "catalog": _events(obs, c["exclude"]),
        "stations": stations,
        **{k: params.pop(k) for k in names if k in params},
        "delays": _delays(c["delays"], c["station"]),
        "settings": params
        | {
            "projection": projection,
            "search_grid": (
                tuple(c["search_shape"]),
                tuple(c["search_origin"]),
                tuple(c["search_spacing"]),
            ),
        },
    }


def _codes(labels) -> pd.DataFrame:
    """The network, station and location of station ``labels``
    (`seis.core.grid.station_label()`)."""
    return pd.DataFrame(
        [_label_codes(label) for label in labels],
        columns=["network", "station", "location"],
        dtype="str",
    )


def _delays(
    delays: list[tuple[str, str, float]], labels: list[str]
) -> list[tuple[str, str, float]]:
    """
    Delays by grid label (``LOCDELAY``) as `locate()` takes them, by station and
    for P and S: the ``labels`` (``GTSRCE``) of a station must have the same. NLLoc
    takes the first of a label that fits a pick, so the first of each phase counts.
    """
    given: dict[str, dict[str, float]] = {}
    for label, phase, value in delays:
        if phase not in ("P", "S"):
            raise ValueError(
                f"LOCDELAY: the phase of {label} must be P or S, not {phase}: "
                "locate() has one delay for all picks of P, and one for those of S"
            )
        given.setdefault(label, {}).setdefault(phase, value)
    out: dict[str, dict[str, float]] = {}
    codes = _codes(labels)
    for label, network, name in zip(
        labels, codes["network"], codes["station"], strict=True
    ):
        station = f"{network}.{name}" if network else name
        own = given.get(label, {})
        if out.setdefault(station, own) != own:
            raise ValueError(
                f"LOCDELAY: the locations of {station} have different delays; locate() "
                "has one for a station and phase"
            )
    return [(name, *delay) for name, own in out.items() for delay in own.items()]


def _events(files: list[dict], exclude: list[tuple[str, str]]) -> T.EventTables:
    """The catalog of the observations of ``files`` (`read_obs()`); the picks of
    ``exclude`` (label or its beginning, phase or ``*``) are rejected."""
    public = [name for d in files for name in d["public_id"]]
    ids = pd.Series(
        unique_keys([name or str(i + 1) for i, name in enumerate(public)]),
        dtype="str",
    )
    counts = np.concatenate([np.diff(d["offsets"]) for d in files])
    d = {
        name: np.concatenate([np.asarray(f[name]) for f in files])
        for name in files[0]
        if name not in ("offsets", "public_id")
    }
    label, phase = pd.Series(d["station"], dtype="str"), pd.Series(d["phase"])
    out = (d["error_type"] == "BOX") | (d["error"] >= _NO_ERROR) | (d["weight"] == 0.0)
    out |= phase.str.startswith(("*", "$")).to_numpy()
    for beginning, code in exclude:
        out |= (label.str.startswith(beginning) & phase.isin([code])).to_numpy() | (
            label.str.startswith(beginning).to_numpy() & (code == "*")
        )

    def refuse(bad: np.ndarray, what: str) -> None:
        bad = np.flatnonzero(bad & ~out)
        if len(bad):
            raise ValueError(
                f"NLLOC_OBS: the {phase[bad[0]]} pick of {label[bad[0]]} has {what}"
            )

    refuse(d["weight"] != 1.0, "a weight between 0 and 1: give it 1 or 0")
    refuse(d["error"] == 0.0, "an error of 0 s: give it a larger one")
    refuse(
        pd.Series(d["instrument"]).str.startswith("*").to_numpy(),
        "no absolute time (an instrument with *): take it out",
    )
    picks = _codes(label).assign(
        event_id=np.repeat(ids.to_numpy(dtype=object), counts),
        time=to_datetime64(d["time"]),
        channel=pd.Series(d["component"], dtype="str").replace("?", ""),
        phase_hint=phase.str.lstrip("*$"),
        uncertainty=np.where(out, np.nan, d["error"]),
        onset=pd.Series(d["onset"]).map(_ONSETS).fillna(""),
        polarity=pd.Series(d["first_motion"]).map(_MOTIONS).fillna(""),
        evaluation_status=np.where(out, "rejected", ""),
    )
    return T.to_tables({"events": pd.DataFrame({"event_id": ids}), "picks": picks})


#: The smallest error (s) that NLLoc takes as "do not use".
_NO_ERROR = 9998.0

#: Onsets and first motions of NLLOC_OBS files, as catalogs name them.
_ONSETS = {"i": "impulsive", "e": "emergent"}
_MOTIONS = {"U": "positive", "+": "positive", "D": "negative", "-": "negative"} | {
    "c": "positive",
    "C": "positive",
    "u": "positive",
    "d": "negative",
}


def read_obs(
    path=None, *, text: str | None = None, qual2err=None, phase_ids=None
) -> dict:
    """
    Read every column of an NLLOC_OBS observation file, as written.

    For a catalog with the picks: ``seis.io.read_events("picks.obs")``.

    Phases are kept as written. ``QUAL`` errors are quality classes, turned
    into errors by ``qual2err`` as NLLoc reads them (``error_type`` ``GAU``
    and the class's error); a
    negative ``GAU`` error takes the class 0 error for P phases and the
    class 1 error otherwise, where ``phase_ids`` decides which codes are P.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        Observation file: a path, its contents, or a binary or text file
        object (compressed or not); give ``path`` or ``text``.
    text : str, optional
        Observation text, instead of ``path``.
    qual2err : sequence of float, optional
        Error (s) of each quality class (``LOCQUAL2ERR``); by default
        0.1, 0.5, 1.0, 2.0, 99999.9.
    phase_ids : sequence of (str, list of str), optional
        ``(phase, [codes])`` pairs (``LOCPHASEID``); by default P: ``P p Pn
        Pg``, S: ``S s Sn Sg``.

    Returns
    -------
    dict
        ``station``, ``instrument``, ``component``, ``onset``, ``phase``,
        ``first_motion``, ``error_type`` (text), ``time`` (s since
        1970), ``error`` (s), ``coda_duration`` (s), ``amplitude`` (as
        written), ``period`` (s), ``weight`` (prior weight; float64
        arrays), ``offsets`` (int64; event
        ``i`` is ``offsets[i]:offsets[i + 1]``) and ``public_id`` (a
        list, per event, None if absent). Text columns are pandas ``str``
        arrays.
    """
    text = source_text(path, text=text)
    return text_arrays(_nll.parse_obs(text, qual2err=qual2err, phase_ids=phase_ids))


def write_obs(catalog, stations: StationsLike, path) -> None:
    """
    Write the picks that `seis.locate.nonlinloc.locate()` uses as an NLLOC_OBS
    observation file.

    Each event has its id as ``PUBLIC_ID``, and each pick the label
    ``NET_STA_LOC`` of its station, as the travel-time grids that
    `seis.locate.nonlinloc.travel_time_grids()` writes. Times are to 0.1 ms
    and errors to three digits. A pick without an uncertainty has the 0.05 s
    of `locate()`, and an event without picks is left out.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Events with picks: anything `seis.core.to_tables()` reads.
    stations : path, Inventory or pandas.DataFrame
        The stations, as for `locate()`.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.

    Raises
    ------
    ValueError
        For what the format cannot hold, such as an id that is not ASCII.
    """
    tables = T.to_tables(catalog)
    picks, _ = _catalog.collect(tables, stations, 0.05)
    event = picks["event"].to_numpy(dtype=np.int64)
    rows = np.unique(event)
    hint = picks["phase_hint"].astype(str).str.strip()
    ids = tables.events["event_id"].to_numpy(dtype=object)[rows]
    text = _nll.format_obs(
        picks["label"].tolist(),
        hint.where(phase_kind(hint) != "", picks["phase"]).tolist(),
        epoch_seconds(picks["time"].to_numpy()),
        picks["error"].to_numpy(dtype=np.float64),
        np.append(np.searchsorted(event, rows), len(picks)).astype(np.int64),
        component=picks["channel"].replace("", "?").tolist(),
        onset=picks["onset"]
        .map({v: k for k, v in _ONSETS.items()})
        .fillna("?")
        .tolist(),
        first_motion=picks["polarity"]
        .map({"positive": "U", "negative": "D"})
        .fillna("?")
        .tolist(),
        public_id=ids.tolist(),
    )
    write_text(path, text)


def read_hyp(path=None, *, text: str | None = None) -> list[dict]:
    """
    Read the events of a hypocenter-phase (``.hyp``) file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        Hyp file (single or multi-event): a path, its contents, or a binary
        or text file object (compressed or not); give ``path`` or
        ``text``.
    text : str, optional
        Hyp text, instead of ``path``.

    Returns
    -------
    list of dict
        One dict per ``NLLOC`` block: ``status``, ``status_comment``,
        ``file_root``, ``values`` (``"TAG.key"`` -> number, with the keys
        as written in the file, e.g. ``"HYPOCENTER.x"``, ``"QUALITY.RMS"``,
        ``"STATISTICS.ExpectX"``; lengths in m, covariances in m², volumes
        in m³, a grid search's ``QUALITY.Pmax`` per m³ (an oct-tree's is a
        likelihood, as written), NonLinLoc's -1 for an unknown length
        kept), ``text`` (tag
        -> rest of the line: ``SIGNATURE``, ``TRANSFORM``...),
        ``origin_time`` (s since 1970) and ``phases``: the columns of
        `read_obs()` plus
        ``travel_time`` and ``residual`` (s, observed minus predicted),
        ``weight`` (posterior), ``station_x``/``_y``/``_z`` and ``distance``
        (m), ``azimuth`` and ``ray_azimuth`` (degrees clockwise from north),
        ``takeoff_angle`` (degrees from the downward vertical),
        ``ray_quality``, ``delay`` and ``travel_time_error`` (s);
        ``prior_weight`` is the pick weight.

    Raises
    ------
    ValueError
        If the text is not a hyp file, or an event's ``TRANSFORM`` is
        ``GLOBAL`` (x and y in degrees, which cannot be read as lengths).
    """
    events, phases = _nll.parse_hyp(source_text(path, text=text))
    offsets = phases.pop("offsets").tolist()
    phases = text_arrays(phases)
    for event, start, end in zip(events, offsets[:-1], offsets[1:], strict=True):
        event["phases"] = {key: column[start:end] for key, column in phases.items()}
    return events


class Scatter(NamedTuple):
    """What a scatter file holds."""

    #: The maximum in its header, as the program that wrote it scaled it.
    prob_max: float
    #: x, y, z (m) and the pdf value of each sample, as written.
    samples: np.ndarray


def read_scatter(path) -> Scatter:
    """
    Read a NonLinLoc scatter (``.scat``) file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object
        Scatter file: a path, its contents, or a binary file object
        (compressed or not). The file is binary, so there is no ``text=``.

    Returns
    -------
    prob_max : float
        The maximum in its header, as the program that wrote it scaled it.
    samples : numpy.ndarray
        The samples ``(n, 4)``: x, y, z (m) and the pdf value as written: of
        NLLoc's oct-tree, the logarithm of a density.
    """
    return Scatter(*_nll.parse_scatter(open_source(path).data()))


def write_scatter(samples, path, *, prob_max: float | None = None) -> None:
    """
    Write pdf samples as a NonLinLoc scatter (``.scat``) file.

    The values are written as float32, as NonLinLoc does.

    Parameters
    ----------
    samples : array_like
        Samples ``(n, 4)``: x, y, z (m) and pdf value.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    prob_max : float, optional
        Largest pdf value of the header; by default the largest sample
        value (0 without samples).
    """
    samples = np.asarray(samples, dtype=np.float64)
    if prob_max is None:
        prob_max = float(samples[:, 3].max()) if samples.size else 0.0
    write_bytes(path, _nll.format_scatter(float(prob_max), samples))


def read_grid_header(path=None, *, text: str | None = None) -> dict:
    """
    Read a NonLinLoc grid header (``.hdr``) file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        Header file: a path, its contents, or a binary or text file object
        (compressed or not); give ``path`` or ``text``.
    text : str, optional
        Header text, instead of ``path``.

    Returns
    -------
    dict
        ``shape``, ``origin``, ``spacing`` (m), ``grid_type``,
        ``float_type`` (``FLOAT`` or ``DOUBLE``), ``source`` (label, x, y, z
        in m; or None), ``projection`` (a `seis.core.proj.Projection`, or
        None for ``TRANSFORM NONE``) and ``transform`` (the ``TRANSFORM``
        line as written, or None).

    See Also
    --------
    seis.io.read_grid : Read a grid file.
    """
    return _common.parse_grid_header(source_text(path, text=text))


# ------------------------------------------------------------------ kinds


def _read_events(src: Source, kind: str) -> T.EventTables:
    return _events([read_obs(src.data())], [])


#: The formats of `seis.io`'s kind-level readers.
_FORMATS = (
    Format(
        name="nonlinloc.obs",
        description="NonLinLoc phase file (NLLOC_OBS)",
        reads=("events",),
        writes=(),
        read=_read_events,
        sniff=None,  # (`read_obs` passes over the lines of other files)
        extensions=(".obs",),
        aliases=("nlloc_obs",),
    ),
)


__all__ = [
    "CONTROL_FIELDS",
    "read_control",
    "read_grid_header",
    "read_hyp",
    "read_inputs",
    "read_obs",
    "read_scatter",
    "write_control",
    "write_obs",
    "write_scatter",
]
