"""
Readers and writers of NonLinLoc text and binary files: control files,
NLLOC_OBS observations, hypocenter-phase (``.hyp``) files, scatter
(``.scat``) files and grid headers.

`read_control()`, `read_obs()`, `read_hyp()`, `read_scatter()` and
`read_grid_header()` read one file as written (raw);
`read_control_inputs()` and `read_obs_inputs()` read a control or
observation file as the arguments of
`seis.locate.nonlinloc.locate_arrays()` (analysis-ready). A reader takes a
``path`` (a path, ``bytes`` or a file object, compressed or not) or
``text=`` (not the binary scatter files). Writers take the readers'
columns and write to ``path`` last: a path (written atomically) or a
binary file object. NonLinLoc grids are read and written by
`seis.io.read_grid()` and `seis.io.write_grid()`.

Times are float seconds since 1970-01-01 (UTC, no leap seconds).
Coordinates, lengths and velocities read from or written to the files are
converted between the files' km and km/s and seis's m and m/s, except by
`read_control()` and `write_control()`, whose statements are the file's
fields as written.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from seis._seis import common as _common
from seis._seis import nonlinloc as _nll
from seis.io._source import (
    is_path,
    open_source,
    source_text,
    text_arrays,
    write_bytes,
    write_text,
)
from seis.locate.nonlinloc.core import _model_error_replaced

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
        file, which `write_control()` writes back; `read_control_inputs()`
        gives the inputs in m and m/s).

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


def read_control_inputs(path=None, *, text: str | None = None, root=None) -> dict:
    """
    Read a control file as the arguments of this package's functions.

    Comments and ``INCLUDE`` statements are read as `read_control()` reads
    them.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        Control file: a path, its contents, or a binary or text file object
        (compressed or not); give ``path`` or ``text``.
    text : str, optional
        Control-file text, instead of ``path``.
    root : str or Path, optional
        Directory of relative ``INCLUDE`` paths, as in `read_control()` (by
        default the current directory for a path, NLLoc's working
        directory).

    Returns
    -------
    dict
        ``layers`` (``(n, 7)``: depth (m), vp (m/s), vp gradient (1/s), vs
        (m/s), vs gradient (1/s), density (kg/m³; g/cm³ in the file),
        density gradient (kg/m³ per m)),
        ``model_grid`` (shape, origin and spacing (m), grid type; or None),
        ``mode`` and ``angles`` (``GTMODE``), ``station`` and
        ``station_xyz`` (``GTSRCE``, m), ``projection``
        (``TRANS``, a `seis.core.proj.Projection`; the identity for
        ``NONE`` or no ``TRANS``), ``qual2err`` (``LOCQUAL2ERR``), ``phase_ids``
        (``LOCPHASEID``) and ``locate``: keyword arguments of
        `locate_arrays()` from the ``LOC*`` statements and ``TRANS``,
        ``search_grid`` (``LOCGRID``, m), ``vp_vs_ratio`` (a positive
        ``LOCMETH`` Vp/Vs ratio, else None), ``sigma_time`` (None where a
        ``LOCGAU2`` takes the place of ``LOCGAU``'s, as in NLLoc) and
        ``phase_ids`` (empty without ``LOCPHASEID``, as in NLLoc) included, or
        None if ``LOCGRID`` or ``LOCSEARCH`` is missing.

    Raises
    ------
    FileNotFoundError
        An ``INCLUDE`` file is missing.
    ValueError
        A statement does not parse or has a bad value.

    Examples
    --------
    Locate the picks of an NLLOC_OBS file as NLLoc's control file says:

    ```python
    from glob import glob

    import seis.io as sio
    import seis.locate.nonlinloc as nll

    control = nll.io.read_control_inputs("nlloc.in")
    picks = nll.io.read_obs_inputs(
        "picks.obs",
        qual2err=control["qual2err"],
        phase_ids=control["phase_ids"],
    )
    grids = [sio.read_grid(p) for p in sorted(glob("time/*.time.hdr"))]
    out = nll.locate_arrays(**picks, grids=grids, **control["locate"])
    ```
    """
    out = _nll.control_inputs(source_text(path, text=text), root=_root(path, root))
    loc = out["locate"]
    if loc is not None:
        loc["search_grid"] = (
            loc.pop("search_shape"),
            loc.pop("search_origin"),
            loc.pop("search_spacing"),
        )
        if _model_error_replaced(loc["method"], loc["gau2"]):
            loc["sigma_time"] = None  # as NLLoc: LOCGAU2 takes its place
    return out


def read_obs(
    path=None, *, text: str | None = None, qual2err=None, phase_ids=None
) -> dict:
    """
    Read every column of an NLLOC_OBS observation file, as written.

    Phases are kept as written. ``QUAL`` errors are quality classes, turned
    into errors by ``qual2err`` as NLLoc reads them (``error_type`` ``GAU``
    and the class's error, which `write_obs()` writes back as such); a
    negative ``GAU`` error takes the class 0 error for P phases and the
    class 1 error otherwise, where ``phase_ids`` decides which codes are P.
    `read_obs_inputs()` gives the columns that
    `seis.locate.nonlinloc.locate_arrays()` takes, and `write_obs()` writes
    these columns back.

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


def read_obs_inputs(
    path=None, *, text: str | None = None, qual2err=None, phase_ids=None
) -> dict:
    """
    Read an NLLOC_OBS file as the pick arguments of
    `seis.locate.nonlinloc.locate_arrays()`.

    The picks are those of `read_obs()`, as NLLoc uses them: a pick
    with a ``BOX`` error has weight 0 (NLLoc ignores it). Pass the result
    straight on: ``nll.locate_arrays(**nll.io.read_obs_inputs(path),
    grids=grids, ...)``.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        Observation file: a path, its contents, or a binary or text file
        object (compressed or not); give ``path`` or ``text``.
    text : str, optional
        Observation text, instead of ``path``.
    qual2err : sequence of float, optional
        Error (s) of each quality class (``LOCQUAL2ERR``), as for
        `read_obs()`.
    phase_ids : sequence of (str, list of str), optional
        ``(phase, [codes])`` pairs (``LOCPHASEID``), as for
        `read_obs()`.

    Returns
    -------
    dict
        ``station``, ``phase``, ``instrument`` (pandas ``str`` arrays), ``time`` (s
        since 1970), ``error`` (s), ``weight`` and ``offsets``: the
        arguments of the same names of `seis.locate.nonlinloc.locate_arrays()`.
    """
    text = source_text(path, text=text)
    return text_arrays(_nll.obs_inputs(text, qual2err=qual2err, phase_ids=phase_ids))


def write_obs(
    station,
    phase,
    time,
    error,
    offsets,
    path,
    *,
    instrument=None,
    component=None,
    onset=None,
    first_motion=None,
    error_type=None,
    coda_duration=None,
    amplitude=None,
    period=None,
    weight=None,
    public_id=None,
) -> None:
    """
    Write picks as an NLLOC_OBS observation file.

    The columns are those of `read_obs()`, so ``write_obs(**read_obs(other),
    path=path)`` copies a file, to the format's precision (0.1 ms and three
    significant digits of the error). Each event gets its ``PUBLIC_ID``
    line (if it has one), its picks and a blank line.

    Parameters
    ----------
    station : sequence of str
        Station label of each pick (``NET_STA_LOC``, see
        `seis.core.grid.station_label()`).
    phase : sequence of str
        Phase of each pick.
    time : array_like of float
        Pick time (s since 1970).
    error : array_like of float
        Pick error (s; a quality class for ``QUAL`` errors).
    offsets : array_like of int
        Event offsets: event ``i`` is picks ``offsets[i]:offsets[i + 1]``.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    instrument : sequence of str, optional
        Instrument (``"?"`` if not given).
    component : sequence of str, optional
        Component (``"?"`` if not given).
    onset : sequence of str, optional
        Onset (``"?"`` if not given).
    first_motion : sequence of str, optional
        First motion (``"?"`` if not given).
    error_type : sequence of str, optional
        Error type (``"GAU"`` if not given).
    coda_duration : array_like of float, optional
        Coda duration (s; -1 if not given).
    amplitude : array_like of float, optional
        Amplitude (written as given; -1 if not given).
    period : array_like of float, optional
        Period (s; -1 if not given).
    weight : array_like of float, optional
        Prior weight (1 if not given).
    public_id : sequence of str or None, optional
        Public id of each event (none if not given).

    Raises
    ------
    ValueError
        If the columns differ in length, the offsets are invalid, an event
        has no picks (the format has no empty events) or more than 2,000
        (``LIMITS["max_picks"]``), a text field is empty or not printable
        ASCII, a station is named ``PUBLIC_ID``, ``QUALITY`` or
        ``FOCALMECH`` (read as directives), a number is not finite or too
        large for the format, a ``GAU`` error is negative (the format reads
        that as the error of the phase's quality class) or a time falls
        outside the years 0-9999.

    Notes
    -----
    A ``QUAL`` error is a quality class: it reads back as the error of that
    class (``qual2err``), as NLLoc reads it. Coda durations, amplitudes and
    periods below 1e-30 read back as -1 (not given).
    """
    text = _nll.format_obs(
        station,
        phase,
        np.asarray(time, dtype=np.float64),
        np.asarray(error, dtype=np.float64),
        np.asarray(offsets, dtype=np.int64),
        instrument=instrument,
        component=component,
        onset=onset,
        first_motion=first_motion,
        error_type=error_type,
        coda_duration=_floats(coda_duration),
        amplitude=_floats(amplitude),
        period=_floats(period),
        weight=_floats(weight),
        public_id=None if public_id is None else list(public_id),
    )
    write_text(path, text)


def _floats(values) -> np.ndarray | None:
    return None if values is None else np.asarray(values, dtype=np.float64)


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


def read_scatter(path) -> tuple[float, np.ndarray]:
    """
    Read a NonLinLoc scatter (``.scat``) file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object
        Scatter file: a path, its contents, or a binary file object
        (compressed or not). The file is binary, so there is no ``text=``.

    Returns
    -------
    tuple of (float, numpy.ndarray)
        ``prob_max`` and the samples ``(n, 4)``: x, y, z (m) and pdf value.
    """
    return _nll.parse_scatter(open_source(path).data())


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


__all__ = [
    "CONTROL_FIELDS",
    "read_control",
    "read_control_inputs",
    "read_grid_header",
    "read_hyp",
    "read_obs",
    "read_obs_inputs",
    "read_scatter",
    "write_control",
    "write_obs",
    "write_scatter",
]
