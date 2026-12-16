"""
Readers and writers of NonLinLoc text and binary files: control files,
NLLOC_OBS observations, hypocenter-phase (``.hyp``) files, scatter
(``.scat``) files and grid headers. Times are float seconds since
1970-01-01 (UTC, no leap seconds). Coordinates, lengths and velocities
read from or written to the files are converted between the files' km and
km/s and aseis's m and m/s, except by `parse_control()` and
`format_control()`, whose statements are the file's fields as written.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aseis._aseis import common as _common
from aseis._aseis import nonlinloc as _nll
from aseis.core.proj import as_projection

CONTROL_FIELDS = {k: tuple(v) for k, v in _nll.CONTROL_FIELDS.items()}
"""Field names of the parsed control statements, by keyword."""


def _text(path, text) -> str:
    """
    The text of the file ``path`` (``str`` or ``Path``), or ``text`` itself;
    exactly one is given. A missing file raises ``FileNotFoundError``.
    """
    if (path is None) == (text is None):
        raise TypeError("give a path or text=, not both or neither")
    if text is not None:
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        return text
    if not isinstance(path, str | Path):
        raise TypeError(f"path must be a str or Path, got {type(path).__name__}")
    return Path(path).read_text()


def _root(path, root) -> str | None:
    """
    The directory of relative ``INCLUDE`` files: ``root``, else NLLoc's
    working directory (the current one) for a file, else none (text).
    """
    if root is not None:
        if not isinstance(root, str | Path):
            raise TypeError(f"root must be a str or Path, got {type(root).__name__}")
        return str(root)
    return None if path is None else str(Path.cwd())


def parse_control(
    path=None, *, text: str | None = None, root=None
) -> list[tuple[str, dict]]:
    """
    Read the statements of a NonLinLoc control file.

    Statements listed in `CONTROL_FIELDS` have named fields (``LAYER``
    gives ``depth``, ``vp``, ``vp_grad``...); others a single ``text``
    field. Comments are left out: lines starting with ``#``, and the rest
    of a statement from a word starting with ``#`` (free text, such as
    ``LOCCOM``, keeps it). ``INCLUDE <file>`` is replaced by the statements
    of that file, as NLLoc reads it.

    Parameters
    ----------
    path : str or Path, optional
        Control file; give `path` or `text`.
    text : str, optional
        Control-file text, instead of `path`.
    root : str or Path, optional
        Directory that relative `INCLUDE` paths are relative to. By default
        the current directory for `path`, as NLLoc opens them relative to
        its working directory; `text` with a relative `INCLUDE` needs it.

    Returns
    -------
    list of (str, dict)
        `(keyword, fields)` of each statement, in file order, with the
        values as written (NonLinLoc's km and km/s: a syntax tree of the
        file, which `format_control()` writes back; `control_inputs()`
        gives the inputs in m and m/s).

    Raises
    ------
    FileNotFoundError
        An `INCLUDE` file is missing (other read errors raise their
        `OSError`).
    ValueError
        A statement does not parse, or a relative `INCLUDE` in `text` has
        no `root`.
    """
    text = _text(path, text)
    return [(k, dict(v)) for k, v in _nll.parse_control(text, root=_root(path, root))]


def format_control(statements) -> str:
    """
    Write control-file text, the inverse of `parse_control()`.

    Parameters
    ----------
    statements : sequence of (str, dict)
        ``(keyword, fields)`` statements, as `parse_control()` gives.

    Returns
    -------
    str
        The control-file text, one statement per line.
    """
    return _nll.format_control([(k, dict(v)) for k, v in statements])


def control_inputs(path=None, *, text: str | None = None, root=None) -> dict:
    """
    Read a control file as arguments of this package's functions.

    Comments and `INCLUDE` statements are read as `parse_control()` reads
    them.

    Parameters
    ----------
    path : str or Path, optional
        Control file; give ``path`` or ``text``.
    text : str, optional
        Control-file text, instead of ``path``.
    root : str or Path, optional
        Directory of relative `INCLUDE` paths, as in `parse_control()` (by
        default the current directory for `path`, NLLoc's working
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
        (``TRANS``, a `aseis.core.proj.Projection`; the identity for
        ``NONE`` or no ``TRANS``), ``qual2err`` (``LOCQUAL2ERR``), ``phase_ids``
        (``LOCPHASEID``) and ``locate``: keyword arguments of
        `locate_arrays()` from the ``LOC*`` statements and ``TRANS``,
        ``search_grid`` (``LOCGRID``, m), ``vp_vs_ratio`` (a positive
        ``LOCMETH`` Vp/Vs ratio, else None) and ``phase_ids`` (empty without
        ``LOCPHASEID``, as in NLLoc) included, or None if ``LOCGRID`` or
        ``LOCSEARCH`` is missing.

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

    import aseis.io as aio
    import aseis.nonlinloc as nll

    control = nll.control_inputs("nlloc.in")
    picks = nll.obs_inputs(
        "picks.obs",
        qual2err=control["qual2err"],
        phase_ids=control["phase_ids"],
    )
    grids = [aio.read_grid(p) for p in sorted(glob("time/*.time.hdr"))]
    out = nll.locate_arrays(**picks, grids=grids, **control["locate"])
    ```
    """
    out = _nll.control_inputs(_text(path, text), root=_root(path, root))
    loc = out["locate"]
    if loc is not None:
        loc["search_grid"] = (
            loc.pop("search_shape"),
            loc.pop("search_origin"),
            loc.pop("search_spacing"),
        )
    return out


def parse_obs(
    path=None, *, text: str | None = None, qual2err=None, phase_ids=None
) -> dict:
    """
    Read every column of an NLLOC_OBS observation file.

    Phases are kept as written. ``QUAL`` errors are quality classes, turned
    into errors by ``qual2err``; a negative ``GAU`` error takes the class 0
    error for P phases and the class 1 error otherwise, where ``phase_ids``
    decides which codes are P. `obs_inputs()` gives the columns that
    `locate_arrays()` takes, and `write_obs()` writes these columns
    back.

    Parameters
    ----------
    path : str or Path, optional
        Observation file; give ``path`` or ``text``.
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
        ``first_motion``, ``error_type`` (lists of str), ``time`` (s since
        1970), ``error`` (s), ``coda_duration``, ``amplitude``, ``period``,
        ``weight`` (prior weight; float64 arrays), ``offsets`` (int64; event
        ``i`` is ``offsets[i]:offsets[i + 1]``) and ``public_id`` (per
        event, None if absent).
    """
    return _nll.parse_obs(_text(path, text), qual2err=qual2err, phase_ids=phase_ids)


def obs_inputs(
    path=None, *, text: str | None = None, qual2err=None, phase_ids=None
) -> dict:
    """
    Read an NLLOC_OBS file as the pick arguments of `locate_arrays()`.

    The picks are those of `parse_obs()`, as NLLoc uses them: a pick
    with a ``BOX`` error has weight 0 (NLLoc ignores it). Pass the result
    straight on: ``locate_arrays(**obs_inputs(path), grids=grids, ...)``.

    Parameters
    ----------
    path : str or Path, optional
        Observation file; give ``path`` or ``text``.
    text : str, optional
        Observation text, instead of ``path``.
    qual2err : sequence of float, optional
        Error (s) of each quality class (``LOCQUAL2ERR``), as for
        `parse_obs()`.
    phase_ids : sequence of (str, list of str), optional
        ``(phase, [codes])`` pairs (``LOCPHASEID``), as for
        `parse_obs()`.

    Returns
    -------
    dict
        ``station``, ``phase``, ``instrument`` (lists of str), ``time`` (s
        since 1970), ``error`` (s), ``weight`` and ``offsets``: the
        arguments of the same names of `locate_arrays()`.
    """
    return _nll.obs_inputs(_text(path, text), qual2err=qual2err, phase_ids=phase_ids)


def write_obs(
    path,
    station,
    phase,
    time,
    error,
    offsets,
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

    The columns are those of `parse_obs()`, so ``write_obs(path,
    **parse_obs(other))`` copies a file, to the format's precision (0.1 ms
    and three significant digits of the error). Each event gets its
    ``PUBLIC_ID`` line (if it has one), its picks and a blank line.

    Parameters
    ----------
    path : str or Path
        File to write.
    station : sequence of str
        Station label of each pick (``NET_STA_LOC``, see
        `station_label()`).
    phase : sequence of str
        Phase of each pick.
    time : array_like of float
        Pick time (s since 1970).
    error : array_like of float
        Pick error (s; a quality class for ``QUAL`` errors).
    offsets : array_like of int
        Event offsets: event ``i`` is picks ``offsets[i]:offsets[i + 1]``.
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
        Coda duration (-1 if not given).
    amplitude : array_like of float, optional
        Amplitude (-1 if not given).
    period : array_like of float, optional
        Period (-1 if not given).
    weight : array_like of float, optional
        Prior weight (1 if not given).
    public_id : sequence of str or None, optional
        Public id of each event (none if not given).

    Raises
    ------
    ValueError
        If the columns differ in length, the offsets are invalid, an event
        has no picks (the format has no empty events), a text field is
        empty or not printable ASCII, a station is named ``PUBLIC_ID``,
        ``QUALITY`` or ``FOCALMECH`` (read as directives), a number is not
        finite or too large for the format, a ``GAU`` error is negative (the
        format reads that as the error of the phase's quality class) or a
        time falls outside the years 0-9999.

    Notes
    -----
    A ``QUAL`` error is a quality class: it reads back as the error of that
    class (``qual2err``), as NLLoc reads it. Coda durations, amplitudes and
    periods below 1e-30 read back as -1 (not given).
    """
    text = _nll.format_obs(
        list(station),
        list(phase),
        np.asarray(time, dtype=np.float64),
        np.asarray(error, dtype=np.float64),
        np.asarray(offsets, dtype=np.int64),
        instrument=_strings(instrument),
        component=_strings(component),
        onset=_strings(onset),
        first_motion=_strings(first_motion),
        error_type=_strings(error_type),
        coda_duration=_floats(coda_duration),
        amplitude=_floats(amplitude),
        period=_floats(period),
        weight=_floats(weight),
        public_id=None if public_id is None else list(public_id),
    )
    Path(path).write_text(text)


def _strings(values) -> list[str] | None:
    return None if values is None else list(values)


def _floats(values) -> np.ndarray | None:
    return None if values is None else np.asarray(values, dtype=np.float64)


def parse_hyp(path=None, *, text: str | None = None) -> list[dict]:
    """
    Read the events of a hypocenter-phase (``.hyp``) file.

    Parameters
    ----------
    path : str or Path, optional
        Hyp file (single or multi-event); give ``path`` or ``text``.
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
        `parse_obs()` plus
        ``travel_time``, ``residual``, ``weight`` (posterior),
        ``station_x``/``_y``/``_z`` and ``distance`` (m), ``azimuth``,
        ``ray_azimuth``, ``takeoff_angle``, ``ray_quality``, ``delay`` and
        ``travel_time_error``; ``prior_weight`` is the pick weight.
    """
    return _nll.parse_hyp(_text(path, text))


def read_scatter(path) -> tuple[float, np.ndarray]:
    """
    Read a NonLinLoc scatter (``.scat``) file.

    Parameters
    ----------
    path : str or Path
        Scatter file.

    Returns
    -------
    tuple of (float, numpy.ndarray)
        ``prob_max`` and the samples ``(n, 4)``: x, y, z (m) and pdf value.
    """
    return _nll.parse_scatter(Path(path).read_bytes())


def write_scatter(path, samples, prob_max: float | None = None) -> None:
    """
    Write pdf samples as a NonLinLoc scatter (``.scat``) file.

    The values are written as float32, as NonLinLoc does.

    Parameters
    ----------
    path : str or Path
        File to write.
    samples : array_like
        Samples ``(n, 4)``: x, y, z (m) and pdf value.
    prob_max : float, optional
        Largest pdf value of the header; by default the largest sample
        value (0 without samples).
    """
    samples = np.asarray(samples, dtype=np.float64)
    if prob_max is None:
        prob_max = float(samples[:, 3].max()) if samples.size else 0.0
    Path(path).write_bytes(_nll.format_scatter(float(prob_max), samples))


def parse_grid_header(path=None, *, text: str | None = None) -> dict:
    """
    Read a NonLinLoc grid header (``.hdr``) file.

    Parameters
    ----------
    path : str or Path, optional
        Header file; give ``path`` or ``text``.
    text : str, optional
        Header text, instead of ``path``.

    Returns
    -------
    dict
        ``shape``, ``origin``, ``spacing`` (m), ``grid_type``,
        ``float_type`` (``FLOAT`` or ``DOUBLE``), ``source`` (label, x, y, z
        in m; or None), ``projection`` (a `aseis.core.proj.Projection`, or
        None for ``TRANSFORM NONE``) and ``transform`` (the ``TRANSFORM``
        line as written, or None).

    See Also
    --------
    aseis.io.read_grid : Read a grid file as an xarray grid.
    """
    return _common.parse_grid_header(_text(path, text))


def format_grid_header(
    shape,
    origin,
    spacing,
    grid_type,
    *,
    float_type=None,
    source=None,
    projection=None,
    transform=None,
) -> str:
    """
    Write grid header text, the inverse of `parse_grid_header()`.

    Parameters
    ----------
    shape : sequence of int
        Nodes along x, y and z.
    origin : sequence of float
        Coordinates (m) of the first node.
    spacing : sequence of float
        Node spacing (m) along x, y and z.
    grid_type : str
        One of `aseis.core.grid.GRID_TYPES`, e.g. ``"TIME2D"`` or
        ``"PROB_DENSITY"``.
    float_type : str, default "FLOAT"
        ``"FLOAT"`` or ``"DOUBLE"``.
    source : tuple of (str, float, float, float), optional
        Source label and x, y, z (m); required by travel-time and angle
        grid types, refused by the others.
    projection : Projection or str, optional
        A `aseis.core.proj.Projection` NonLinLoc can express, or
        its text (e.g. TRANS arguments ``"AZIMUTHAL_EQUIDIST WGS-84 40.0
        -120.0 0.0"``); ``TRANSFORM NONE`` if not given.
    transform : str, optional
        A ``TRANSFORM`` line (as `parse_grid_header()` returns it), used
        when ``projection`` is not given.

    Returns
    -------
    str
        The header text.

    See Also
    --------
    aseis.core.grid.grid_header : The header of an xarray grid.
    """
    return _common.format_grid_header(
        list(shape),
        list(origin),
        list(spacing),
        grid_type,
        float_type=float_type,
        source=None if source is None else tuple(source),
        projection=as_projection(transform if projection is None else projection),
    )
