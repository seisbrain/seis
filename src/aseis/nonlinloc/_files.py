"""
Readers and writers of NonLinLoc text and binary files: control files,
NLLOC_OBS observations, hypocenter-phase (``.hyp``) files, scatter
(``.scat``) files and grid headers. Times are float seconds since
1970-01-01 (UTC, no leap seconds); coordinates are km.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aseis._aseis import nonlinloc as _nll

#: Field names of the parsed control statements, by keyword.
CONTROL_FIELDS = {k: tuple(v) for k, v in _nll.CONTROL_FIELDS.items()}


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


def parse_control(path=None, *, text: str | None = None) -> list[tuple[str, dict]]:
    """
    Statements of a NonLinLoc control file ``path`` (or ``text``), in order and
    without comments: ``(keyword, fields)``. Statements listed in
    :data:`CONTROL_FIELDS` have named fields (``LAYER`` gives ``depth``,
    ``vp``, ``vp_grad``...); others a single ``text`` field.
    """
    return [(k, dict(v)) for k, v in _nll.parse_control(_text(path, text))]


def format_control(statements) -> str:
    """Control-file text of ``(keyword, fields)`` statements (:func:`parse_control`)."""
    return _nll.format_control([(k, dict(v)) for k, v in statements])


def control_inputs(path=None, *, text: str | None = None) -> dict:
    """
    What a control file ``path`` (or ``text``) defines, as arguments of this
    package: ``layers`` (``(n, 7)``: depth, vp, vp gradient, vs, vs
    gradient, density, density gradient), ``model_grid`` (shape, origin,
    spacing, grid type; or None), ``mode`` and ``angles`` (``GTMODE``),
    ``station`` and ``station_xyz`` (``GTSRCE``, km), ``projection``
    (``TRANS``), ``qual2err``, ``phase_ids`` and ``locate``: keyword
    arguments of :func:`aseis.nonlinloc.locate_arrays` from the ``LOC*``
    statements and ``TRANS``, ``search_grid`` (``LOCGRID``) included, or
    None if ``LOCGRID`` or ``LOCSEARCH`` is missing::

        inputs = control_inputs("nlloc.in")
        obs = parse_obs("picks.obs", qual2err=inputs["qual2err"],
                        phase_ids=inputs["phase_ids"])
        locate_arrays(obs["station"], obs["phase"], obs["time"],
                      obs["error"], obs["offsets"], grids,
                      weight=obs["weight"], **inputs["locate"])
    """
    out = _nll.control_inputs(_text(path, text))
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
    Picks of the NLLOC_OBS file ``path`` (or ``text``) as columns: ``station``,
    ``instrument``, ``component``, ``onset``, ``phase``, ``first_motion``,
    ``error_type`` (lists of str), ``time`` (s since 1970), ``error`` (s),
    ``coda_duration``, ``amplitude``, ``period``, ``weight`` (float64);
    ``offsets`` (int64, events are ``offsets[i]:offsets[i + 1]``) and
    ``public_id`` (per event, None if absent). Phases are kept as written.
    ``qual2err`` maps quality classes to errors (``LOCQUAL2ERR``): ``QUAL``
    errors are classes, and negative ``GAU`` errors take the class 0 error
    for P phases and the class 1 error otherwise, where ``phase_ids`` (a
    list of ``(phase, [codes])``, ``LOCPHASEID``) decides which codes are
    P.
    """
    return _nll.parse_obs(_text(path, text), qual2err=qual2err, phase_ids=phase_ids)


def parse_hyp(path=None, *, text: str | None = None) -> list[dict]:
    """
    Events of the ``.hyp`` file ``path`` (or ``text``; single or
    multi-event): one dict
    per ``NLLOC`` block with ``status``, ``status_comment``, ``file_root``,
    ``values`` (``"TAG.key"`` -> number with the keys as written in the
    file, e.g. ``"HYPOCENTER.x"``, ``"QUALITY.RMS"``,
    ``"STATISTICS.ExpectX"``, ``"STATISTICS.Y"``, ``"STATISTICS.YY"``),
    ``text`` (tag -> rest of the line: ``SIGNATURE``, ``TRANSFORM``...),
    ``origin_time`` (s since 1970) and ``phases`` (columns as
    :func:`parse_obs` plus ``travel_time``, ``residual``, ``weight``
    (posterior), ``station_x``/``_y``/``_z``, ``distance``, ``azimuth``,
    ``ray_azimuth``, ``takeoff_angle``, ``ray_quality``, ``delay`` and
    ``travel_time_error``; ``prior_weight`` is the pick weight).
    """
    return _nll.parse_hyp(_text(path, text))


def read_scatter(path) -> tuple[float, np.ndarray]:
    """
    ``(prob_max, samples)`` of a ``.scat`` file; samples ``(n, 4)``: x, y,
    z (km) and pdf value.
    """
    return _nll.parse_scatter(Path(path).read_bytes())


def write_scatter(path, samples, prob_max: float | None = None) -> None:
    """
    Write scatter samples ``(n, 4)`` (x, y, z km, pdf value) as a
    NonLinLoc ``.scat`` file (float32). ``prob_max`` defaults to the
    largest sample value.
    """
    samples = np.asarray(samples, dtype=np.float64)
    if prob_max is None:
        prob_max = float(samples[:, 3].max()) if samples.size else 0.0
    Path(path).write_bytes(_nll.format_scatter(float(prob_max), samples))


def parse_grid_header(path=None, *, text: str | None = None) -> dict:
    """
    Fields of the grid header file ``path`` (``.hdr``, or ``text``):
    ``shape``, ``origin``, ``spacing`` (km), ``grid_type``, ``float_type``,
    ``source`` (label, x, y, z or None) and ``projection`` (TRANS arguments
    or None).
    """
    return _nll.parse_grid_header(_text(path, text))


def format_grid_header(
    shape, origin, spacing, grid_type, *, float_type=None, source=None, projection=None
) -> str:
    """Grid header text (the inverse of :func:`parse_grid_header`)."""
    return _nll.format_grid_header(
        list(shape),
        list(origin),
        list(spacing),
        grid_type,
        float_type=float_type,
        source=None if source is None else tuple(source),
        projection=projection,
    )
