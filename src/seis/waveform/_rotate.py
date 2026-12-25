"""Rotation of the components of a station."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from seis._patch import Patch, Spool
from seis._seis import patch as _bindings
from seis._seis import waveform as _wf
from seis.core import _lanes, _warn
from seis.core.select import NSLC
from seis.core.stations import orientation_table
from seis.warnings import MissingWaveformWarning

#: The components each method takes, the first set that an instrument has,
#: and those it gives in their place.
_METHODS = {
    "NE->RT": (("NE",), "RT"),
    "RT->NE": (("RT",), "NE"),
    "->ZNE": (("ZNE", "Z12", "Z23", "123", "UVW"), "ZNE"),
}

#: Why the components of an instrument cannot be rotated to ZNE.
_NONE = "the inventory has no one orientation for each of the three"
_CHANGES = (
    "an orientation changes within a record of the three: cut the records at the "
    "change first, with select(time=...)"
)
_PLANE = "by the inventory, the three lie in one plane"

#: The direction (up, north, east) of each component.
_AXES = dict(zip("ZNE", np.eye(3), strict=True))


def rotate(
    waveforms,
    method: str,
    *,
    back_azimuth: float | Mapping[str, float] | None = None,
    stations=None,
) -> Patch | Spool:
    """
    Rotate the components of each instrument into other directions.

    The components of an instrument belong together, in whatever patches they are, and
    are rotated over the times that all of them cover.

    Parameters
    ----------
    waveforms : Patch, Spool or obspy.Stream
        The records: anything that `seis.spool()` reads. All components of a station
        must have the same units, so remove the response first where their
        sensitivities differ.
    method : str
        ``"NE->RT"``: north and east into radial (away from the source) and transverse
        (90° clockwise from radial, seen from above). ``"RT->NE"``: back. ``"->ZNE"``:
        three components of any directions, such as 1, 2 and 3, U, V and W, or those of
        a sensor that is not aligned, into up, north and east.
    back_azimuth : float, or mapping or pandas.Series of float
        For ``"NE->RT"`` and ``"RT->NE"``: the azimuth from the station to the source
        (degrees clockwise from north), one for all stations, or one for each by its
        codes, such as ``{"IU.ANMO": 57.1, "IU.COLA": 231.4}``.
        `seis.core.geo.gps2dist_azimuth()` gives it.
    stations : path, Inventory or pandas.DataFrame
        For ``"->ZNE"``: the orientations of the channels.

    Returns
    -------
    Patch or Spool
        A patch for a patch, else a spool: the records given, with the rotated samples
        in the place of the old ones, under their new channel codes (``HHR``), cut to
        the times that were rotated. Other channels stay as they were. What cannot be
        rotated, for lack of a component or an orientation, is left out with a
        `MissingWaveformWarning`.

    Examples
    --------
    ```python
    import seis.waveform as wf
    from seis import examples

    records = examples.make_source(n_events=1, n_stations=4).waveforms
    zrt = wf.rotate(records, "NE->RT", back_azimuth=57.1)
    ```

    More in the [guide](../user-guide/patch.qmd#rotate-the-components).
    """
    if method not in _METHODS:
        raise ValueError(
            f"method: must be one of {', '.join(_METHODS)}, got {method!r}"
        )
    by_angle = method != "->ZNE"
    needed, other = ("back_azimuth", "stations")[:: 1 if by_angle else -1]
    given = {"back_azimuth": back_azimuth, "stations": stations}
    if given[needed] is None or given[other] is not None:
        raise ValueError(f"{method!r} takes {needed}, and not {other}")
    sets, into = _METHODS[method]
    lanes = _lanes.given_lanes(waveforms)
    found, alone = _instruments(lanes, sets)
    lanes.check_codes([*alone, *(k for group, _ in found for k in group)])
    aligned: set[int] = set()
    left: dict[str, list[int]] = {
        f"no {' or '.join(sets)} of one sampling rate at the same times, or an "
        "earlier record has their times": alone
    }
    if by_angle:
        matrices = _horizontal(lanes, found, method, back_azimuth)
        _warn_of_others(lanes, set(sets[0]))
    else:
        matrices, aligned = _oriented(lanes, found, alone, stations)
    # (an instrument whose components all point as their codes say stays as it is)
    askew = {lanes.ids[k][:-1] for g, _ in found for k in g if k not in aligned}
    turned = []
    gone: set[int] = set()
    for (group, span), matrix in zip(found, matrices, strict=True):
        if lanes.ids[group[0]][:-1] not in askew:
            continue
        if isinstance(matrix, str):
            left.setdefault(matrix, []).extend(group)
            continue
        become = dict(zip(group, into, strict=True))
        if group[0] in aligned:  # (a vertical that points up is one already)
            del become[group[0]]
        turned.append((group, span, matrix, become))
        gone.update(become)
    for why, of in left.items():
        out = dict.fromkeys(k for k in of if k not in aligned and k not in gone)
        _warn.warn_events(
            MissingWaveformWarning,
            f"left out: {why}",
            [lanes.ids[k] for k in out],
            noun="record(s)",
            count=len(out),
        )
        gone.update(out)
    kept = [k for k in range(len(lanes)) if k not in gone]
    pieces = [_lanes.Piece(k, 0, int(lanes.npts[k])) for k in kept]
    for group, (first, count), matrix, become in turned:
        _check_units(lanes, group)
        _check_free(lanes, group, become, kept)
        rows = [
            lanes.samples(k)[at : at + count]
            for k, at in zip(group, first, strict=True)
        ]
        dtype = np.result_type(np.float32, *rows)
        for k, at, weights in zip(group, first, matrix, strict=True):
            if k not in become:
                continue
            samples = sum(w * x for w, x in zip(weights, rows, strict=True))
            pieces.append(
                _lanes.Piece(
                    k,
                    at,
                    count,
                    samples.astype(dtype),
                    lanes.channel[k][:-1] + become[k],
                    (group[0], first[0]),
                )
            )
    return lanes.pieces(pieces)


def _instruments(lanes: _lanes.Lanes, sets: tuple[str, ...]):
    """The lanes of each instrument, one of each component, that have a stretch
    of time in common, with it (`Lanes.common()`), no time twice; and the lanes
    of these components without one."""
    found, alone = [], []
    for components in lanes.by_instrument.values():
        spans = []
        for rank, letters in enumerate(sets):  # (a station can change its codes)
            groups: list[list[int]] = [[]]
            for c in letters:
                each = np.array(components.get(c, ()), dtype=np.int64)
                groups = [
                    [*group, int(k)]
                    for group in groups
                    for k in (each[_overlap(lanes, each, group)] if group else each)
                ]
            for group in groups:
                if span := lanes.common(group):
                    begin = lanes.times(span[0][:1], group[:1])[0].astype(np.int64)
                    spans.append((int(begin), rank, group, *span))
        used: set[int] = set()
        end = -np.inf
        for begin, _, group, first, count in sorted(spans):
            # (where records overlap, those that begin first are taken)
            step = lanes.step[group[0]]
            done = max(int(np.ceil((end - begin) / step + 0.5)), 0) if used else 0
            if done < count:
                found.append((group, ([k + done for k in first], count - done)))
                used.update(group)
                end = begin + (count - 1) * step
        for c in sorted(set("".join(sets))):
            alone += [k for k in components.get(c, ()) if k not in used]
    return found, alone


def _overlap(lanes: _lanes.Lanes, each: np.ndarray, group: list[int]) -> np.ndarray:
    """Which of these lanes have a time in common with all of ``group``."""
    begin, end = lanes.start[group].max(), lanes.end[group].min()
    return (lanes.start[each] <= end) & (lanes.end[each] >= begin)


def _horizontal(lanes: _lanes.Lanes, found, method: str, back_azimuth) -> list:
    """The matrix of each instrument in ``found`` between N, E and R, T."""
    stations = [f"{lanes.network[g[0]]}.{lanes.station[g[0]]}" for g, _ in found]
    if isinstance(back_azimuth, Mapping | pd.Series):
        angles = dict(back_azimuth)
        if missing := sorted(set(stations) - set(angles)):
            raise ValueError(
                f"back_azimuth: none for {', '.join(missing[:5])}"
                f"{' and others' if len(missing) > 5 else ''}"
            )
    else:
        angles = dict.fromkeys(stations, back_azimuth)
    matrices = {}
    for station in stations:
        try:
            angle = float(angles[station])
        except (TypeError, ValueError):
            angle = np.nan
        if not np.isfinite(angle):
            raise ValueError(
                f"back_azimuth: {angles[station]!r} for {station}, not a number of "
                "degrees"
            )
        # (what a movement north and one east give, the columns; R points away
        # from the source, and the way back is the transposed matrix)
        axes = [_wf.ne_to_rt(*ne, angle + 180.0) for ne in ((1.0, 0.0), (0.0, 1.0))]
        matrices[station] = np.array(axes).T if method == "NE->RT" else np.array(axes)
    return [matrices[station] for station in stations]


def _warn_of_others(lanes: _lanes.Lanes, components: set[str]) -> None:
    """Of the instruments that have horizontals of other directions only."""
    others = []
    for code, of in lanes.by_instrument.items():
        letters = sorted(set(of) & set("123UVW"))
        if len(letters) > 1 and not set(of) & components:
            others.append(f"{'.'.join(code)}[{''.join(letters)}]")
    _warn.warn_events(
        MissingWaveformWarning,
        "left as they are: rotate them with '->ZNE' and an inventory first",
        others,
        noun="instrument(s)",
    )


def _oriented(lanes: _lanes.Lanes, found, alone: list[int], stations):
    """The matrix of each instrument in ``found`` to Z, N and E, or why it has
    none; and the lanes that point as their codes say."""
    channels = orientation_table(stations)
    groups: dict[str, list[int]] = {}
    for k, codes in enumerate(zip(*(channels[c] for c in NSLC), strict=True)):
        groups.setdefault(".".join(codes), []).append(k)
    start, end = (
        channels[c].to_numpy().astype(np.int64) for c in ("time_min", "time_max")
    )
    end = np.where(end == np.iinfo(np.int64).min, np.iinfo(np.int64).max, end)
    azimuth, dip = np.radians(channels[["azimuth", "dip"]].to_numpy()).T
    # (what a movement up, north and east gives on each channel)
    axes = np.array(
        [-np.sin(dip), np.cos(dip) * np.cos(azimuth), np.cos(dip) * np.sin(azimuth)]
    ).T

    def direction(k: int) -> np.ndarray | str:
        """That of a lane over all of its record, or why there is none."""
        rows = np.array(groups.get(lanes.ids[k], []), dtype=np.int64)
        # (a record starts a little before midnight, or ends with the first
        # sample of the next day)
        half = int(min(lanes.step[k] / 2, (lanes.end[k] - lanes.start[k]) / 2))
        first, last = lanes.start[k] + half, lanes.end[k] - half
        rows = rows[(start[rows] <= last) & (end[rows] > first)]
        if (
            not len(rows)
            or start[rows].min() > first
            or end[rows].max() < last
            or not np.isfinite(axes[rows]).all()
        ):
            return _NONE
        same = np.allclose(axes[rows], axes[rows[0]], atol=1e-9)
        return axes[rows[0]] if same else _CHANGES

    ways = {k: direction(k) for k in {*alone, *(k for g, _ in found for k in g)}}
    aligned = {
        k
        for k, way in ways.items()
        if not isinstance(way, str)
        and np.allclose(way, _AXES.get(lanes.channel[k][-1:].upper(), 0.0), atol=1e-9)
    }
    matrices = []
    for group, _ in found:
        why = [way for k in group if isinstance(way := ways[k], str)]
        rows = np.array([way for k in group if not isinstance(way := ways[k], str)])
        if not why and abs(rows[0] @ np.cross(rows[1], rows[2])) < 0.01:
            why = [_PLANE]  # (the volume is 1 at right angles)
        matrices.append(why[0] if why else np.linalg.inv(rows))
    return matrices, aligned


def _check_free(
    lanes: _lanes.Lanes, group: list[int], become: dict[int, str], kept: list[int]
) -> None:
    """``ValueError`` if one of the lanes ``kept`` has the codes of one that a
    lane of ``group`` becomes (its new component), at the same time."""
    codes = {lanes.ids[k][:-1] + c: lanes.ids[k] for k, c in become.items()}
    same = np.array([k for k in kept if lanes.ids[k] in codes], dtype=np.int64)
    for k in same[_overlap(lanes, same, group)]:
        raise ValueError(
            f"waveforms: it has {lanes.ids[k]} beside {codes[lanes.ids[k]]}, which "
            "would become it: select the components to rotate"
        )


def _check_units(lanes: _lanes.Lanes, group: list[int]) -> None:
    """``ValueError`` if lanes rotated together state other units."""
    stated = {k: u for k, u in zip(group, lanes.units(group), strict=True) if u}
    for k, units in stated.items():
        one = next(iter(stated))
        if not _bindings.same_units(units, stated[one]):
            raise ValueError(
                f"waveforms: {lanes.ids[one]} is in {stated[one]} and {lanes.ids[k]} "
                f"in {units}: rotate components of the same units"
            )
