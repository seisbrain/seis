"""The stress tensors of groups of focal mechanisms with the SATSI rewrite."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from seis._seis import satsi as _satsi
from seis.core import _warn
from seis.core._mechanism import ANGLES, PLANES, mechanisms
from seis.core._params import Defaults
from seis.core.tables import to_tables
from seis.source.satsi._groups import cells, labels
from seis.warnings import IllConditionedWarning

DEFAULTS = Defaults(_satsi.DEFAULTS)
"""
Defaults of the parameters left ``None``, from the Rust binding.

pySATSI's, but for ``n_bootstrap``, which is what its manual recommends.
"""

LIMITS = MappingProxyType(dict(_satsi.LIMITS))
"""
Largest inputs of a call (more are a ValueError): ``max_mechanisms``
mechanisms, ``max_bootstrap`` bootstrap samples, and ``max_groups`` groups or
cells.
"""

MAX_CONDITION_NUMBER = 2.8
"""
The ``condition_number`` above which an ``IllConditionedWarning`` says that
the mechanisms are too alike: the stated uncertainties are then too small.
"""

_MIN_PLANE_SPREAD = 18.0
"""
The spread (degrees) of the faults about one direction below which the same
warning says so. Faults of one direction with errors of 10 degrees have 14;
random ones, or those close to failure in one stress, seldom less than 18.
"""


def _invert(columns, params: dict[str, Any], **options) -> dict[str, Any]:
    """The binding's result for the ``columns`` of mechanisms, with a warning
    where they are too alike."""
    columns = [np.asarray(x, dtype=np.float64) for x in columns]
    out = _satsi.stress_tensor(*columns, **options, **params)
    spread = out["plane_spread"]
    if spread < _MIN_PLANE_SPREAD:
        _warn.warn(
            IllConditionedWarning,
            "the mechanisms are too alike: their faults have about one direction "
            f"(within {spread:.0f} degrees), so only events on other faults can "
            "tell the stress, which may be tens of degrees outside the "
            "uncertainties",
        )
    elif out["condition_number"] > MAX_CONDITION_NUMBER:
        _warn.warn(
            IllConditionedWarning,
            "the mechanisms are too alike, or too few, to determine the stress well "
            f"(condition number {out['condition_number']:.1f}, above "
            f"{MAX_CONDITION_NUMBER}): it may lie outside the uncertainties",
        )
    return out


def _mechanisms(catalog) -> pd.DataFrame:
    """The `mechanisms()` of ``catalog``, or an error if there are none."""
    rows = mechanisms(catalog)
    if rows.empty:
        raise ValueError(f"catalog: no event has {PLANES}")
    return rows


def _planes(rows: pd.DataFrame, chosen: dict[str, np.ndarray]) -> pd.DataFrame:
    """The table of the ``chosen`` planes of the mechanisms ``rows``."""
    first = chosen["fault_plane"] == 1
    given = rows["nodal_plane"].to_numpy()
    chosen["fault_plane"] = np.where(first, given, 3 - given)
    ids = rows[["event_id", "focal_mechanism_id"]].reset_index(drop=True)
    return pd.concat([ids, pd.DataFrame(chosen)], axis=1)


def stress_tensor(
    catalog,
    *,
    fault_plane_probability: float | None = None,
    n_bootstrap: int | None = None,
    confidence_level: float | None = None,
    seed: int | None = None,
    max_iterations: int | None = None,
    instability_weight: float | None = None,
    friction: Sequence[float] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    The stress tensor that best explains the focal mechanisms of a catalog.

    All events are one group, taken to have slipped in the same stress:
    select those of one volume and time first. The stress is the one whose
    shear traction on the fault planes best fits their slip (Michael, 1984).
    Focal mechanisms give the directions of the three principal stresses and
    their relative size, not their absolute size.

    A focal mechanism does not tell which of its two nodal planes is the
    fault. The bootstrap samples therefore take either plane at random
    (Michael, 1987), and the uncertainties include the ambiguity. With
    ``max_iterations`` above 0, the planes closer to failure in the stress
    found so far become more probable (Vavryčuk, 2014).

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog
        Events with focal mechanisms, as `seis.source.hash.focal_mechanisms()`
        returns them. Each event gives its preferred, else first, mechanism.
        Events without nodal planes are left out, with an
        ``EventSkippedWarning``.
    fault_plane_probability : float, default 0.5
        The probability (0 to 1) that the preferred nodal plane of a
        mechanism (plane 1 where it names none) is the fault; 1 if the faults
        are known.
    n_bootstrap : int, default 1000
        Bootstrap samples: as many mechanisms as given, drawn with
        replacement. 0 gives no uncertainties.
    confidence_level : float, default 95
        The percentage of the samples that the uncertainties hold, above 0 and
        below 100.
    seed : int, default 0
        Seed of the bootstrap samples.
    max_iterations : int, default 0
        Most updates of the probabilities of the planes by their fault
        instability. They stop when the probabilities change by less than
        0.01 on average, usually within 10.
    instability_weight : float, default 0.5
        How sharply the instability chooses, from 0 (the probability follows
        the difference between the planes) to 1 (the less stable plane is the
        fault).
    friction : sequence of float, default 0.4, 0.45, ..., 1
        Friction coefficients of the faults (0 to 10); the instability is the
        median over them.

    Returns
    -------
    stress : dict
        Single values, but for the ``tensor``: ``n_mechanisms``;
        ``s1_azimuth``, ``s1_plunge`` and ``s1_uncertainty`` of the most
        compressive principal stress S1, and the same for ``s2`` and the
        least compressive ``s3``; ``shmax_azimuth``, the direction (0 to 180)
        of the largest horizontal compression (0 where it is the same in
        every direction), and ``shmax_uncertainty``; ``phi``, the relative
        size ``(S2 - S3) / (S1 - S3)``, and ``phi_uncertainty``;
        ``confidence_level``; ``misfit_angle``, the mean of the ``planes``;
        ``condition_number``, that of the equations, which is large where the
        mechanisms are too alike to determine the stress; and
        ``plane_spread``, how far the faults are from having one direction
        (see the notes). All angles are in degrees. The values are means over
        the samples. The uncertainty of an axis is the angle around it that
        holds ``confidence_level`` % of the samples.

        ``tensor`` is the mean stress as an array ``[rr, tt, pp, rt, rp,
        tp]`` (r up, t south, p east, QuakeML's order), tension positive,
        without its trace and scaled to ``S1 - S3 = 1``. The misfits refer to
        it.
    planes : pandas.DataFrame
        One row per mechanism: ``event_id``, ``focal_mechanism_id``, the
        ``strike``, ``dip`` and ``rake`` of the plane that is more likely the
        fault, ``fault_plane`` (1 or 2, the nodal plane of the catalog), its
        ``probability``, and ``misfit_angle``, the angle between its slip and
        the shear traction of the stress. Where that is not the plane given
        (the preferred one, else plane 1), its angles are computed from the
        plane given, and can differ from the rounded ones of the catalog.

    Raises
    ------
    ValueError
        If the mechanisms do not determine a stress tensor (fewer than three
        different ones, or slips that cancel out), or a parameter is out of
        range.

    Warns
    -----
    IllConditionedWarning
        The mechanisms are too alike for the uncertainties to be right:
        their faults have about one direction, or ``condition_number`` is
        above `MAX_CONDITION_NUMBER`.

    Notes
    -----
    **Faults of one direction** give a wrong stress with small uncertainties.
    ``plane_spread`` tells how far they are from it: the angle between the
    direction that suits the mechanisms best and the nearer normal of the two
    nodal planes of each, as the root mean square of its sine. Faults of all
    directions have about 34 degrees (31 with 20 mechanisms, 27 with 6). In
    simulations of whole regions, S1 was wrong by 4 degrees above 33, by 9
    degrees between 24 and 30, and by 20 degrees below 24, often outside its
    uncertainty. The warning comes only below 18, as faults close to failure in
    the stress have 20 to 31 too, and give the right one: the nodal planes tell
    them apart, as they are of two families.

    Examples
    --------
    ```python
    import seis.source.hash as hash
    import seis.source.satsi as satsi

    mechanisms = hash.focal_mechanisms(catalog, inventory, model)
    stress, planes = satsi.stress_tensor(mechanisms)
    ```
    """
    params = DEFAULTS.collect(locals())
    _satsi.check_params(**params)
    rows = _mechanisms(catalog)
    stress = _invert([rows[name] for name in ANGLES], params)
    planes = _planes(rows, stress.pop("planes"))
    return stress, planes


def stress_field(
    catalog,
    *,
    horizontal_spacing: float | None = None,
    depth_breaks: Sequence[float] | None = None,
    time_breaks: Sequence | None = None,
    damp_time: bool = False,
    groups: pd.Series | Mapping[str, Hashable] | None = None,
    neighbors: Iterable[tuple[Hashable, Hashable]] | None = None,
    damping: float | None = None,
    fault_plane_probability: float | None = None,
    n_bootstrap: int | None = None,
    confidence_level: float | None = None,
    seed: int | None = None,
    max_iterations: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    The stress tensors of many groups of focal mechanisms at once, such as the
    cells of a grid in space and time, those of neighbours drawn together.

    One inversion finds the stresses of all groups (Hardebeck & Michael,
    2006). It makes the misfit of the slips small, as `stress_tensor()` does,
    and with it the differences between the stresses of neighbours, which
    count by ``damping``. The stress of a group with few mechanisms is then
    held by its neighbours, and what changes from group to group is what the
    mechanisms ask for. By default the ``damping`` is the one with which the
    inversion predicts best the slips of mechanisms left out of it.

    Give a grid (``horizontal_spacing``, ``depth_breaks``, ``time_breaks``,
    or some of them) or groups of your own (``groups``, ``neighbors``).

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog
        Events with focal mechanisms, as for `stress_tensor()`. In a grid, an
        event counts with its preferred origin, else its last. Events without
        nodal planes, a label or an origin are left out, with an
        ``EventSkippedWarning``.
    horizontal_spacing : float, optional
        The side (m) of the cells on the map: squares, along north and east,
        with the events in the middle of the grid. By default the map is not
        divided.
    depth_breaks : sequence of float, optional
        The depths (m, increasing) that divide the events into layers. The
        first and the last layer are open: no event is left out. By default
        the depth is not divided.
    time_breaks : sequence of time, optional
        The times (increasing) that divide the events, as ``depth_breaks``.
    damp_time : bool, default False
        Whether cells before and after one of the ``time_breaks`` are
        neighbours too. That makes a change of the stress there too small, or
        hides it: give True only for a stress known to be steady, whose
        uncertainties are then narrower.
    groups : Series or dict, optional
        In place of a grid, a label for each event, by its ``event_id``.
        Labels can be anything a dict takes as a key.
    neighbors : iterable of pairs of labels, optional
        Which of the ``groups`` are neighbours. By default none are, and each
        group stands alone. In a grid, cells that share a side are, in depth
        as on the map, and in time with ``damp_time``. Cells and labels without
        mechanisms have no stress, but pass on that of their neighbours.
    damping : float, optional
        How much the squared differences between neighbours count, beside the
        squared misfits (slips have length 1, and the difference is the
        Frobenius norm of that of the two tensors). 0 gives each group its own
        stress. By default the best of the ``trade_off``.
    fault_plane_probability : float, default 0.5
        As in `stress_tensor()`.
    n_bootstrap : int, default 1000
        Bootstrap samples: as many mechanisms as in all groups together, drawn
        with replacement, with differences between neighbours drawn at random
        as large as the ``damping`` takes them to be. 0 gives no
        uncertainties.
    confidence_level : float, default 95
        The percentage of the samples that the uncertainties hold, above 0 and
        below 100.
    seed : int, default 0
        Seed of the bootstrap samples, and of the mechanisms left out in turn
        to choose the ``damping``. The order of the events can change which
        samples are drawn, as another seed does, but not the ``damping``.
    max_iterations : int, default 0
        As in `stress_tensor()`. An event's planes are judged by the stress of
        its group, with the default ``instability_weight`` and ``friction``.
        The ``damping`` is chosen before the first iteration.

    Returns
    -------
    stress : pandas.DataFrame
        One row per group with mechanisms. ``group`` is the label, or the
        number of the cell. For a grid, the directions that are divided
        follow: ``latitude`` and ``longitude`` of the centre of the cell,
        ``min_depth`` and ``max_depth`` (infinite for the open layers),
        ``start_time`` and ``end_time`` (NaT for the open ones). Then the
        values of `stress_tensor()` for each group, with the tensor in the
        columns ``tensor_rr``, ``tensor_tt``, ``tensor_pp``, ``tensor_rt``,
        ``tensor_rp`` and ``tensor_tp``. ``misfit_angle``,
        ``condition_number`` and ``plane_spread`` are those of the group's own
        mechanisms.
        ``attrs["damping"]`` is the damping taken (NaN if there are no
        neighbours and none is given), ``attrs["confidence_level"]`` the
        level.

        A group whose mechanisms, with those of all groups it is connected
        with, do not determine a stress has NaN.
    planes : pandas.DataFrame
        One row per mechanism: that of `stress_tensor()`, with the ``group``.
    trade_off : pandas.DataFrame
        One row per ``damping`` tried, for the groups that have neighbours:
        the ``misfit`` (the root mean square of the slip, of length 1, that is
        not explained), the ``roughness`` (that of the differences between
        neighbours), and the ``prediction_misfit``, which is the ``misfit`` of
        mechanisms left out, a tenth at a time. It is smallest where
        ``is_chosen`` is true. A damping that is given is the only row.

    Raises
    ------
    ValueError
        If neither a grid nor ``groups`` are given, or both; if no event can
        be used; if the grid has more than ``LIMITS["max_groups"]`` cells; if
        there are more than 50 million samples, one for each group with
        mechanisms and each of ``n_bootstrap``; if a group with neighbours has
        so many mechanisms on one plane, thousands of them, that rounding
        hides what they do not determine, as given or in a bootstrap sample; or
        for a parameter out of range.

    Warns
    -----
    EventSkippedWarning
        For events that are left out.
    IllConditionedWarning
        For groups without a stress, and for those whose mechanisms, with
        those of all groups they are connected with, are too alike: their
        faults have about one direction, or their condition number is above
        `MAX_CONDITION_NUMBER`.

    Notes
    -----
    **The uncertainties** of a damped stress hold two things: the scatter of
    the mechanisms, and how far the stress of a group may lie from what its
    neighbours make of it. The bootstrap of the mechanisms knows only the
    first. The second comes from differences between neighbours that are drawn
    for each sample with the size that ``damping`` stands for (Wahba, 1983).

    **Mechanisms that are all alike**, as those of one fault, repeat one error
    of the method, so many of them know the stress no better than few. Where a
    group with neighbours has only such, they are drawn, and left out to
    choose the ``damping``, all together. Its uncertainties are then large.
    Where the faults of all groups have about one direction, the
    uncertainties are too small, mostly without a warning. The
    ``plane_spread`` of all mechanisms together, from `stress_tensor()`, tells
    (see its notes); that of a group alone is small by chance if it has few.

    **Small cells** cost less than one would think, as the damping makes up for
    few mechanisms. Cells that are too large hide changes of the stress within
    them, which no uncertainty shows.

    **A change with time** keeps its size, as the periods between
    ``time_breaks`` stand apart. Where SHmax turned by 20 degrees everywhere at
    one of them, with 50 to 300 mechanisms in each period, the change came out
    as 20 degrees, and the uncertainties held SHmax in 98 to 100 % of the cells.
    Where nothing changed, at most 3 % of the cells showed a change larger than
    its uncertainty. With ``damp_time=True`` the 20 degrees came out as 1 to 12,
    held in 34 to 84 %, and the uncertainties were about a quarter narrower.

    Examples
    --------
    ```python
    import seis.source.satsi as satsi

    # Cells of 5 km, above and below 8 km depth, before and after a mainshock.
    stress, planes, trade_off = satsi.stress_field(
        mechanisms,
        horizontal_spacing=5_000,
        depth_breaks=[8_000],
        time_breaks=["2024-01-01T07:10:09"],
    )

    # Groups of your own: a label for each event, and which are neighbours.
    stress, planes, trade_off = satsi.stress_field(
        mechanisms,
        groups={"event 1": "north", "event 2": "middle", "event 3": "south"},
        neighbors=[("north", "middle"), ("middle", "south")],
    )
    ```
    """
    single = ("instability_weight", "friction")  # (of `stress_tensor()` only)
    params = DEFAULTS.collect(locals(), [k for k in DEFAULTS if k not in single])
    _satsi.check_params(**params)
    grid = (horizontal_spacing, depth_breaks, time_breaks)
    has_grid = any(x is not None for x in grid)
    if has_grid == (groups is not None) or (has_grid and neighbors is not None):
        raise ValueError(
            "give either a grid (horizontal_spacing, depth_breaks, time_breaks) or "
            "groups, with or without their neighbors"
        )
    if damp_time and time_breaks is None:
        raise ValueError("damp_time: must be False without time_breaks, got True")
    tables = to_tables(catalog, need_origin=has_grid, read_picks=False)
    rows = _mechanisms(tables)
    events = rows["event_id"].to_numpy()
    if has_grid:
        found = cells(events, tables, *grid, damp_time=damp_time)
    else:
        found = labels(events, groups, neighbors)
    kept = found.row >= 0
    rows = rows[kept]
    try:
        out = _satsi.stress_field(
            *(rows[name].to_numpy(np.float64) for name in ANGLES),
            found.row[kept],
            len(found.table),
            found.neighbors,
            damping,
            **params,
        )
    except ValueError as error:
        if not hasattr(error, "group"):
            raise
        # (its number there is the label here)
        why = str(error).partition(": ")[2]
        label = found.table["group"].iloc[error.group]
        raise ValueError(f"group {label}: {why}") from None

    stress = pd.DataFrame(out["stress"])
    names = found.table.iloc[stress.pop("group")].reset_index(drop=True)
    none = stress["phi"].isna().to_numpy()
    one = ~none & (out["shared_plane_spread"] < _MIN_PLANE_SPREAD)
    alike = ~none & ~one & (out["shared_condition_number"] > MAX_CONDITION_NUMBER)
    for these, why in (
        (none, "whose mechanisms, with those of their neighbours, determine no stress"),
        (
            one,
            "whose mechanisms, with those of their neighbours, are too alike: their "
            "faults have about one direction, so only events on other faults can "
            "tell the stress, which may be tens of degrees outside the uncertainties",
        ),
        (
            alike,
            "whose mechanisms, with those of their neighbours, are too alike, or too "
            "few, to determine the stress well: it may lie outside the uncertainties",
        ),
    ):
        _warn.warn_events(
            IllConditionedWarning, why, names["group"][these], noun="group(s)"
        )
    stress = pd.concat([names, stress], axis=1)
    stress.attrs["damping"] = out["damping"]
    level = DEFAULTS.value("confidence_level", confidence_level)
    stress.attrs["confidence_level"] = level
    planes = _planes(rows, out["planes"])
    planes.insert(2, "group", found.table["group"].to_numpy()[found.row[kept]])
    trade_off = pd.DataFrame(out["trade_off"])
    trade_off["is_chosen"] = trade_off["damping"] == out["damping"]
    return stress, planes, trade_off


def stress_tensor_arrays(
    strike,
    dip,
    rake,
    *,
    fault_plane_probability=None,
    n_bootstrap: int | None = None,
    confidence_level: float | None = None,
    seed: int | None = None,
    max_iterations: int | None = None,
    instability_weight: float | None = None,
    friction: Sequence[float] | None = None,
    _debug_input_addresses: bool = False,
) -> dict[str, Any]:
    """
    The stress tensor of a group of focal mechanisms from arrays.

    As `stress_tensor()`, which describes the method, with every bootstrap
    sample.

    Parameters
    ----------
    strike, dip, rake : array_like of float
        One nodal plane of each mechanism (degrees, Aki & Richards).
    fault_plane_probability : float or array_like of float, default 0.5
        The probability (0 to 1) that the plane given, not the auxiliary
        plane, is the fault: one for all mechanisms, or one for each.
    n_bootstrap, seed, max_iterations : int
        As in `stress_tensor()`.
    confidence_level, instability_weight : float
        As in `stress_tensor()`.
    friction : sequence of float
        As in `stress_tensor()`.

    Returns
    -------
    dict
        The ``stress`` of `stress_tensor()`, and:

        - ``planes``: a dict of arrays, one value per mechanism, as the
          ``planes`` table of `stress_tensor()`; ``fault_plane`` is 1 for the
          plane given and 2 for the auxiliary plane.
        - ``samples``: a dict of arrays, one value per sample: ``tensor``
          (n, 6), ``s1_azimuth``, ``s1_plunge``, ..., ``s3_plunge``,
          ``shmax_azimuth`` and ``phi``. The first sample is the mechanisms
          themselves on their more probable planes, the ``n_bootstrap``
          others are the bootstrap's.

    Raises
    ------
    ValueError
        As `stress_tensor()`, or for a value that is not finite or a dip
        outside 0 to 90.
    """
    params = DEFAULTS.collect(locals())
    columns = [strike, dip, rake]
    if fault_plane_probability is not None and np.ndim(fault_plane_probability) > 0:
        columns.append(params.pop("fault_plane_probability"))
    return _invert(
        columns, params, samples=True, _debug_input_addresses=_debug_input_addresses
    )
