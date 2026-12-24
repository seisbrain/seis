"""The stress tensors of groups of focal mechanisms with the SATSI rewrite."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from seis._seis import satsi as _satsi
from seis.core import _warn
from seis.core._checks import percent
from seis.core._mechanism import ANGLES, PLANES, mechanisms
from seis.core._params import (
    Defaults,
    check_given,
    check_settings,
    takes_settings,
)
from seis.core.tables import to_tables
from seis.source.satsi._groups import cells, labels
from seis.warnings import PoorFitWarning

SETTINGS = Defaults(
    {name: _satsi.DEFAULTS[name] for name in ("instability_weight", "friction")}
)
"""
The ``settings`` of `stress_tensor()` and their defaults, under pySATSI's own
names. Give only those that you change; the
[guide](../user-guide/satsi.qmd#settings) says what each one does.
"""

#: A ``condition_number`` above it is of mechanisms that are too alike (the
#: guide, "Check the result").
MAX_CONDITION_NUMBER = 2.8

_ALIKE = (
    "too alike to determine the stress, which can be tens of degrees wrong, also "
    "where its uncertainties are small"
)


def _check(**params) -> None:
    """Error for a parameter that is None or out of its range."""
    check_given(params)
    _satsi.check_params(**params)
    percent("confidence_level", params["confidence_level"])


def _mechanisms(catalog) -> pd.DataFrame:
    """The `mechanisms()` of ``catalog``, or an error if there are none."""
    rows = mechanisms(catalog)
    if rows.empty:
        raise ValueError(f"catalog: no event has {PLANES}")
    return rows


def _angles(rows: pd.DataFrame, fault_plane_probability: float) -> list[np.ndarray]:
    """The strike, dip and rake of the mechanisms ``rows``, or an error if some do
    not say which of their planes has a ``fault_plane_probability`` that is not
    the same for both."""
    either = rows["event_id"][rows["is_either"]]
    if len(either) and fault_plane_probability != 0.5:
        raise ValueError(
            "fault_plane_probability: must be 0.5 where a mechanism has two nodal "
            "planes and no preferred_plane (1 or 2), got "
            f"{fault_plane_probability} with "
            + _warn.warning_message("without one", either, limit=3)
        )
    return [rows[name].to_numpy(np.float64) for name in ANGLES]


def _planes(rows: pd.DataFrame, chosen: dict[str, np.ndarray]) -> pd.DataFrame:
    """The table of the ``chosen`` planes of the mechanisms ``rows``."""
    first = chosen["fault_plane"] == 1
    given = rows["nodal_plane"].to_numpy()
    chosen["fault_plane"] = np.where(first, given, 3 - given)
    ids = rows[["event_id", "focal_mechanism_id"]].reset_index(drop=True)
    return pd.concat([ids, pd.DataFrame(chosen)], axis=1)


@takes_settings(SETTINGS)
def stress_tensor(
    catalog,
    *,
    fault_plane_probability: float = 0.5,
    choose_planes: bool = False,
    n_bootstrap: int = 1000,
    confidence_level: float = 95.0,
    seed: int = 0,
    settings: Mapping | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    The stress tensor that best explains the focal mechanisms of a catalog.

    All events are one group, taken to have slipped in the same stress:
    select those of one volume and time first. Focal mechanisms give the
    directions of the three principal stresses and their relative size, not
    their absolute size (Michael, 1984, 1987).

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog
        Events with focal mechanisms, as `seis.source.hash.focal_mechanisms()`
        gives them. Each event counts with its preferred, else first,
        mechanism.
    fault_plane_probability : float, default 0.5
        The probability (0 to 1) that the preferred nodal plane of a mechanism
        is the fault; 1 if the faults are known, which allows no
        ``choose_planes``. Unless it is 0.5, each mechanism must say which plane
        it prefers (``preferred_plane``, 1 or 2), or have only one.
    choose_planes : bool, default False
        Whether the nodal plane that is closer to failure in the stress found
        becomes the more probable fault, and the stress is found again, until the
        probabilities change by less than 0.01 on average, at most 10 times
        (Vavryčuk, 2014).
    n_bootstrap : int, default 1000
        Bootstrap samples, from which the uncertainties come: as many
        mechanisms as given, drawn with replacement, on either plane. 0 gives
        no uncertainties (NaN).
    confidence_level : float, default 95.0
        The percentage of the samples that the uncertainties hold, above 1 and
        below 100.
    seed : int, default 0
        Seed of the bootstrap samples.
    settings : dict, optional
        The parameters of ``choose_planes`` by pySATSI's names, only those you
        change, such as ``{"friction": [0.6]}``: see `SETTINGS`.

    Returns
    -------
    stress : dict
        Single values, but for the ``tensor``; all angles in degrees.

        - ``n_mechanisms``.
        - ``s1_azimuth``, ``s1_plunge`` and ``s1_uncertainty`` of the most
          compressive principal stress S1, and the same for ``s2`` and the
          least compressive ``s3``. The uncertainty is the angle around the
          axis that holds ``confidence_level`` % of the samples.
        - ``shmax_azimuth``, the direction (0 to 180) of the largest
          horizontal compression (0 where it is the same in every direction),
          and ``shmax_uncertainty``.
        - ``phi``, the relative size ``(S2 - S3) / (S1 - S3)``, and
          ``phi_uncertainty``.
        - ``confidence_level``, that of the uncertainties.
        - ``misfit_angle``, the mean of the ``planes``.
        - ``condition_number`` and ``plane_spread``, which tell whether the
          mechanisms determine the stress: look at both. The
          [guide](../user-guide/satsi.qmd#check) says how. A ``PoorFitWarning``
          comes where the first is above 2.8.
        - ``converged``, whether the probabilities came to rest within the at
          most 10 times of ``choose_planes``; true without it.
        - ``tensor``, the stress as an array ``[rr, tt, pp, rt, rp, tp]`` (r
          up, t south, p east, QuakeML's order), tension positive, without its
          trace and scaled to ``S1 - S3 = 1``.
    planes : pandas.DataFrame
        One row per mechanism: ``event_id``, ``focal_mechanism_id``, the
        ``strike``, ``dip`` and ``rake`` of the plane that is more likely the
        fault, ``fault_plane`` (1 or 2, the nodal plane of the catalog), its
        ``probability``, and ``misfit_angle``, the angle between its slip and
        the shear traction of the stress.

    Examples
    --------
    ```python
    import seis.source.hash as hash
    import seis.source.satsi as satsi

    mechanisms = hash.focal_mechanisms(catalog, inventory, model)
    stress, planes = satsi.stress_tensor(mechanisms)
    ```

    More in the [SATSI guide](../user-guide/satsi.qmd).
    """
    unused = () if choose_planes else tuple(SETTINGS)
    settings = check_settings(settings, SETTINGS, unused, "choose_planes False")
    params = {
        "fault_plane_probability": fault_plane_probability,
        "choose_planes": choose_planes,
        "n_bootstrap": n_bootstrap,
        "confidence_level": confidence_level,
        "seed": seed,
    }
    _check(**params, **settings)
    rows = _mechanisms(catalog)
    angles = _angles(rows, fault_plane_probability)
    stress = _satsi.stress_tensor(*angles, **params, **settings)
    planes = _planes(rows, stress.pop("planes"))
    number = stress["condition_number"]
    if number > MAX_CONDITION_NUMBER:
        _warn.warn(
            PoorFitWarning,
            f"condition_number {number:.3g}, above {MAX_CONDITION_NUMBER}: the "
            f"mechanisms are {_ALIKE}. Add events on other faults",
        )
    return stress, planes


def _shared_condition_numbers(angles, row, found, damping, params) -> np.ndarray:
    """For each group of ``found``, the ``condition_number`` of the mechanisms of
    all groups that it is connected with, which hold its stress together."""
    n, pairs = len(found.table), found.neighbors[: 0 if damping == 0 else None]
    links = coo_array((np.ones(len(pairs)), pairs.T), shape=(n, n))
    part = connected_components(links, directed=False)[1].astype(np.int64)
    params = params | {"n_bootstrap": 0}
    out = _satsi.stress_field(*angles, part[row], n, pairs[:0], None, **params)
    numbers = np.full(n, np.nan)
    numbers[out["stress"]["group"]] = out["stress"]["condition_number"]
    return numbers[part]


def stress_field(
    catalog,
    *,
    horizontal_spacing: float | None = None,
    depth_breaks: Sequence[float] | None = None,
    time_breaks: Sequence | None = None,
    groups: pd.Series | Mapping[str, Hashable] | None = None,
    neighbors: Iterable[tuple[Hashable, Hashable]] | None = None,
    damping: float | None = None,
    fault_plane_probability: float = 0.5,
    choose_planes: bool = False,
    n_bootstrap: int = 1000,
    confidence_level: float = 95.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    The stress tensors of many groups of focal mechanisms at once, such as the
    cells of a grid in space and time, those of neighbours drawn together.

    One inversion finds the stresses of all groups (Hardebeck & Michael,
    2006): it makes the misfit of the slips small, and with it the differences
    between neighbours, so that a group with few mechanisms is held by its
    neighbours. Give a grid (``horizontal_spacing``, ``depth_breaks``,
    ``time_breaks``, or some of them) or groups of your own (``groups``,
    ``neighbors``).

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog
        Events with focal mechanisms, as for `stress_tensor()`. In a grid, an
        event counts with its preferred origin, else its last.
    horizontal_spacing : float, optional
        The side (m) of the cells on the map, squares along north and east. By
        default the map is not divided.
    depth_breaks : sequence of float, optional
        The depths (m, increasing) that divide the events into layers. The
        first and the last layer are open: no event is left out.
    time_breaks : sequence of time, optional
        The times (increasing) that divide the events, as ``depth_breaks``.
        Cells before and after one are no neighbours: a change of the stress
        keeps its size. Leave them out for a stress known to be steady.
    groups : Series or dict, optional
        In place of a grid, a label for each event, by its ``event_id``.
        Labels can be anything a dict takes as a key.
    neighbors : iterable of pairs of labels, optional
        Which of the ``groups`` are neighbours; by default none are. In a grid,
        cells that share a side are. Cells and labels without mechanisms have
        no stress, but pass on that of their neighbours, so a label that is not
        in ``groups`` needs two.
    damping : float, optional
        How much the squared differences between neighbours count, beside the
        squared misfits (slips have length 1, and the difference is the
        Frobenius norm of that of the two tensors). 0 gives each group its own
        stress. By default the one of the ``trade_off`` that predicts best the
        slips of mechanisms left out.
    fault_plane_probability : float, default 0.5
        As in `stress_tensor()`.
    choose_planes : bool, default False
        As in `stress_tensor()`: an event's planes are judged by the stress of
        its group. The ``damping`` is chosen before.
    n_bootstrap : int, default 1000
        Bootstrap samples, from which the uncertainties come; 0 gives none
        (NaN). Mechanisms of a group that are all alike are drawn as one, and
        left out as one to choose the ``damping``: they share an error, which
        more of them do not make smaller.
    confidence_level : float, default 95.0
        The percentage of the samples that the uncertainties hold, above 1 and
        below 100.
    seed : int, default 0
        Seed of the bootstrap samples, and of the mechanisms left out in turn
        to choose the ``damping``. The order of the events and the ``seed`` can
        change the ``damping`` a little.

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
        mechanisms. ``attrs["damping"]`` is the damping taken (NaN without
        neighbours), ``attrs["confidence_level"]`` the level, and
        ``attrs["converged"]`` as in `stress_tensor()`, but
        false with ``choose_planes`` if no group has a stress.

        A group whose mechanisms, with those of all groups it is connected
        with, do not determine a stress has NaN. A ``PoorFitWarning`` names the
        groups where the ``condition_number`` of all these is above 2.8.
    planes : pandas.DataFrame
        One row per mechanism: that of `stress_tensor()`, with the ``group``.
    trade_off : pandas.DataFrame
        One row per ``damping`` tried, for the groups that have neighbours:
        the ``misfit`` (the root mean square of the slip, of length 1, that is
        not explained), the ``roughness`` (that of the differences between
        neighbours), and the ``prediction_misfit``, which is the ``misfit`` of
        mechanisms left out, a tenth at a time. ``is_chosen`` is true where it
        is smallest. A damping that is given is the only row; with 0, which
        ties no neighbours, the table is empty.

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
    ```

    More in the [SATSI guide](../user-guide/satsi.qmd#map), also on how far the
    uncertainties can be trusted.
    """
    params = {
        "fault_plane_probability": fault_plane_probability,
        "choose_planes": choose_planes,
        "n_bootstrap": n_bootstrap,
        "confidence_level": confidence_level,
        "seed": seed,
    }
    _check(**params)
    grid = (horizontal_spacing, depth_breaks, time_breaks)
    has_grid = any(x is not None for x in grid)
    if has_grid == (groups is not None) or (has_grid and neighbors is not None):
        raise ValueError(
            "give either a grid (horizontal_spacing, depth_breaks, time_breaks) or "
            "groups, with or without their neighbors"
        )
    tables = to_tables(catalog, read_picks=False)
    rows = _mechanisms(tables)
    events = rows["event_id"].to_numpy()
    if has_grid:
        found = cells(events, tables, *grid)
    else:
        found = labels(events, groups, neighbors)
    kept = found.row >= 0
    rows, row = rows[kept], found.row[kept]
    angles = _angles(rows, fault_plane_probability)
    try:
        out = _satsi.stress_field(
            *angles,
            row,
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
    used = stress.pop("group")
    names = found.table.iloc[used].reset_index(drop=True)
    if stress["phi"].isna().all():
        _warn.warn_events(
            PoorFitWarning,
            "whose mechanisms, with those of their neighbours, determine no stress, "
            "and none with one",
            names["group"],
            noun="group(s)",
        )
    shared = _shared_condition_numbers(angles, row, found, damping, params)[used]
    _warn.warn_events(
        PoorFitWarning,
        "need events on other faults, as their mechanisms, with those of their "
        f"neighbours, are {_ALIKE} (condition_number above {MAX_CONDITION_NUMBER})",
        names["group"][stress["phi"].notna() & (shared > MAX_CONDITION_NUMBER)],
        noun="group(s)",
    )
    stress = pd.concat([names, stress], axis=1)
    stress.attrs["damping"] = out["damping"]
    stress.attrs["confidence_level"] = confidence_level
    stress.attrs["converged"] = out["converged"]
    planes = _planes(rows, out["planes"])
    planes.insert(2, "group", found.table["group"].to_numpy()[row])
    trade_off = pd.DataFrame(out["trade_off"])
    trade_off["is_chosen"] = trade_off["damping"] == out["damping"]
    return stress, planes, trade_off
