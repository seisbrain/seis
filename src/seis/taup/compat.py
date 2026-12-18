"""
ObsPy's ``obspy.taup`` interface, computed by seis's TauP.

This module follows ObsPy's conventions, not seis's: depths in km,
distances in degrees, ray parameters in s/rad, purist distances in
radians, ObsPy's names (``source_depth_in_km``, ``phase_list``) and result
classes (`Arrivals`, a list of `Arrival`). Code written for ObsPy runs
unchanged with this import:

```python
from seis.taup.compat import TauPyModel

model = TauPyModel(model="iasp91")
arrivals = model.get_travel_times(source_depth_in_km=10.0, distance_in_degree=30.0)
```

Ray paths and pierce points (``get_ray_paths``, ``get_pierce_points`` and
their ``_geo`` forms) fill ``Arrival.path`` and ``Arrival.pierce`` with
ObsPy's structured arrays (``p`` s/rad, ``time`` s, ``dist`` radians,
``depth`` km, and ``lat``, ``lon`` degrees for the ``_geo`` forms, on a
sphere). The plots (``Arrivals.plot_times``, ``Arrivals.plot_rays``,
``Arrivals.plot``) are not ported and raise ``NotImplementedError``.
Phases the model cannot have are left out with a
`seis.taup.PhaseSkippedWarning` (ObsPy prints a line instead).
"""

from __future__ import annotations

import math
import os

import numpy as np

from seis.taup.core import _along, _model, _phase_list, _warn_skipped

#: ObsPy's default ``ray_param_tol`` of travel times (s), the only one.
RAY_PARAM_TOL = 0.1
#: ObsPy's default ``ray_param_tol`` of ray paths and pierce points (s), the
#: only one.
PATH_RAY_PARAM_TOL = 1e-6

_FIELDS = ("p", "time", "dist", "depth")
#: ObsPy's ``TimeDist``: the points of ``Arrival.path`` and
#: ``Arrival.pierce``.
TIME_DIST = np.dtype([(name, np.float64) for name in _FIELDS])
#: ObsPy's ``TimeDistGeo``: the points of the ``_geo`` methods.
TIME_DIST_GEO = np.dtype([*TIME_DIST.descr, ("lat", np.float64), ("lon", np.float64)])


class SeismicPhase:
    """
    The phase of an `Arrival`, as far as ObsPy's arrivals expose it: its
    ``name``.

    Parameters
    ----------
    name : str
        The phase name as given (e.g. ``"P"``).
    """

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"SeismicPhase({self.name!r})"

    def __str__(self) -> str:
        return self.name


class Arrival:
    """
    One arrival of a phase, as ObsPy's ``obspy.taup.helper_classes.Arrival``.

    Parameters
    ----------
    phase : SeismicPhase
        The phase (``phase.name`` is its name).
    distance : float
        Distance asked for (degrees).
    time : float
        Travel time (s).
    purist_dist : float
        Distance the ray travels (radians).
    ray_param : float
        Ray parameter (s/rad).
    ray_param_index : int
        The interval of the phase's sampled rays the arrival was found in.
    name : str
        Phase name.
    purist_name : str
        Phase name for the actual depths.
    source_depth : float
        Source depth (km).
    receiver_depth : float
        Receiver depth (km).
    takeoff_angle : float, optional
        Angle (degrees) at which the ray leaves the source, from the
        downward vertical (ObsPy computes it from the phase when not given;
        here it is required).
    incident_angle : float, optional
        Angle (degrees) at which the ray arrives at the receiver, from the
        vertical (0 from straight below); required as ``takeoff_angle``.
    """

    def __init__(
        self,
        phase,
        distance,
        time,
        purist_dist,
        ray_param,
        ray_param_index,
        name,
        purist_name,
        source_depth,
        receiver_depth,
        takeoff_angle=None,
        incident_angle=None,
    ):
        if np.isnan(time):
            raise ValueError("Time cannot be NaN")
        if ray_param_index < 0:
            raise ValueError(f"ray_param_index cannot be negative: {ray_param_index}")
        if takeoff_angle is None or incident_angle is None:
            raise NotImplementedError(
                "computing the angles of an Arrival from its phase is not ported; "
                "give takeoff_angle and incident_angle"
            )
        self.phase = phase
        self.distance = distance
        self.time = time
        self.purist_dist = purist_dist
        self.ray_param = ray_param
        self.ray_param_index = ray_param_index
        self.name = name
        self.purist_name = purist_name
        self.source_depth = source_depth
        self.receiver_depth = receiver_depth
        self.takeoff_angle = takeoff_angle
        self.incident_angle = incident_angle
        self.pierce = None
        self.path = None

    def __str__(self) -> str:
        return f"{self.phase.name} phase arrival at {self.time:.3f} seconds"

    def __repr__(self) -> str:
        return f"Arrival({self.name!r}, time={self.time!r})"

    @property
    def ray_param_sec_degree(self) -> float:
        """The ray parameter in seconds per degree."""
        return self.ray_param * math.pi / 180.0

    @property
    def purist_distance(self) -> float:
        """The purist distance in degrees."""
        return self.purist_dist * 180.0 / math.pi


class Arrivals(list):
    """
    The arrivals of a `TauPyModel` call: a list of `Arrival`, by time.

    Parameters
    ----------
    arrivals : iterable of Arrival
        The arrivals.
    model : object
        The model they were computed in.
    """

    def __init__(self, arrivals, model):
        super().__init__()
        self.model = model
        self.extend(arrivals)

    def __add__(self, other):
        if isinstance(other, Arrival):
            other = Arrivals([other], model=self.model)
        if not isinstance(other, Arrivals):
            raise TypeError
        return self.__class__(super().__add__(other), model=self.model)

    def __iadd__(self, other):
        if isinstance(other, Arrival):
            other = Arrivals([other], model=self.model)
        if not isinstance(other, Arrivals):
            raise TypeError
        self.extend(other)
        return self

    def __mul__(self, num):
        if not isinstance(num, int):
            raise TypeError("Integer expected")
        arr = self.copy()
        for _ in range(num - 1):
            arr += self.copy()
        return arr

    def __imul__(self, num):
        if not isinstance(num, int):
            raise TypeError("Integer expected")
        arr = self.copy()
        for _ in range(num - 1):
            self += arr
        return self

    def __setitem__(self, index, arrival):
        if (
            isinstance(index, slice) and all(isinstance(x, Arrival) for x in arrival)
        ) or isinstance(arrival, Arrival):
            super().__setitem__(index, arrival)
        else:
            raise TypeError("Only Arrival objects can be assigned.")

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self.__class__(super().__getitem__(index), model=self.model)
        return super().__getitem__(index)

    def __str__(self) -> str:
        lines = "\n\t".join(str(a) for a in self)
        return f"{len(self)} arrivals\n\t{lines}"

    def __repr__(self) -> str:
        return "[" + ", ".join(repr(a) for a in self) + "]"

    def append(self, arrival):
        """
        Append one `Arrival`.

        Parameters
        ----------
        arrival : Arrival
            The arrival.

        Raises
        ------
        TypeError
            For anything but an `Arrival`, as ObsPy.
        """
        if not isinstance(arrival, Arrival):
            raise TypeError("Append only supports a single Arrival object as argument.")
        super().append(arrival)

    def copy(self) -> Arrivals:
        """A shallow copy, of the same model."""
        return self.__class__(super().copy(), model=self.model)

    def plot_times(self, *args, **kwargs):
        """
        Not ported yet: raises ``NotImplementedError``.

        Parameters
        ----------
        *args, **kwargs
            ObsPy's arguments, not used.

        Raises
        ------
        NotImplementedError
            Always.
        """
        _not_ported("plots")

    def plot_rays(self, *args, **kwargs):
        """
        Not ported yet: raises ``NotImplementedError``.

        Parameters
        ----------
        *args, **kwargs
            ObsPy's arguments, not used.

        Raises
        ------
        NotImplementedError
            Always.
        """
        _not_ported("plots")

    def plot(self, *args, **kwargs):
        """
        Not ported yet: raises ``NotImplementedError``.

        Parameters
        ----------
        *args, **kwargs
            ObsPy's arguments, not used.

        Raises
        ------
        NotImplementedError
            Always.
        """
        _not_ported("plots")


def _central_angle(lat1, lon1, lat2, lon2) -> float:
    """The great-circle angle (degrees) between two points of a sphere
    (Vincenty's formula, accurate at every distance)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.hypot(
        math.cos(p2) * math.sin(dl),
        math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl),
    )
    x = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(y, x))


def _azimuth(lat1, lon1, lat2, lon2) -> float:
    """The azimuth (degrees clockwise from north, in (-180, 180]) of the
    great circle from point 1 to point 2 of a sphere, at point 1."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    return math.degrees(
        math.atan2(
            math.sin(dl) * math.cos(p2),
            math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl),
        )
    )


def _not_ported(what: str):
    raise NotImplementedError(
        f"{what} are not ported to seis yet; use obspy.taup for them"
    )


def _arrivals(out, distance, source, receiver) -> list[Arrival]:
    """The `Arrival` of each row of the binding's ``travel_times_taup`` or
    ``paths_taup``."""
    phase = out["phase"].to_pylist()
    purist = out["purist_name"].to_pylist()
    index = out["ray_param_index"].tolist()
    columns = [
        np.asarray(out[k]).tolist()
        for k in (
            "time",
            "purist_distance",
            "ray_parameter",
            "takeoff_angle",
            "incidence_angle",
        )
    ]
    return [
        Arrival(
            SeismicPhase(name),
            distance,
            t,
            pd_,
            p,
            k,
            name,
            pn,
            source,
            receiver,
            to,
            inc,
        )
        for name, pn, k, t, pd_, p, to, inc in zip(
            phase, purist, index, *columns, strict=True
        )
    ]


def _resampled(path, sign: float, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """
    ``path`` (`TIME_DIST`) with points added every 200 km at least along
    each segment (at its mean radius), ``p``, ``time`` and ``depth``
    interpolated linearly in distance (``add_geo_to_arrivals`` with
    ``resample=True``), and the signed angles (radians) of all its points.
    """
    radii = radius - path["depth"]
    rmean = np.sqrt(radii[1:] * radii[:-1])
    extra = np.floor(rmean * np.diff(path["dist"]) / 200.0).astype(int)
    rows, angles = [], []
    for i, point in enumerate(path):
        rows.append(tuple(point))
        dist = math.degrees(sign * point["dist"])
        angles.append(dist)
        if i == len(path) - 1 or extra[i] <= 0:
            continue
        nxt = path[i + 1]
        dist_next = math.degrees(sign * nxt["dist"])
        new = np.linspace(dist, dist_next, extra[i] + 2)[1:-1]
        xs, order = [dist, dist_next], slice(None)
        if dist_next < dist:
            xs, order = xs[::-1], slice(None, None, -1)
        interp = {
            name: np.interp(new, xs, [point[name], nxt[name]][order])
            for name in ("p", "time", "depth")
        }
        for j, d in enumerate(new):
            rows.append(
                (
                    interp["p"][j],
                    interp["time"][j],
                    math.radians(abs(d)),
                    interp["depth"][j],
                )
            )
            angles.append(d)
    return np.array(rows, dtype=TIME_DIST), np.radians(np.array(angles))


class TauPyModel:
    """
    A model for travel times, as ObsPy's ``obspy.taup.TauPyModel``.

    Parameters
    ----------
    model : str, default "iasp91"
        A bundled model (``iasp91``, ``ak135``, ``prem``) or the path of a
        TauP ``.nd`` or ``.tvel`` file (ObsPy's built ``.npz`` models are
        not read: give the file they were built from).
    verbose : bool, default False
        Not used (as in ObsPy's travel times).
    planet_flattening : float, default 0.0
        Must be 0, a spherical planet (distances of the ``_geo`` methods
        on a sphere).
    cache : object, optional
        Not used: models keep their own cache of depth corrections.
    """

    def __init__(
        self, model="iasp91", verbose=False, planet_flattening=0.0, cache=None
    ):
        if planet_flattening != 0.0:
            raise NotImplementedError(
                "planet_flattening other than 0 is not supported; compute the "
                "distance yourself and call get_travel_times"
            )
        if isinstance(model, str | os.PathLike) and os.fspath(model).endswith(".npz"):
            raise ValueError(
                "ObsPy's built .npz models are not read; give the .nd or .tvel "
                "file it was built from"
            )
        self.verbose = verbose
        self.planet_flattening = planet_flattening
        self.model = _model(model)

    def get_travel_times(
        self,
        source_depth_in_km,
        distance_in_degree=None,
        phase_list=("ttall",),
        receiver_depth_in_km=0.0,
        ray_param_tol=RAY_PARAM_TOL,
    ) -> Arrivals:
        """
        Return the travel times of every given phase.

        Parameters
        ----------
        source_depth_in_km : float
            Source depth (km).
        distance_in_degree : float
            Epicentral distance (degrees).
        phase_list : sequence of str, default ("ttall",)
            Phase names or groups (``ttall``, ``ttp``, ...).
        receiver_depth_in_km : float, default 0.0
            Receiver depth (km).
        ray_param_tol : float, default 0.1
            Absolute tolerance (s) of the ray parameter search; only
            ObsPy's default is supported.

        Returns
        -------
        Arrivals
            The arrivals, by time.
        """
        if ray_param_tol != RAY_PARAM_TOL:
            raise NotImplementedError(
                f"ray_param_tol other than {RAY_PARAM_TOL} is not supported"
            )
        if distance_in_degree is None:
            raise ValueError("distance_in_degree is required")
        if isinstance(phase_list, list | tuple) and not phase_list:
            return Arrivals([], self.model)
        names = _phase_list(phase_list)
        source, receiver = float(source_depth_in_km), float(receiver_depth_in_km)
        distance = float(distance_in_degree)
        out = self.model.travel_times_taup(source, distance, receiver, names)
        _warn_skipped(out["skipped"])
        return Arrivals(_arrivals(out, distance, source, receiver), self.model)

    def _paths(
        self, source, distance, phase_list, receiver, add_depth, ray_param_tol
    ) -> Arrivals:
        """The arrivals with their ``path`` (``add_depth`` None) or
        ``pierce`` points."""
        if ray_param_tol != PATH_RAY_PARAM_TOL:
            raise NotImplementedError(
                f"ray_param_tol other than {PATH_RAY_PARAM_TOL} is not supported"
            )
        if distance is None:
            raise ValueError("distance_in_degree is required")
        if isinstance(phase_list, list | tuple) and not phase_list:
            return Arrivals([], self.model)
        names = _phase_list(phase_list)
        source, receiver = float(source), float(receiver)
        distance = float(distance)
        extra = None if add_depth is None else [float(d) for d in add_depth]
        out = self.model.paths_taup(source, distance, receiver, names, extra)
        _warn_skipped(out["skipped"])
        arrivals = _arrivals(out, distance, source, receiver)
        points = np.empty(len(out["points"]["p"]), dtype=TIME_DIST)
        for name in _FIELDS:
            points[name] = out["points"][name]
        starts = out["starts"]
        attr = "path" if add_depth is None else "pierce"
        for i, a in enumerate(arrivals):
            setattr(a, attr, points[starts[i] : starts[i + 1]].copy())
        return Arrivals(arrivals, self.model)

    def _geo(self, arrivals, attr, points, resample) -> Arrivals:
        """``arrivals`` with the latitude and longitude of their ``attr``
        points on the great circle between ``points`` (source latitude and
        longitude, receiver latitude and longitude), as ObsPy's
        ``add_geo_to_arrivals``."""
        azimuth = _azimuth(*points)
        radius = self.model.radius / 1000.0
        for a in arrivals:
            sign = 1.0
            a.azimuth = azimuth
            if a.purist_distance % 360.0 > 180.0:
                sign, a.azimuth = -1.0, (azimuth + 180.0) % 360.0
            path = getattr(a, attr)
            if resample and attr == "path":
                path, angle = _resampled(path, sign, radius)
            else:
                angle = sign * path["dist"]
            lat, lon = _along(*(np.full(len(path), x) for x in points), angle)
            geo = np.empty(len(path), dtype=TIME_DIST_GEO)
            for name in _FIELDS:
                geo[name] = path[name]
            geo["lat"], geo["lon"] = lat, lon
            setattr(a, attr, geo)
        return arrivals

    def get_travel_times_geo(
        self,
        source_depth_in_km,
        source_latitude_in_deg,
        source_longitude_in_deg,
        receiver_latitude_in_deg,
        receiver_longitude_in_deg,
        phase_list=("ttall",),
        ray_param_tol=RAY_PARAM_TOL,
    ) -> Arrivals:
        """
        Return the travel times of every given phase between two points.

        Parameters
        ----------
        source_depth_in_km : float
            Source depth (km).
        source_latitude_in_deg, source_longitude_in_deg : float
            Source position (degrees).
        receiver_latitude_in_deg, receiver_longitude_in_deg : float
            Receiver position (degrees), at the surface.
        phase_list : sequence of str, default ("ttall",)
            Phase names or groups.
        ray_param_tol : float, default 0.1
            As for `get_travel_times()`.

        Returns
        -------
        Arrivals
            The arrivals, by time.
        """
        distance = _central_angle(
            float(source_latitude_in_deg),
            float(source_longitude_in_deg),
            float(receiver_latitude_in_deg),
            float(receiver_longitude_in_deg),
        )
        return self.get_travel_times(
            source_depth_in_km, distance, phase_list, ray_param_tol=ray_param_tol
        )

    def get_pierce_points(
        self,
        source_depth_in_km,
        distance_in_degree,
        phase_list=("ttall",),
        receiver_depth_in_km=0.0,
        add_depth=(),
        ray_param_tol=PATH_RAY_PARAM_TOL,
    ) -> Arrivals:
        """
        Return the pierce points of every given phase.

        Parameters
        ----------
        source_depth_in_km : float
            Source depth (km).
        distance_in_degree : float
            Epicentral distance (degrees).
        phase_list : sequence of str, default ("ttall",)
            Phase names or groups.
        receiver_depth_in_km : float, default 0.0
            Receiver depth (km).
        add_depth : sequence of float, default ()
            More depths (km) to give pierce points at.
        ray_param_tol : float, default 1e-6
            Absolute tolerance (s) of the ray parameter search; only
            ObsPy's default is supported.

        Returns
        -------
        Arrivals
            The arrivals, by time, each with its pierce points in
            ``pierce`` (``TIME_DIST``: ``p`` s/rad, ``time`` s, ``dist``
            radians, ``depth`` km).
        """
        return self._paths(
            source_depth_in_km,
            distance_in_degree,
            phase_list,
            receiver_depth_in_km,
            add_depth,
            ray_param_tol,
        )

    def get_ray_paths(
        self,
        source_depth_in_km,
        distance_in_degree=None,
        phase_list=("ttall",),
        receiver_depth_in_km=0.0,
        ray_param_tol=PATH_RAY_PARAM_TOL,
    ) -> Arrivals:
        """
        Return the ray paths of every given phase.

        Parameters
        ----------
        source_depth_in_km : float
            Source depth (km).
        distance_in_degree : float
            Epicentral distance (degrees).
        phase_list : sequence of str, default ("ttall",)
            Phase names or groups.
        receiver_depth_in_km : float, default 0.0
            Receiver depth (km).
        ray_param_tol : float, default 1e-6
            As for `get_pierce_points()`.

        Returns
        -------
        Arrivals
            The arrivals, by time, each with its ray path in ``path``
            (``TIME_DIST``).
        """
        return self._paths(
            source_depth_in_km,
            distance_in_degree,
            phase_list,
            receiver_depth_in_km,
            None,
            ray_param_tol,
        )

    def get_pierce_points_geo(
        self,
        source_depth_in_km,
        source_latitude_in_deg,
        source_longitude_in_deg,
        receiver_latitude_in_deg,
        receiver_longitude_in_deg,
        phase_list=("ttall",),
        resample=False,
        add_depth=(),
        ray_param_tol=PATH_RAY_PARAM_TOL,
    ) -> Arrivals:
        """
        Return the pierce points of every given phase between two points.

        Parameters
        ----------
        source_depth_in_km : float
            Source depth (km).
        source_latitude_in_deg, source_longitude_in_deg : float
            Source position (degrees).
        receiver_latitude_in_deg, receiver_longitude_in_deg : float
            Receiver position (degrees), at the surface.
        phase_list : sequence of str, default ("ttall",)
            Phase names or groups.
        resample : bool, default False
            Not used for pierce points (as in ObsPy).
        add_depth : sequence of float, default ()
            As for `get_pierce_points()`.
        ray_param_tol : float, default 1e-6
            As for `get_pierce_points()`.

        Returns
        -------
        Arrivals
            The arrivals, by time, each with its pierce points in
            ``pierce`` (``TIME_DIST_GEO``: ``TIME_DIST`` with ``lat`` and
            ``lon``, degrees, on a sphere) and the azimuth its ray leaves
            the source at in ``azimuth`` (degrees).
        """
        points = tuple(
            float(x)
            for x in (
                source_latitude_in_deg,
                source_longitude_in_deg,
                receiver_latitude_in_deg,
                receiver_longitude_in_deg,
            )
        )
        arrivals = self.get_pierce_points(
            source_depth_in_km,
            _central_angle(*points),
            phase_list,
            add_depth=add_depth,
            ray_param_tol=ray_param_tol,
        )
        return self._geo(arrivals, "pierce", points, resample)

    def get_ray_paths_geo(
        self,
        source_depth_in_km,
        source_latitude_in_deg,
        source_longitude_in_deg,
        receiver_latitude_in_deg,
        receiver_longitude_in_deg,
        phase_list=("ttall",),
        resample=False,
        ray_param_tol=PATH_RAY_PARAM_TOL,
    ) -> Arrivals:
        """
        Return the ray paths of every given phase between two points.

        Parameters
        ----------
        source_depth_in_km : float
            Source depth (km).
        source_latitude_in_deg, source_longitude_in_deg : float
            Source position (degrees).
        receiver_latitude_in_deg, receiver_longitude_in_deg : float
            Receiver position (degrees), at the surface.
        phase_list : sequence of str, default ("ttall",)
            Phase names or groups.
        resample : bool, default False
            Add points every 200 km at least along each segment of a path
            (for plots of long diffracted legs), ``p``, ``time``, ``depth``
            and ``dist`` interpolated linearly.
        ray_param_tol : float, default 1e-6
            As for `get_pierce_points()`.

        Returns
        -------
        Arrivals
            The arrivals, by time, each with its ray path in ``path``
            (``TIME_DIST_GEO``: ``TIME_DIST`` with ``lat`` and ``lon``,
            degrees, on a sphere) and the azimuth its ray leaves the source
            at in ``azimuth`` (degrees).
        """
        points = tuple(
            float(x)
            for x in (
                source_latitude_in_deg,
                source_longitude_in_deg,
                receiver_latitude_in_deg,
                receiver_longitude_in_deg,
            )
        )
        arrivals = self.get_ray_paths(
            source_depth_in_km,
            _central_angle(*points),
            phase_list,
            ray_param_tol=ray_param_tol,
        )
        return self._geo(arrivals, "path", points, resample)


__all__ = ["Arrival", "Arrivals", "SeismicPhase", "TauPyModel"]
