"""
Inventories.

An `Inventory` is the text of a StationXML file, parsed in Rust, and the
networks, stations and channels of it that are kept. Its contents are tables,
its responses are evaluated from the text, and `Inventory.write()` writes
everything the text has. ObsPy is imported for `Inventory.to_obspy()` and
`Inventory.from_obspy()`, and for files seis's reader leaves to it.
"""

from __future__ import annotations

import cmath
import copy
import fnmatch
import io
import os
import warnings
from collections.abc import Iterable
from typing import Any, NoReturn

import numpy as np
import pandas as pd

from seis._optional import import_obspy
from seis._seis import response as _rs
from seis.citations import cite
from seis.core._keys import is_inventory, keys
from seis.core.stations import CHANNEL_COLUMNS, _bounds, split_positions
from seis.core.times import MAX_SECONDS, _scalar_ns
from seis.inventory import _diagnostics
from seis.io import stationxml
from seis.io._obspy import require
from seis.io._source import open_source, write_bytes

__all__ = ["Inventory", "Response", "inventories", "read_inventory"]

_KINDS = ("networks", "stations", "channels")
_POSITION = ["latitude", "longitude", "elevation", "depth"]
_STATION_COLUMNS = [
    *("network", "station", "site", "latitude", "longitude", "elevation"),
    *("start_date", "end_date"),
]
#: Dates are compared in whole microseconds since 1970, as ObsPy compares
#: them, which hold any year; open ones are these.
_OPEN = {"start_date": np.iinfo(np.int64).min, "end_date": np.iinfo(np.int64).max}

#: The codes that name a row of each kind.
_CODES = {
    "networks": ["network"],
    "stations": ["network", "station"],
    "channels": ["network", "station", "location", "channel"],
}

#: What ObsPy's inventories have and seis's do not, for an error that helps.
_OBSPY_NAMES = frozenset(
    {"networks", "get_contents", "plot", "plot_response", "extend", "remove", "copy"}
)
_INSTEAD = (
    ": its tables are inventory.stations and inventory.channels, and "
    "inventory.to_obspy() gives ObsPy's object"
)

#: The columns of `Response.stages`: text, numbers, and arrays with the type of
#: their values.
_STAGE_TEXT = [
    *("kind", "transfer_function", "symmetry", "input_units", "output_units"),
]
_STAGE_NUMBERS = [
    *("gain", "gain_frequency", "input_sampling_rate"),
    *("decimation_factor", "decimation_offset"),
    *("decimation_delay", "decimation_correction"),
    *("normalization_factor", "normalization_frequency"),
]
_STAGE_ARRAYS = {
    "zeros": np.complex128,
    "poles": np.complex128,
    "coefficients": np.float64,
    "denominators": np.float64,
    "list_frequency": np.float64,
    "list_amplitude": np.float64,
    "list_phase": np.float64,
}


class _Immutable:
    """Objects whose attributes are set once, by `_set()`."""

    __slots__ = ()

    def _set(self, **values) -> None:
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: object) -> NoReturn:
        raise AttributeError(
            f"{type(self).__name__} objects are immutable: cannot set {name!r}"
        )

    def __delattr__(self, name: str) -> NoReturn:
        raise AttributeError(
            f"{type(self).__name__} objects are immutable: cannot delete {name!r}"
        )

    def __copy__(self):
        return self

    def __deepcopy__(self, memo: dict):
        return self


class _Contents(_Immutable):
    """A parsed file and its tables, shared by every selection of it."""

    __slots__ = ("doc", "epochs", "frames")

    def __init__(self, doc):
        frames = stationxml.document_frames(doc)
        epochs = {
            kind: tuple(
                np.array(
                    [always if t is None else _microseconds(t.ns) for t in frame[name]],
                    dtype=np.int64,
                )
                for name, always in _OPEN.items()
            )
            for kind, frame in frames.items()
        }
        self._set(doc=doc, frames=frames, epochs=epochs)


class Response(_Immutable):
    """
    The instrument response of a channel, as its file gives it.

    Immutable. Made by `Inventory.get_response()`.
    """

    __slots__ = ("_inventory", "_parts")

    _inventory: Inventory
    _parts: dict[str, Any]

    def __init__(self, *_args, **_kwargs):
        raise TypeError("a Response is made by Inventory.get_response()")

    @classmethod
    def _of(cls, inventory: Inventory) -> Response:
        """The response of an inventory of one channel that has one."""
        self = object.__new__(cls)
        parts = inventory._contents.doc.response(int(inventory._kept[2][0]))
        self._set(_inventory=inventory, _parts=parts)
        return self

    def __reduce__(self):
        return Response._of, (self._inventory,)

    def __repr__(self) -> str:
        return f"<Response of {self.seed_id}: {len(self._parts['stages'])} stages>"

    @property
    def seed_id(self) -> str:
        """The channel's ``network.station.location.channel``."""
        contents, kept = self._inventory._contents, self._inventory._kept
        row = contents.frames["channels"].iloc[kept[2][0]]
        return ".".join(row[_CODES["channels"]])

    @property
    def sensitivity(self) -> float | None:
        """The overall sensitivity the file gives: `output_units` per unit of
        `input_units`, at `sensitivity_frequency`; None without one."""
        return self._parts["sensitivity"]

    @property
    def sensitivity_frequency(self) -> float | None:
        """The frequency of `sensitivity` (Hz); None if the file has none."""
        return self._parts["sensitivity_frequency"]

    @property
    def input_units(self) -> str | None:
        """The units the first stage takes, as the file names them
        (``"M/S"``); None if it does not."""
        return self._parts["input_units"]

    @property
    def output_units(self) -> str | None:
        """The units the last stage gives, as the file names them
        (``"COUNTS"``); None if it does not."""
        return self._parts["output_units"]

    @property
    def stages(self) -> pd.DataFrame:
        """
        The stages, one row each by their numbers, as the file gives them.

        - ``kind``: ``"poles_zeros"``, ``"coefficients"``, ``"fir"``,
          ``"response_list"``, ``"polynomial"`` or ``"gain"`` (a gain alone);
        - ``transfer_function`` of poles and zeros and of coefficients, in the
          words of StationXML (``"LAPLACE (RADIANS/SECOND)"``), and
          ``symmetry`` of FIR filters (``"NONE"``, ``"ODD"``, ``"EVEN"``);
        - ``input_units`` and ``output_units``;
        - ``gain`` at ``gain_frequency`` (Hz);
        - ``input_sampling_rate`` (Hz), ``decimation_factor``,
          ``decimation_offset`` (samples), ``decimation_delay`` and
          ``decimation_correction`` (s);
        - ``normalization_factor`` at ``normalization_frequency`` (in the
          units of the transfer function) of poles and zeros;
        - arrays: ``zeros``, ``poles``, ``coefficients`` (numerators of
          coefficients, FIR and polynomial stages), ``denominators``, and
          ``list_frequency`` (Hz), ``list_amplitude`` and ``list_phase``
          (degrees) of response lists.

        What a stage does not have is NaN, and an empty array.
        """
        stages = self._parts["stages"]
        table = pd.DataFrame(index=pd.Index([s["stage"] for s in stages], name="stage"))
        for name in _STAGE_TEXT:
            table[name] = np.array([s.get(name) for s in stages], dtype=object)
            table[name] = table[name].astype("str")
        for name in _STAGE_NUMBERS:
            table[name] = np.array([s.get(name) for s in stages], dtype=np.float64)
        for name, dtype in _STAGE_ARRAYS.items():
            empty = np.empty(0, dtype=dtype)
            parts = [s.get(name, empty).copy() for s in stages]
            table[name] = pd.Series(parts, index=table.index, dtype=object)
        return table

    @cite("beyreuther2010", "megies2011", "krischer2015")
    def spectrum(
        self,
        frequencies,
        *,
        output: str = "VEL",
        start_stage: int | None = None,
        end_stage: int | None = None,
    ) -> np.ndarray:
        """
        The complex response at given frequencies.

        Parameters
        ----------
        frequencies : array_like
            The frequencies (Hz), one-dimensional.
        output : str, default "VEL"
            The ground motion: ``"DISP"`` (m), ``"VEL"`` (m/s), ``"ACC"``
            (m/s²) or ``"DEF"`` (the units the first stage used takes).
        start_stage, end_stage : int, optional
            The numbers of the first and of the last stage used (by default
            all are).

        Returns
        -------
        numpy.ndarray
            The complex128 response: output units (counts) per unit of
            ``output``.

        Raises
        ------
        ValueError
            If ``frequencies`` is not one-dimensional, ``output`` is unknown
            or the response cannot be evaluated; for an ``output`` other than
            ``"DEF"`` if the input units are not a ground motion (pressure,
            temperature, volts) or not known.

        Warns
        -----
        ResponseWarning
            If a response list is extrapolated, a polynomial has an offset, or
            `sensitivity` differs from that of the stages by more than 5
            percent.
        """
        freqs = np.ascontiguousarray(frequencies, dtype=np.float64)
        if freqs.ndim != 1:
            raise ValueError("frequencies: must be one-dimensional")
        doc, rows = self._inventory._contents.doc, self._inventory._kept[2]
        stages = {"start_stage": start_stage, "end_stage": end_stage}
        res = _rs.response_spectra(
            doc.response_columns(rows, **stages),
            freqs,
            output=output,
            names=[self.seed_id],
            **stages,
        )
        if output.upper() != "DEF" and not res["ground_motion"][0]:
            raise ValueError(
                f"{self.seed_id}: no response to {output}: the first stage used does "
                "not take ground motion; use output='DEF' for its own input units"
            )
        _diagnostics.warn_diagnostics(res, [self.seed_id], False, stacklevel=2)
        return res["spectra"][0]


class Inventory(_Immutable):
    """
    Networks, stations and channels with their instrument responses.

    Immutable: `select()` gives a new inventory, which shares the text of the
    file. Made by `read_inventory()`, `from_table()` and `from_obspy()`.
    Location and association programs take it as their ``stations``.

    An inventory without stations is false. Two are equal if `write()` writes
    the same file for them.
    """

    __slots__ = ("_contents", "_kept", "_until")

    _contents: _Contents
    _kept: tuple[np.ndarray, ...]
    _until: dict[str, np.ndarray]  # (of the kinds asked for, see `_ends()`)

    def __init__(self, *_args, **_kwargs):
        raise TypeError(
            "an Inventory is made by read_inventory(), Inventory.from_table() or "
            "Inventory.from_obspy()"
        )

    @classmethod
    def _of(cls, contents: _Contents, kept: tuple | None = None) -> Inventory:
        """The networks, stations and channels ``kept`` (rows; by default all)
        of a parsed file."""
        if kept is None:
            kept = tuple(np.arange(len(contents.frames[kind])) for kind in _KINDS)
        self = object.__new__(cls)
        self._set(_contents=contents, _kept=kept, _until={})
        return self

    def __getattr__(self, name: str) -> NoReturn:
        if name in _OBSPY_NAMES:
            raise AttributeError(f"an Inventory has no {name!r}{_INSTEAD}")
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def __getitem__(self, key) -> NoReturn:
        # (a loop over the inventory arrives here too)
        raise TypeError(f"an Inventory is neither a list nor a mapping{_INSTEAD}")

    def __bool__(self) -> bool:
        return len(self._kept[1]) > 0

    def __eq__(self, other) -> bool:
        if not isinstance(other, Inventory):
            return NotImplemented
        return self is other or self._text() == other._text()

    def __hash__(self) -> int:
        return hash(self._text())

    @classmethod
    def from_table(cls, stations: pd.DataFrame) -> Inventory:
        """
        An inventory of a station or channel table, without responses.

        Parameters
        ----------
        stations : pandas.DataFrame
            A table as `seis.core.channel_table()` takes it (elevations and
            depths in m), also with the columns ``azimuth`` and ``dip``
            (degrees), ``sampling_rate`` (Hz) and ``site`` of `channels` and
            `stations`; others are left out. A station has the position and the
            site of its first row; its rows without a channel, and the epochs
            in them, are left out if it has channels.

        Returns
        -------
        Inventory
            The inventory.

        Raises
        ------
        TypeError
            If ``stations`` is not a DataFrame.
        ValueError
            For a value StationXML does not allow (see
            `seis.io.write_stations()`).
        """
        if not isinstance(stations, pd.DataFrame):
            raise TypeError(
                f"stations: must be a DataFrame, got {type(stations).__name__}"
            )
        return _parsed(stationxml._document(stations))

    @classmethod
    def from_obspy(cls, inventory) -> Inventory:
        """
        The inventory of an ObsPy inventory.

        It has what ObsPy's StationXML writer writes of it, and the gains and
        decimations of polynomial stages, which that writer leaves out.

        Parameters
        ----------
        inventory : obspy.Inventory or Network
            The ObsPy inventory or network, not changed.

        Returns
        -------
        Inventory
            The inventory.
        """
        return _parsed(_obspy_text(inventory))

    def to_obspy(self):
        """
        A new, ordinary ``obspy.Inventory`` with everything ObsPy reads of
        the file.

        Returns
        -------
        obspy.Inventory
            The ObsPy inventory.
        """
        text = io.BytesIO(self._text())
        return import_obspy().read_inventory(text, format="STATIONXML")

    def write(self, path) -> None:
        """
        Write the inventory as StationXML.

        The file has everything the file that was read has for the networks,
        stations and channels of the inventory.

        Parameters
        ----------
        path : str, os.PathLike or file object
            A path, written atomically and compressed by a ``.gz``, ``.bz2``,
            ``.xz`` or ``.zst`` suffix, or a binary file object.
        """
        write_bytes(path, self._text())

    def _text(self) -> bytes:
        return self._contents.doc.write(*self._kept)

    def __reduce__(self):
        return _parsed, (self._text(),)

    def __repr__(self) -> str:
        counts = [
            f"{len(kept)} {kind if len(kept) != 1 else kind[:-1]}"
            for kind, kept in zip(_KINDS, self._kept, strict=True)
        ]
        return f"<Inventory: {', '.join(counts)}>"

    # -- tables ------------------------------------------------------------

    def _table(self, kind: str, columns: list[str]) -> pd.DataFrame:
        rows = self._kept[_KINDS.index(kind)]
        table = self._contents.frames[kind].iloc[rows][columns].reset_index(drop=True)
        for name in ("start_date", "end_date"):
            ns = _bounds(table[name])[0]
            table[name] = ns.view("datetime64[ns]")
        return table

    @property
    def stations(self) -> pd.DataFrame:
        """
        The stations, one row per station epoch: ``network``, ``station``,
        ``site`` (the name of the site), ``latitude``, ``longitude``,
        ``elevation`` (m), ``start_date`` and ``end_date`` (``datetime64[ns]``,
        NaT where open or outside its range). A new table: changing it does not
        change the inventory.
        """
        return self._table("stations", _STATION_COLUMNS)

    @property
    def channels(self) -> pd.DataFrame:
        """
        The channels, one row per channel epoch: the columns of
        `seis.core.channel_table()`, ``azimuth`` (degrees clockwise from
        north), ``dip`` (degrees down from horizontal), ``sampling_rate`` (Hz)
        and ``has_response``. A new table, as `stations`.
        """
        more = ["azimuth", "dip", "sampling_rate", "has_response"]
        return self._table("channels", [*CHANNEL_COLUMNS, *more])

    def _channel_table(self) -> pd.DataFrame:
        """`seis.core.channel_table()` of the inventory."""
        return stationxml.document_table(self._contents.frames, self._kept)

    # -- selecting -----------------------------------------------------------

    def select(
        self,
        *,
        network: str | None = None,
        station: str | None = None,
        location: str | None = None,
        channel: str | None = None,
        time=None,
        starttime=None,
        endtime=None,
        sampling_rate: float | None = None,
        minlatitude: float | None = None,
        maxlatitude: float | None = None,
        minlongitude: float | None = None,
        maxlongitude: float | None = None,
    ) -> Inventory:
        """
        The inventory of the channels that match every condition given.

        Stations and networks left without channels or stations are left out,
        those that had none are kept if they match themselves.

        Parameters
        ----------
        network, station, location, channel : str, optional
            Codes or patterns (``*``, ``?``, ``[]``), in any case.
        time : time, optional
            Epochs of networks, stations and channels that contain this time
            (``datetime64``, ``UTCDateTime`` or text, in UTC): from their
            start up to their end, and at the end too where no other epoch of
            the same codes contains it.
        starttime : time, optional
            Epochs that end at or after this time.
        endtime : time, optional
            Epochs that start at or before this time.
        sampling_rate : float, optional
            The sampling rate (Hz), within 0.001 percent.
        minlatitude, maxlatitude : float, optional
            Limits of station and channel latitudes (degrees).
        minlongitude, maxlongitude : float, optional
            Limits of station and channel longitudes (degrees); a maximum
            below the minimum is beyond the date line. One given alone has the
            date line as the other: ``minlongitude`` reaches to 180,
            ``maxlongitude`` from -180.

        Returns
        -------
        Inventory
            A new inventory, with no channels if none match.

        Raises
        ------
        ValueError
            For a time, latitude or longitude that is not one.
        """
        times = {"time": time, "starttime": starttime, "endtime": endtime}
        us = {
            name: _microseconds(_time_ns(value, name))
            for name, value in times.items()
            if value is not None
        }
        kept = self._open(us["time"]) if "time" in us else self._kept
        area = _area(minlatitude, maxlatitude, minlongitude, maxlongitude)
        patterns = {
            "networks": {"network": network},
            "stations": {"station": station},
            "channels": {"location": location, "channel": channel},
        }

        def matches(kind: str) -> np.ndarray:
            """The rows of ``kind`` in the inventory that match themselves."""
            frame = self._contents.frames[kind]
            keep = np.zeros(len(frame), dtype=bool)
            keep[kept[_KINDS.index(kind)]] = True
            for name, pattern in patterns[kind].items():
                if pattern is not None:
                    keep &= _matching(frame[name], pattern, name)
            start, end = self._contents.epochs[kind]
            if "endtime" in us:
                keep &= start <= us["endtime"]
            if "starttime" in us:
                keep &= end >= us["starttime"]
            if kind != "networks" and area is not None:
                keep &= area(frame)
            return keep

        frames = self._contents.frames
        networks, stations, channels = (matches(kind) for kind in _KINDS)
        if sampling_rate is not None:
            rates = frames["channels"]["sampling_rate"].to_numpy()
            channels &= np.isclose(float(sampling_rate), rates, rtol=1e-5, atol=1e-8)
        network_row = frames["stations"]["network_row"].to_numpy()
        station_row = frames["channels"]["station_row"].to_numpy()
        stations &= networks[network_row]
        channels &= stations[station_row]
        stations &= _filled(len(stations), station_row, self._kept[2], channels)
        networks &= _filled(len(networks), network_row, self._kept[1], stations)
        left = tuple(np.flatnonzero(k) for k in (networks, stations, channels))
        return Inventory._of(self._contents, left)

    def _open(self, time: int) -> tuple[np.ndarray, ...]:
        """The rows of the inventory whose own epochs contain ``time`` (us)."""
        return tuple(
            rows[self._is_open(kind, rows, time)]
            for kind, rows in zip(_KINDS, self._kept, strict=True)
        )

    def _is_open(self, kind: str, rows: np.ndarray, time) -> np.ndarray:
        """Whether the epochs of ``rows`` of ``kind`` contain ``time`` (us; one,
        or one for each): from the start up to the end, and the end too where
        no other epoch of the same codes in the inventory contains it."""
        start = self._contents.epochs[kind][0][rows]
        return (start <= time) & (time < self._ends(kind)[rows])

    def _ends(self, kind: str) -> np.ndarray:
        """The first time (us) that is no more in the epoch of each row of
        ``kind``; only those of the rows in the inventory hold."""
        if kind not in self._until:
            rows = self._kept[_KINDS.index(kind)]
            start, end = (bound[rows] for bound in self._contents.epochs[kind])
            names = keys(self._contents.frames[kind].iloc[rows], *_CODES[kind])
            code = pd.factorize(names)[0]
            # How many epochs of its codes contain each end: those that have
            # started by then less those that have ended. One number orders
            # the times within the codes.
            rank = np.unique(np.concatenate([start, end]), return_inverse=True)[1]
            starts, ends = (rank + np.tile(code, 2) * len(rank)).reshape(2, -1)
            real = start <= end
            started, ended = (
                np.searchsorted(np.sort(of[real]), ends, side="right")
                for of in (starts, ends)
            )
            alone = (started == ended) & (end < _OPEN["end_date"])
            until = np.zeros(len(self._contents.frames[kind]), dtype=np.int64)
            until[rows] = end + alone
            self._until[kind] = until
        return self._until[kind]

    # -- one channel -----------------------------------------------------------

    def _find(self, seed_ids: list[str], times=None) -> tuple[np.ndarray, ...]:
        """The channels of these ids (``times``, us: those open at the time of
        their id; of several those whose station and network are open too, if
        there are any): their rows, the places of their ids, which do not
        decrease, and whether station and network are open too."""
        contents, kept = self._contents, self._kept[2]
        found = contents.doc.lookup(seed_ids)
        rows = found["channels"]
        which = np.repeat(np.arange(len(seed_ids)), np.diff(found["offsets"]))
        place = np.searchsorted(kept, rows)
        use = place < len(kept)
        use[use] = kept[place[use]] == rows[use]
        rows, which = rows[use], which[use]
        whole = np.ones(len(rows), dtype=bool)
        if times is not None:
            at = np.asarray(times, dtype=np.int64)[which]
            above = zip(_KINDS, self._above(rows), strict=True)
            network, station, channel = (self._is_open(*of, at) for of in above)
            whole = network & station & channel
            use = whole | (channel & ~np.isin(which, which[whole]))
            rows, which, whole = rows[use], which[use], whole[use]
        return rows, which, whole

    def _above(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The networks and the stations of these channels, and they."""
        frames = self._contents.frames
        stations = frames["channels"]["station_row"].to_numpy()[rows]
        return frames["stations"]["network_row"].to_numpy()[stations], stations, rows

    def _rows(self, seed_id: str, time) -> np.ndarray:
        """The channels called ``seed_id`` (at ``time``, if it is given)."""
        if not isinstance(seed_id, str) or seed_id.count(".") != 3:
            raise ValueError(
                f"seed_id: must be network.station.location.channel, got {seed_id!r}"
            )
        rows = self._find([seed_id])[0]
        if not len(rows):
            raise ValueError(f"{seed_id}: not in the inventory")
        if time is None:
            return rows
        rows = self._find([seed_id], [_microseconds(_time_ns(time, "time"))])[0]
        if not len(rows):
            raise ValueError(f"{seed_id}: not in the inventory at {time}")
        return rows

    def get_coordinates(self, seed_id: str, time=None) -> dict[str, float]:
        """
        The position of a channel.

        Parameters
        ----------
        seed_id : str
            ``network.station.location.channel``.
        time : time, optional
            A time (UTC) in the channel's epoch, as for `select()`; needed if
            the channel was moved. Of several epochs that contain it, those
            whose station and network are open too count, if there are any.

        Returns
        -------
        dict
            ``latitude`` and ``longitude`` (degrees), ``elevation`` (m above
            sea level) and ``depth`` (m, of the sensor below the surface).

        Raises
        ------
        ValueError
            If the inventory does not have the channel (at that time), or has
            it at several positions, more than
            `seis.core.stations.POSITION_TOLERANCE` apart.
        """
        rows = self._rows(seed_id, time)
        positions = self._contents.frames["channels"][_POSITION].iloc[rows]
        if split_positions([seed_id] * len(rows), positions):
            hint = "; give a time" if time is None else f" at {time}"
            raise ValueError(f"{seed_id}: at several positions{hint}")
        return {name: float(positions[name].iloc[0]) for name in _POSITION}

    def get_response(self, seed_id: str, time=None) -> Response:
        """
        The instrument response of a channel.

        Parameters
        ----------
        seed_id : str
            ``network.station.location.channel``.
        time : time, optional
            A time (UTC) in the channel's epoch, as for `get_coordinates()`;
            needed if the channel has several epochs with a response.

        Returns
        -------
        Response
            The response.

        Raises
        ------
        ValueError
            If the inventory does not have the channel or its response (at
            that time), or has several and no time is given.

        Warns
        -----
        ResponseWarning
            If several epochs with a response contain the time (the first is
            used).
        """
        rows, frames = self._rows(seed_id, time), self._contents.frames
        rows = rows[frames["channels"]["has_response"].iloc[rows]]
        if not len(rows):
            at = "" if time is None else f" at {time}"
            raise ValueError(f"{seed_id}: no response in the inventory{at}")
        if len(rows) > 1:
            if time is None:
                raise ValueError(f"{seed_id}: {len(rows)} responses; give a time")
            _diagnostics.warn("several", [seed_id], stacklevel=2)
        return Response._of(Inventory._of(self._contents, self._above(rows[:1])))

    def _responses(
        self, seed_ids: list[str], times: list[int]
    ) -> tuple[np.ndarray, ...]:
        """`_find()` of the channels with a response, at times in ns, and
        whether the epoch of each ends then, and that of its station or its
        network."""
        us = np.array([_microseconds(t) for t in times], dtype=np.int64)
        found = self._find(seed_ids, us)
        has = self._contents.frames["channels"]["has_response"].to_numpy()[found[0]]
        rows, which, whole = (of[has] for of in found)
        above = zip(_KINDS, self._above(rows), strict=True)
        until = [self._contents.epochs[kind][1][of] for kind, of in above]
        *above, own = np.array(until) == us[which]
        return rows, which, whole, own, np.logical_or(*above)

    def _begun(
        self, seed_ids: list[str], times: list[int], ends: list[int]
    ) -> tuple[np.ndarray, ...]:
        """The epochs with a response that begin after the time and before the
        end (ns) of their id: rows, the places of their ids, and when (us): at
        the last start of the channel's, its station's and its network's epoch,
        if the channel's has not ended by then."""
        after, before = (
            np.array([_microseconds(t) for t in of], dtype=np.int64)
            for of in (times, ends)
        )
        rows, which, _ = self._find(seed_ids)
        above = zip(_KINDS, self._above(rows), strict=True)
        starts = [self._contents.epochs[kind][0][of] for kind, of in above]
        begin = np.maximum.reduce(starts)
        use = self._contents.frames["channels"]["has_response"].to_numpy()[rows]
        use = use & (begin > after[which]) & (begin < before[which])
        use &= self._is_open("channels", rows, begin)
        return rows[use], which[use], begin[use]

    def _locations(self) -> list[list[str]]:
        """The location codes of the channels of each station of `stations`."""
        channels = self._contents.frames["channels"].iloc[self._kept[2]]
        found: list[list[str]] = [[] for _ in self._kept[1]]
        stations = np.searchsorted(self._kept[1], channels["station_row"])
        for station, code in zip(stations, channels["location"], strict=True):
            found[station].append(code)
        return found


def inventories(inventory, seed_ids: list[str]) -> list[Inventory]:
    """The inventories of the argument ``inventory`` of `remove_response()`:
    one or a list, seis's or ObsPy's inventories or networks, of which only
    what has the codes of these ids is converted."""
    if isinstance(inventory, str | bytes | os.PathLike):
        raise TypeError(
            f"inventory: {inventory!r} is a path: read it first with "
            "seis.read_inventory(path)"
        )
    if isinstance(inventory, pd.DataFrame):
        raise TypeError(
            "inventory: a DataFrame has no responses: give the inventory itself"
        )
    obspys = "Inventory", "Network"
    if isinstance(inventory, Inventory) or is_inventory(inventory, *obspys):
        inventory = [inventory]
    out = []
    for one in inventory if isinstance(inventory, Iterable) else [inventory]:
        if not isinstance(one, Inventory):
            if not is_inventory(one, *obspys):
                raise TypeError(
                    f"inventory: {type(one).__name__} is neither an inventory nor a "
                    "network, of seis's or ObsPy's"
                )
            one = Inventory.from_obspy(_of_codes(one, seed_ids))
        out.append(one)
    return out


def _of_codes(inventory, seed_ids: list[str]):
    """The part of an ObsPy inventory or network that has the codes of these
    ids, made of its own channels."""
    import obspy

    codes = {tuple(one.split(".")) for one in seed_ids}
    of_network = {code[0] for code in codes}
    of_station = {code[:2] for code in codes}
    found = []
    for net in [inventory] if is_inventory(inventory, "Network") else inventory:
        if net.code not in of_network:
            continue
        part = copy.copy(net)
        part.stations = []
        for sta in net:
            if (net.code, sta.code) not in of_station:
                continue
            # (a station without such channels stays: its epoch counts)
            own = copy.copy(sta)
            own.channels = [
                cha
                for cha in sta
                if (net.code, sta.code, cha.location_code, cha.code) in codes
            ]
            part.stations.append(own)
        found.append(part)
    return obspy.Inventory(found, source="")


def _parsed(text: bytes) -> Inventory:
    """The inventory of a StationXML file that seis's reader reads."""
    return Inventory._of(_Contents(stationxml.parse_document(text)))


def _obspy_responses(inventory) -> list:
    channels = (cha for net in inventory for sta in net for cha in sta)
    return [cha.response for cha in channels if cha.response]


def _writable(inventory):
    """An ObsPy inventory as its writer needs it, a copy where that differs: the
    writer numbers the coefficients of polynomials, writes "None" for units of
    the overall response that are not given, fails for a pole or zero with a part
    that is not a number, and has no place for the units of a first stage that is
    a gain alone, which without an overall sensitivity nothing else tells: that
    becomes poles and zeros without any."""
    from obspy.core.inventory import (
        PolesZerosResponseStage,
        PolynomialResponseStage,
        ResponseStage,
    )
    from obspy.core.util.obspy_types import ComplexWithUncertainties

    class AnyParts(ComplexWithUncertainties):
        """(The properties of its base class refuse NaN.)"""

        real, imag = complex.real, complex.imag

    def undefined(response) -> list:
        stages = response.response_stages
        stages = [s for s in stages if isinstance(s, PolesZerosResponseStage)]
        return [z for s in stages for z in (*s.zeros, *s.poles) if cmath.isnan(z)]

    def unit_gain(response) -> bool:
        stages, overall = response.response_stages, response.instrument_sensitivity
        if not stages or (overall and overall.input_units):
            return False
        return type(stages[0]) is ResponseStage and bool(stages[0].input_units)

    def numbered(response) -> bool:
        stages = response.response_stages
        return bool(response.instrument_polynomial) or any(
            isinstance(stage, PolynomialResponseStage) for stage in stages
        )

    def unnamed(response) -> list[tuple]:
        return [
            (part, name)
            for part in (
                response.instrument_sensitivity,
                response.instrument_polynomial,
            )
            for name in ("input_units", "output_units")
            if part and getattr(part, name) is None
        ]

    differs = (unit_gain, numbered, unnamed, undefined)
    if not any(f(r) for r in _obspy_responses(inventory) for f in differs):
        return inventory
    inventory = copy.deepcopy(inventory)
    for response in _obspy_responses(inventory):
        for part, name in unnamed(response):
            setattr(part, name, "")
        for z in undefined(response):
            z.__class__ = AnyParts
    for response in filter(unit_gain, _obspy_responses(inventory)):
        response.response_stages[0] = PolesZerosResponseStage(
            **vars(response.response_stages[0]),
            pz_transfer_function_type="LAPLACE (RADIANS/SECOND)",
            normalization_frequency=1.0,
            zeros=[],
            poles=[],
        )
    return inventory


def _obspy_text(inventory) -> bytes:
    """ObsPy's StationXML of an ObsPy inventory or network, with the gains and
    decimations of the polynomial stages (the schema allows them, and the
    response needs them), which its writer leaves out."""
    import obspy
    from lxml import etree  # ty: ignore[missing-module-member]
    from obspy.core.inventory import Network, PolynomialResponseStage, ResponseStage
    from obspy.io.stationxml.core import _write_response_stage

    if isinstance(inventory, Network):
        inventory = obspy.Inventory([inventory], source="")

    inventory = _writable(inventory)
    stages = [
        stage
        for response in _obspy_responses(inventory)
        for stage in response.response_stages
        if isinstance(stage, PolynomialResponseStage)
    ]
    buf = io.BytesIO()
    with warnings.catch_warnings():
        ignored = r"(Stage gain|Decimation) is not allowed for Polynomial"
        warnings.filterwarnings("ignore", ignored)
        inventory.write(buf, format="STATIONXML")
    if not stages:
        return buf.getvalue()
    root = etree.fromstring(buf.getvalue())
    space = f"{{{root.nsmap[None]}}}"
    written = [e.getparent() for e in root.iter(f"{space}Polynomial")]
    for element, stage in zip(written, stages, strict=True):
        # as ObsPy writes those of a stage without a filter
        plain = {
            name: value
            for name, value in vars(stage).items()
            if name.startswith(("stage_", "decimation_"))
        }
        box = etree.Element("box")
        _write_response_stage(
            box, ResponseStage(**plain, input_units=None, output_units=None)
        )
        for part in box[0].iter():
            part.tag = space + part.tag
        element.extend([part for part in box[0] if len(part)])
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8")


def _time_ns(value, name: str) -> int:
    """A time of any year as ns since 1970."""
    if isinstance(value, np.datetime64):
        value = pd.Timestamp(value)  # (years that datetime64[ns] does not hold)
    elif isinstance(value, int | float | np.number) and abs(value) >= MAX_SECONDS:
        raise ValueError(
            f"{name}: must be within {MAX_SECONDS:.0f} s of 1970, got {value}"
        )
    ns = _scalar_ns(value)
    if ns is None:
        raise ValueError(f"{name}: must be a time, got {value!r}")
    return ns


def _microseconds(ns: int) -> int:
    """The nearest microsecond, the even one of two as near (as ObsPy)."""
    return round(ns, -3) // 1000


def _matching(codes: pd.Series, pattern: str, name: str) -> np.ndarray:
    """Whether each code matches ``pattern``, in any case."""
    if not isinstance(pattern, str):
        raise TypeError(f"{name}: must be a str, got {type(pattern).__name__}")
    upper = pattern.upper()
    found = [c for c in codes.unique() if fnmatch.fnmatchcase(c.upper(), upper)]
    return codes.isin(found).to_numpy()


def _filled(n: int, parent: np.ndarray, before, after: np.ndarray) -> np.ndarray:
    """Whether each of ``n`` parents has children ``after`` (a mask) a
    selection, or had none ``before`` it (rows)."""
    had = np.zeros(n, dtype=bool)
    had[parent[before]] = True
    has = np.zeros(n, dtype=bool)
    has[parent[after]] = True
    return has | ~had


def _area(minlatitude, maxlatitude, minlongitude, maxlongitude):
    """Whether rows with ``latitude`` and ``longitude`` are in an area, as a
    function of the rows; None without limits."""
    limits = {
        "minlatitude": minlatitude,
        "maxlatitude": maxlatitude,
        "minlongitude": minlongitude,
        "maxlongitude": maxlongitude,
    }
    given = {name: float(v) for name, v in limits.items() if v is not None}
    for name, value in given.items():
        bound = 90.0 if name.endswith("latitude") else 360.0
        if not abs(value) <= bound:
            raise ValueError(f"{name}: must be within ±{bound:g} degrees, got {value}")
    if not given:
        return None
    south, north = given.get("minlatitude", -90.0), given.get("maxlatitude", 90.0)
    west, east = given.get("minlongitude", -180.0), given.get("maxlongitude", 180.0)
    width = 360.0 if east - west >= 360.0 else (east - west) % 360.0

    def inside(rows: pd.DataFrame) -> np.ndarray:
        latitude, longitude = rows["latitude"], rows["longitude"]
        inside = latitude.between(south, north) & ((longitude - west) % 360.0 <= width)
        return inside.to_numpy()

    return inside


def read_inventory(path, *, format: str | None = None) -> Inventory:
    """
    Read an inventory.

    seis reads FDSN StationXML; ObsPy, if installed, other formats and the few
    StationXML files that seis's reader does not support (other encodings,
    values that are not numbers), and the inventory then has what
    `Inventory.from_obspy()` takes.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object
        One file, also compressed (gzip, bzip2, xz or zstd): no URL and no
        pattern of file names.
    format : str, optional
        ObsPy's name of the format (``"STATIONXML"``, ``"SC3ML"``, ...);
        detected by default.

    Returns
    -------
    Inventory
        The inventory.

    Raises
    ------
    ValueError
        If the file cannot be read.
    """
    src = open_source(path)
    if format is None and stationxml._sniff(src, None):
        format = "STATIONXML"
    if format is not None and format.upper() == "STATIONXML":
        doc = stationxml.read_document(src, stacklevel=2)
        if doc is not None:
            return Inventory._of(_Contents(doc))
    else:
        require(f"{src.name}: not StationXML, which seis reads")
    return Inventory.from_obspy(stationxml._read_inventory(src, format))
