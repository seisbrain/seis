"""
Inventories without ObsPy (a proposal, private until its names are settled).

An `Inventory` is the text of a StationXML file, parsed in Rust, and the
networks, stations and channels of it that are kept. Its contents are tables,
its responses are evaluated from the text, and `Inventory.write()` writes
everything the text has. ObsPy is imported for `Inventory.to_obspy()` and
`Inventory.from_obspy()`, for files seis's reader leaves to it, and for the few
responses the reader does not compile (polynomial first stages, incomplete
decimations).
"""

from __future__ import annotations

import fnmatch
import io
from typing import Any, NoReturn

import numpy as np
import pandas as pd

from seis.core.stations import CHANNEL_COLUMNS, _bounds
from seis.core.times import _scalar_ns
from seis.inventory import _diagnostics
from seis.inventory._response import as_frequencies, evaluate
from seis.io import stationxml
from seis.io._source import open_source, write_bytes

__all__ = ["Inventory", "Response", "read_inventory"]

_KINDS = ("networks", "stations", "channels")
_POSITION = ["latitude", "longitude", "elevation", "depth"]
_STATION_COLUMNS = [
    *("network", "station", "site", "latitude", "longitude", "elevation"),
    *("start_date", "end_date"),
]
#: Dates are compared in whole microseconds since 1970, as ObsPy compares
#: them, which hold any year; open ones are these.
_OPEN = {"start_date": np.iinfo(np.int64).min, "end_date": np.iinfo(np.int64).max}

#: The kinds of a response's stages, by the codes of `seis._seis.response`.
_STAGE_KINDS = (
    "gain",
    "poles and zeros, rad/s",
    "poles and zeros, Hz",
    "poles and zeros, digital",
    "coefficients, rad/s",
    "coefficients, Hz",
    "coefficients, digital",
    "FIR",
    "FIR, odd symmetry",
    "FIR, even symmetry",
    "response list",
    "polynomial",
)
#: The columns of `Response.stages` and those of `seis._seis.response`.
_STAGE_VALUES = {
    "input_units": "input_units",
    "gain": "gain",
    "gain_frequency": "gain_frequency",
    "input_sampling_rate": "input_rate",
    "decimation_correction": "correction",
    "normalization_factor": "a0",
    "normalization_frequency": "normalization_frequency",
}
#: The same of the columns with an array for each stage, and their offsets.
_STAGE_ARRAYS = {
    "zeros": ("zeros", "zero_offsets"),
    "poles": ("poles", "pole_offsets"),
    "coefficients": ("coefficients", "coefficient_offsets"),
    "denominators": ("denominators", "denominator_offsets"),
    "list_frequency": ("list_frequency", "list_offsets"),
    "list_amplitude": ("list_amplitude", "list_offsets"),
    "list_phase": ("list_phase", "list_offsets"),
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

    def open_at(self, time: int, kind: str, rows: np.ndarray) -> np.ndarray:
        """Whether the epochs of ``rows`` of ``kind`` contain ``time`` (us)."""
        start, end = self.epochs[kind]
        return (start[rows] <= time) & (time <= end[rows])


class Response(_Immutable):
    """
    The instrument response of a channel (see `Inventory.response()`).

    Immutable.

    Parameters
    ----------
    seed_id : str
        The channel's ``network.station.location.channel``.
    columns : dict
        The response as `seis._seis.response` reads it.
    """

    __slots__ = ("_columns", "seed_id")

    seed_id: str
    _columns: dict[str, Any]

    def __init__(self, seed_id: str, columns: dict[str, Any]):
        for values in columns.values():
            if isinstance(values, np.ndarray):
                values.setflags(write=False)
        self._set(seed_id=seed_id, _columns=columns)

    def __reduce__(self):
        return Response, (self.seed_id, self._columns)

    def __repr__(self) -> str:
        return f"<Response of {self.seed_id}: {len(self._columns['kind'])} stages>"

    @property
    def sensitivity(self) -> float | None:
        """The overall sensitivity the file gives: output units (counts) per
        `input_units`, at `sensitivity_frequency`; None without one."""
        value = float(self._columns["sensitivity"][0])
        return None if np.isnan(value) else value

    @property
    def sensitivity_frequency(self) -> float | None:
        """The frequency of `sensitivity` (Hz); None without a sensitivity."""
        if self.sensitivity is None:
            return None
        return float(self._columns["sensitivity_frequency"][0])

    @property
    def input_units(self) -> str | None:
        """The units of the ground motion the first stage takes, as the file
        names them (``"M/S"``); None if it does not."""
        units = self._columns["input_units"]
        return units[0] if units else None

    @property
    def stages(self) -> pd.DataFrame:
        """
        The stages, one row each by their sequence numbers: ``kind``,
        ``input_units``, ``gain`` at ``gain_frequency`` (Hz),
        ``input_sampling_rate`` (Hz), ``decimation_correction`` (s),
        ``normalization_factor`` at ``normalization_frequency`` (Hz), and
        arrays: ``zeros``, ``poles``, ``coefficients`` (numerators of
        coefficients, FIR and polynomial stages), ``denominators``, and
        ``list_frequency`` (Hz), ``list_amplitude`` and ``list_phase``
        (degrees) of response lists. A value a stage does not have is NaN, an
        array empty. The decimation is the one the response is evaluated with:
        for poles and zeros, one that the file gives in part is left out, and
        the correction is then 0.
        """
        columns = self._columns
        kinds = [_STAGE_KINDS[k] for k in columns["kind"]]
        table = pd.DataFrame(
            {
                "kind": pd.Series(kinds, dtype="str"),
                **{name: columns[key] for name, key in _STAGE_VALUES.items()},
            }
        )
        table["input_units"] = table["input_units"].astype("str")
        for name, (key, offsets) in _STAGE_ARRAYS.items():
            parts = np.split(columns[key], columns[offsets][1:-1]) if kinds else []
            table[name] = pd.Series(parts, dtype=object)
        table.index = pd.Index(columns["sequence"], name="stage")
        return table

    def spectrum(self, frequencies, *, output: str = "VEL") -> np.ndarray:
        """
        The complex response at given frequencies.

        Parameters
        ----------
        frequencies : array_like
            The frequencies (Hz), one-dimensional.
        output : str, default "VEL"
            The ground motion: ``"DISP"`` (m), ``"VEL"`` (m/s), ``"ACC"``
            (m/s²) or ``"DEF"`` (the response's own input units).

        Returns
        -------
        numpy.ndarray
            The complex128 response: output units (counts) per unit of
            ``output``.

        Raises
        ------
        ValueError
            If ``frequencies`` is not one-dimensional, ``output`` is unknown
            or the response cannot be evaluated.

        Warns
        -----
        ResponseWarning
            If a response list is extrapolated, a polynomial has an offset, or
            `sensitivity` differs from that of the stages by more than 5
            percent.
        """
        freqs = as_frequencies(frequencies)
        return evaluate(self._columns, freqs, [self.seed_id], output, None, None)[0]


class Inventory(_Immutable):
    """
    Networks, stations and channels with their instrument responses.

    Immutable: `select()` gives a new inventory, which shares the text of the
    file. Made by `read_inventory()`, `from_table()` and `from_obspy()`.
    Location and association programs take it as their ``stations``.

    Parameters
    ----------
    contents : _Contents
        The parsed file.
    kept : tuple of numpy.ndarray, optional
        The rows of its networks, stations and channels in the inventory (all
        by default).
    """

    __slots__ = ("_contents", "_kept")

    _contents: _Contents
    _kept: tuple[np.ndarray, ...]

    def __init__(self, contents: _Contents, kept: tuple | None = None):
        if kept is None:
            kept = tuple(np.arange(len(contents.frames[kind])) for kind in _KINDS)
        self._set(_contents=contents, _kept=kept)

    @classmethod
    def from_table(cls, stations: pd.DataFrame) -> Inventory:
        """
        An inventory of a station or channel table, without responses.

        Parameters
        ----------
        stations : pandas.DataFrame
            A table as `seis.core.channel_table()` takes it (elevations and
            depths in m). A station has the position of its first row; its rows
            without a channel are left out if it has channels.

        Returns
        -------
        Inventory
            The inventory.
        """
        return _parsed(stationxml._document(stations))

    @classmethod
    def from_obspy(cls, inventory) -> Inventory:
        """
        The inventory of an ObsPy inventory.

        It has what ObsPy's StationXML writer writes of it.

        Parameters
        ----------
        inventory : obspy.Inventory
            The ObsPy inventory, not changed.

        Returns
        -------
        Inventory
            The inventory.
        """
        buf = io.BytesIO()
        inventory.write(buf, format="STATIONXML")
        return _parsed(buf.getvalue())

    def to_obspy(self):
        """
        A new, ordinary ``obspy.Inventory`` with everything ObsPy reads of
        the file.

        Returns
        -------
        obspy.Inventory
            The ObsPy inventory.
        """
        import obspy

        return obspy.read_inventory(io.BytesIO(self._text()), format="STATIONXML")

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
            Epochs that contain this time (UTC).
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
            below the minimum is beyond the date line.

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
        latest = min((us[k] for k in ("time", "endtime") if k in us), default=None)
        earliest = max((us[k] for k in ("time", "starttime") if k in us), default=None)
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
            keep[self._kept[_KINDS.index(kind)]] = True
            for name, pattern in patterns[kind].items():
                if pattern is not None:
                    keep &= _matching(frame[name], pattern, name)
            start, end = self._contents.epochs[kind]
            if latest is not None:
                keep &= start <= latest
            if earliest is not None:
                keep &= end >= earliest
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
        kept = tuple(np.flatnonzero(k) for k in (networks, stations, channels))
        return Inventory(self._contents, kept)

    # -- one channel -----------------------------------------------------------

    def _rows(self, seed_id: str) -> np.ndarray:
        """The channels called ``seed_id``."""
        if not isinstance(seed_id, str) or seed_id.count(".") != 3:
            raise ValueError(
                f"seed_id: must be network.station.location.channel, got {seed_id!r}"
            )
        found = self._contents.doc.lookup([seed_id])["channels"]
        found = found[np.isin(found, self._kept[2])]
        if not len(found):
            raise ValueError(f"{seed_id}: not in the inventory")
        return found

    def get_coordinates(self, seed_id: str, time=None) -> dict[str, float]:
        """
        The position of a channel.

        Parameters
        ----------
        seed_id : str
            ``network.station.location.channel``.
        time : time, optional
            The time (UTC); needed if the channel was moved.

        Returns
        -------
        dict
            ``latitude`` and ``longitude`` (degrees), ``elevation`` (m above
            sea level) and ``depth`` (m, of the sensor below the surface).

        Raises
        ------
        ValueError
            If the inventory does not have the channel (at that time), or has
            it at several positions.
        """
        rows, contents = self._rows(seed_id), self._contents
        channels = contents.frames["channels"]
        if time is not None:
            us = _microseconds(_time_ns(time, "time"))
            station = channels["station_row"].to_numpy()[rows]
            network = contents.frames["stations"]["network_row"].to_numpy()[station]
            parts = {"channels": rows, "stations": station, "networks": network}
            is_open = [contents.open_at(us, kind, part) for kind, part in parts.items()]
            rows = rows[np.all(is_open, axis=0)]
            if not len(rows):
                raise ValueError(f"{seed_id}: not in the inventory at {time}")
        positions = channels[_POSITION].iloc[rows]
        if len(positions.drop_duplicates()) > 1:
            hint = "; give a time" if time is None else f" at {time}"
            raise ValueError(f"{seed_id}: at several positions{hint}")
        return {name: float(positions[name].iloc[0]) for name in _POSITION}

    def response(self, seed_id: str, time=None) -> Response:
        """
        The instrument response of a channel.

        Parameters
        ----------
        seed_id : str
            ``network.station.location.channel``.
        time : time, optional
            The time (UTC); needed if the channel has several epochs with a
            response.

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
        rows, contents = self._rows(seed_id), self._contents
        if time is None:
            rows = rows[contents.frames["channels"]["has_response"].iloc[rows]]
        else:  # (by the channels' epochs alone, as `remove_response` finds it)
            found = contents.doc.lookup([seed_id], [_time_ns(time, "time")])
            rows = rows[np.isin(rows, found["channels"])]
        if not len(rows):
            at = "" if time is None else f" at {time}"
            raise ValueError(f"{seed_id}: no response in the inventory{at}")
        if len(rows) > 1:
            if time is None:
                raise ValueError(f"{seed_id}: {len(rows)} responses; give a time")
            _diagnostics.warn("several", [seed_id], stacklevel=2)
        return Response(seed_id, self._response_columns(rows[:1], seed_id))

    def _response_columns(self, row: np.ndarray, seed_id: str) -> dict:
        """The response of channel ``row`` as `seis._seis.response` reads it,
        by ObsPy if the document's reader does not compile it."""
        channel = self._contents.frames["channels"].iloc[row]
        if channel["compilable"].all():
            return self._contents.doc.response_columns(row)
        from seis.io._obspy import MISSING, installed

        if not installed():
            raise ValueError(f"{seed_id}: seis does not read its response{MISSING}")
        station = channel["station_row"].to_numpy()
        stations = self._contents.frames["stations"]
        network = stations["network_row"].to_numpy()[station]
        one = Inventory(self._contents, (network, station, row)).to_obspy()
        from seis.inventory._compile import compile_responses

        return compile_responses([one[0][0][0].response], [seed_id])


def _parsed(text: bytes) -> Inventory:
    """The inventory of a StationXML file that seis's reader reads."""
    return Inventory(_Contents(stationxml.parse_document(text)))


def _time_ns(value, name: str) -> int:
    """A time of any year as ns since 1970."""
    if isinstance(value, np.datetime64):
        value = pd.Timestamp(value)  # (years that datetime64[ns] does not hold)
    ns = _scalar_ns(value)
    if ns is None:
        raise ValueError(f"{name}: must be a time, got {value!r}")
    return ns


def _microseconds(ns: int) -> int:
    return (ns + 500) // 1000


def _matching(codes: pd.Series, pattern: str, name: str) -> np.ndarray:
    """Whether each code matches ``pattern``, in any case."""
    if not isinstance(pattern, str):
        raise TypeError(f"{name}: must be a str, not {type(pattern).__name__}")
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

    seis reads FDSN StationXML; ObsPy, if installed, other formats and the
    StationXML files with values seis's reader leaves to it, and the inventory
    then has what ObsPy's StationXML writer writes.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object
        The file, also compressed (gzip, bzip2, xz or zstd).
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
    from seis.io._obspy import MISSING, installed

    src = open_source(path)
    if format is None or format.upper() == "STATIONXML":
        doc = stationxml.read_document(src, stacklevel=2)
        if doc is not None:
            return Inventory(_Contents(doc))
    elif not installed():
        raise ValueError(f"{src.name}: seis reads StationXML, not {format}{MISSING}")
    return Inventory.from_obspy(stationxml._read_inventory(src, format))
