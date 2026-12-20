"""A lazy ObsPy ``Inventory`` read by seis's StationXML reader (Rust).

`read_inventory()` reads FDSN StationXML in Rust and returns an
`Inventory` (an ``obspy.Inventory`` subclass) that holds the parsed
document instead of ObsPy objects. ObsPy's objects are built, with ObsPy's
own reader functions on the XML of each part, when they are first needed:
any use of ``networks`` (iterating, indexing, ``plot``, comparing, ...).
Until then ``len``, ``str``, ``get_contents``, ``select``,
``get_response``, ``get_channel_metadata`` (and
``get_coordinates``/``get_orientation``), ``seis.core.channel_table``,
``write``, ``copy``, ``deepcopy`` and pickling work on the document, and
``remove_response`` evaluates the responses directly from it.

Mutation: once an inventory has built its networks, they are the truth,
as in ObsPy. Before, the only ObsPy objects handed out are channels and
their responses (``get_response``), which are shared by every selection
of the same document, as ObsPy's ``select`` shares channels; lookups and
selections use those channel objects as they are, so changes to them are
seen (and ObsPy writes the inventory, as they may have been changed).
Network and station objects are built per inventory (``select``
makes new ones, as ObsPy's ``select`` makes shallow copies).

Documents the reader does not read exactly as ObsPy would (other formats,
encodings, values ObsPy warns about, see ``crates/seis-stationxml``) are
read by ObsPy, whose result is returned as a seis `Inventory`.
"""

from __future__ import annotations

import contextlib
import copy
import fnmatch
import functools
import glob
import io
import sys
import threading
import types
import warnings
from collections.abc import Generator
from pathlib import PurePath
from typing import Any

import numpy as np
import obspy
import pandas as pd
from lxml import etree  # ty: ignore[missing-module-member]
from obspy import UTCDateTime
from obspy.core.inventory import Channel, Network, Station
from obspy.core.inventory.util import BaseNode
from obspy.core.util.deprecation_helpers import ObsPyDeprecationWarning
from obspy.geodetics import inside_geobounds
from obspy.io.stationxml import core as _sxml

from seis.io._source import compression_of, decompress, write_bytes
from seis.io.stationxml import (
    document_frames,
    document_table,
    parse_document,
    warn_dropped,
)

__all__ = ["Inventory", "read_inventory"]

_NAMESPACE = "{http://www.fdsn.org/xml/station/1}"
_READABLE = ("1.0", "1.1", "1.2")


def _ns(tag: str) -> str:
    return _NAMESPACE + tag


def _utc(ns: int | None) -> UTCDateTime | None:
    return None if ns is None else UTCDateTime(ns=ns)


def _exact(time) -> tuple:
    """What ``str`` of a date is made of (``UTCDateTime`` compares rounded);
    of anything else, nothing."""
    return getattr(time, "_ns", None), getattr(time, "precision", None)


class _Epoch:
    """A network, station or channel as ObsPy's ``select`` reads it
    (``is_active``, ``inside_geobounds``, codes and sampling rate)."""

    def __init__(self, start, end, latitude=None, longitude=None):
        self.start_date = start
        self.end_date = end
        self.latitude = latitude
        self.longitude = longitude
        self.location_code = ""
        self.code = ""
        self.sample_rate: float | None = None

    def is_active(self, **kwargs) -> bool:
        node: Any = self
        return BaseNode.is_active(node, **kwargs)


class RustResponse:
    """The response of channel ``index`` of ``source``, evaluated from the
    document (``remove_response``); only for responses the reader compiles
    exactly as seis compiles ObsPy's (see ``compile.rs``)."""

    __slots__ = ("index", "source")

    def __init__(self, source: _Source, index: int):
        self.source = source
        self.index = index

    def sensitivity(self) -> tuple[float | None, str | None]:
        """The overall sensitivity and its input units (each ``None`` where
        the file gives none)."""
        given = self.source.doc.response(self.index)
        return given["sensitivity"], given["input_units"]


class _Source:
    """A parsed document: the Rust ``Document``, its columns, and the
    channel objects handed out (shared by every view of the document).
    Objects are built under ``lock``, so that threads share them."""

    def __init__(self, data: bytes):
        self.doc = parse_document(data)
        self.channels: dict[int, Channel] = {}
        self.lock = threading.RLock()
        self._rust: dict[int, RustResponse] = {}
        self._stations: dict[tuple, list[int]] | None = None
        self._columns()

    def _columns(self) -> None:
        cols = self.doc.columns()
        net, sta, cha = cols["networks"], cols["stations"], cols["channels"]
        self.version = self.doc.version
        self.net_code = net["code"].to_pylist()
        self.net_time = (net["start"], net["end"])
        self.net_stations = list(
            zip(net["station_start"].tolist(), net["station_end"].tolist(), strict=True)
        )
        self.sta_code = sta["code"].to_pylist()
        self.sta_site = sta["site_name"]
        self.sta_time = (sta["start"], sta["end"])
        self.sta_position = (sta["latitude"].tolist(), sta["longitude"].tolist())
        self.sta_network = sta["network"].tolist()
        self.sta_channels = list(
            zip(sta["channel_start"].tolist(), sta["channel_end"].tolist(), strict=True)
        )
        self.cha_code = cha["code"].to_pylist()
        self.cha_location = cha["location"].to_pylist()
        self.cha_time = (cha["start"], cha["end"])
        self.cha_position = (cha["latitude"].tolist(), cha["longitude"].tolist())
        self.cha_numbers = {
            k: cha[k]
            for k in ("latitude", "longitude", "elevation", "depth", "azimuth", "dip")
        }
        self.cha_rate = cha["sample_rate"].tolist()
        self.cha_station = cha["station"].tolist()
        self.compilable = cha["compilable"].tolist()
        self._utc: dict[str, tuple[list, list]] = {}

    @functools.cached_property
    def frames(self) -> dict[str, pd.DataFrame]:
        """The tables of the document (see `document_frames()`)."""
        return document_frames(self.doc)

    # -- pickling and copying: the bytes, not the objects ------------------

    def __getstate__(self) -> dict:
        return {"data": self.doc.data, "channels": self.channels}

    def __setstate__(self, state: dict) -> None:
        self.__init__(state["data"])
        self.channels = state["channels"]

    def __deepcopy__(self, memo: dict) -> _Source:
        new = object.__new__(_Source)
        new.__dict__.update(self.__dict__)
        memo[id(self)] = new
        # (The document is not changed after reading: it is shared.)
        new.lock = threading.RLock()
        new._rust = {}
        with self.lock:
            new.channels = copy.deepcopy(self.channels, memo)
        return new

    # -- dates as UTCDateTime ----------------------------------------------

    def utc(self, kind: str) -> tuple[list, list]:
        """Start and end dates of ``kind`` (``"net"``, ``"sta"``,
        ``"cha"``) as ``UTCDateTime`` (or ``None``), built once."""
        if kind not in self._utc:
            start, end = getattr(self, kind + "_time")
            self._utc[kind] = ([_utc(t) for t in start], [_utc(t) for t in end])
        return self._utc[kind]

    # -- ObsPy objects -----------------------------------------------------

    @contextlib.contextmanager
    def reading(self) -> Generator[None]:
        """ObsPy's warning filter of ``_read_stationxml``."""
        with warnings.catch_warnings():
            if self.version == "1.0":
                warnings.filterwarnings(
                    "ignore",
                    "Setting Numerator/Denominator with a unit is deprecated.",
                    ObsPyDeprecationWarning,
                )
            yield

    def element(self, kind: str, index: int):
        """The lxml element of part ``index`` of ``kind``, inside its
        ancestors' start tags (for their namespace declarations)."""
        el = etree.fromstring(self.doc.fragment(kind, index))
        for _ in range({"root": 0, "network": 1, "station": 2, "channel": 3}[kind]):
            el = el[0]
        return el

    def network(self, index: int) -> Network:
        """A new ``Network`` object of network ``index`` (no stations)."""
        with self.reading():
            return _sxml._read_network(self.element("network", index), _ns, "network")

    def station(self, index: int) -> Station:
        """A new ``Station`` object of station ``index`` (no channels)."""
        with self.reading():
            return _sxml._read_station(self.element("station", index), _ns, "station")

    def channel(self, index: int) -> Channel:
        """The ``Channel`` object of channel ``index``, built once."""
        cha = self.channels.get(index)
        if cha is None:
            with self.lock:
                cha = self.channels.get(index)
                if cha is None:
                    with self.reading():
                        cha = _sxml._read_channel(
                            self.element("channel", index), _ns, "response"
                        )
                    self.channels[index] = cha
        return cha

    def numbers(self, index: int) -> Any:
        """Channel ``index`` as ObsPy's ``get_channel_metadata`` reads it:
        its object if it was handed out, else its codes, dates and numbers
        (no ObsPy object is made, which could be changed)."""
        if index in self.channels:
            return self.channels[index]
        start, end = self.utc("cha")
        values = {k: float(v[index]) for k, v in self.cha_numbers.items()}
        return _Node(
            code=self.cha_code[index],
            location_code=self.cha_location[index],
            start_date=start[index],
            end_date=end[index],
            **{k: None if np.isnan(v) else v for k, v in values.items()},
        )

    def header(self) -> dict:
        """The attributes ObsPy's reader gives the inventory itself."""
        root = self.element("root", 0)
        inv = obspy.Inventory(
            networks=[],
            source=root.find(_ns("Source")).text,
            sender=_sxml._tag2obj(root, _ns("Sender"), str),
            created=UTCDateTime(root.find(_ns("Created")).text),
            module=_sxml._tag2obj(root, _ns("Module"), str),
            module_uri=_sxml._tag2obj(root, _ns("ModuleURI"), str),
        )
        _sxml._read_extra(root, inv)
        state = dict(inv.__dict__)
        del state["_networks"]
        return state

    # -- channels as lookups see them --------------------------------------

    def codes(self, c: int) -> tuple[str, str, str, str]:
        """The SEED id of channel ``c`` (a handed-out channel's own codes)."""
        s = self.cha_station[c]
        cha = self.channels.get(c)
        loc, code = (
            (cha.location_code, cha.code)
            if cha is not None
            else (self.cha_location[c], self.cha_code[c])
        )
        return (self.net_code[self.sta_network[s]], self.sta_code[s], loc, code)

    def handed_with(self, key: tuple) -> list[int]:
        """The handed-out channels with the SEED id ``key`` (by their
        objects' codes), in document order."""
        if self._stations is None:
            stations: dict[tuple, list[int]] = {}
            for s, code in enumerate(self.sta_code):
                net = self.net_code[self.sta_network[s]]
                stations.setdefault((net, code), []).append(s)
            self._stations = stations
        net, sta, loc, code = key
        return [
            c
            for s in self._stations.get((net, sta), ())
            for c in range(*self.sta_channels[s])
            if (cha := self.channels.get(c)) is not None
            and cha.code == code
            and cha.location_code == loc
        ]

    def response(self, c: int) -> Any:
        """What ``remove_response`` evaluates for channel ``c``: the
        handed-out channel's response, the document's, or ObsPy's."""
        cha = self.channels.get(c)
        if cha is not None:
            return cha.response
        if self.compilable[c]:
            # (One object per channel, so that a stream of one channel
            # compiles it once.)
            if c not in self._rust:
                self._rust[c] = RustResponse(self, c)
            return self._rust[c]
        return self.channel(c).response


class _View:
    """The networks, stations and channels of an inventory: ``tree`` is
    ``((network, ((station, (channel, ...)), ...)), ...)`` (indices into
    the document), or ``None`` for the whole document."""

    def __init__(self, source: _Source, tree: tuple | None = None):
        self.source = source
        self._tree = tree
        self._members: set | None = None
        self.networks: list | None = None

    def tree(self) -> tuple:
        if self._tree is None:
            src = self.source
            self._tree = tuple(
                (
                    n,
                    tuple(
                        (s, tuple(range(*src.sta_channels[s])))
                        for s in range(*src.net_stations[n])
                    ),
                )
                for n in range(len(src.net_code))
            )
            self._members = None
        return self._tree

    def members(self) -> set | None:
        """The channels of the view (``None``: all of the document)."""
        if self._members is None and self._tree is not None:
            self._members = {c for _, sts in self._tree for _, cs in sts for c in cs}
        return self._members

    def materialize(self) -> list:
        """The ObsPy networks, built once (shared by shallow copies)."""
        with self.source.lock:
            return self._materialize()

    def _materialize(self) -> list:
        if self.networks is None:
            src = self.source
            networks = []
            for n, stations in self.tree():
                net = src.network(n)
                built = []
                for s, channels in stations:
                    sta = src.station(s)
                    sta.channels = [src.channel(c) for c in channels]
                    built.append(sta)
                net.stations = built
                networks.append(net)
            self.networks = networks
        return self.networks

    # -- the parts of the document -------------------------------------------

    def unchanged(self) -> bool:
        """Whether no channel of the view was handed out (and so may have
        been changed)."""
        members, handed = self.members(), self.source.channels
        return not handed or (members is not None and members.isdisjoint(handed))

    def kept(self) -> tuple[np.ndarray, ...]:
        """The indices of the networks, stations and channels of the view,
        as the Rust document takes them."""
        tree = self.tree()
        kept = (
            [n for n, _ in tree],
            [s for _, stations in tree for s, _ in stations],
            [c for _, stations in tree for _, channels in stations for c in channels],
        )
        return tuple(np.array(k, dtype=np.int64) for k in kept)

    # -- lookups -------------------------------------------------------------

    def candidates(self, seed_id: str, channel) -> Any:
        """What ObsPy's lookups read of an inventory to find the channels with
        the SEED id ``seed_id``, in inventory order: ``channel(c)`` for
        channel ``c``, inside its networks and stations (``_Node``)."""
        src = self.source
        net, sta, loc, cha = seed_id.split(".")
        wanted = self._with_codes((net, sta, loc, cha))
        net_start, net_end = src.utc("net")
        sta_start, sta_end = src.utc("sta")
        networks = []
        for n, stations in self.tree():
            if src.net_code[n] != net:
                continue
            kept = []
            for s, channels in stations:
                if src.sta_code[s] != sta:
                    continue
                found = [channel(c) for c in channels if c in wanted]
                station = _Node(code=sta, start_date=sta_start[s],
                                end_date=sta_end[s], channels=found)  # fmt: skip
                kept.append(station)
            networks.append(
                _Node(
                    code=net,
                    start_date=net_start[n],
                    end_date=net_end[n],
                    stations=kept,
                )
            )
        return types.SimpleNamespace(networks=networks)

    def finder(self, traces: list):
        """``find(i, key, t)``: the responses matching trace ``i`` (SEED id
        ``key``, start ``t``) in inventory order, as ``resolve`` in
        ``seis.inventory._compile`` matches them."""
        src = self.source
        fast = [
            i
            for i, tr in enumerate(traces)
            if tr.stats.starttime.precision == 6 and tr.id.count(".") == 3
        ]
        res = src.doc.lookup(
            [traces[i].id for i in fast], [traces[i].stats.starttime._ns for i in fast]
        )
        flat, offsets = res["channels"].tolist(), res["offsets"].tolist()
        members = self.members()
        rows = {
            i: [
                c
                for c in flat[offsets[k] : offsets[k + 1]]
                if (members is None or c in members) and c not in src.channels
            ]
            for k, i in enumerate(fast)
        }

        def matches(cha, t) -> bool:
            return cha.response is not None and (
                (cha.start_date is None or cha.start_date <= t)
                and (cha.end_date is None or cha.end_date >= t)
            )

        def find(i: int, key: tuple, t) -> list:
            if len(key) != 4:
                return []
            found = rows.get(i)
            if found is None:
                # Not at microsecond precision: by the objects themselves.
                found = [
                    c
                    for c in sorted(self._with_codes(key))
                    if matches(src.channel(c), t)
                ]
            else:
                # (Channels handed out since are matched by their objects.)
                handed = [
                    c
                    for c in src.handed_with(key)
                    if (members is None or c in members) and matches(src.channels[c], t)
                ]
                found = sorted({c for c in found if c not in src.channels} | {*handed})
            return [src.response(c) for c in found]

        return find

    def _with_codes(self, key: tuple) -> set:
        """The channels of the view with the SEED id ``key`` (a handed-out
        channel by its object's codes)."""
        src = self.source
        rust = src.doc.lookup([".".join(key)])["channels"].tolist()
        found = {c for c in rust if c not in src.channels}
        found.update(src.handed_with(key))
        members = self.members()
        return found if members is None else found & members


class _Node(types.SimpleNamespace):
    """A network or station as ObsPy's ``Network.get_response`` and
    ``get_channel_metadata`` read it (codes, dates and children; a
    channel's coordinates cannot be ``None``, so the station's are not
    read)."""

    get_response = Network.get_response
    get_channel_metadata = Network.get_channel_metadata


def _view(inv: Inventory) -> _View | None:
    """The inventory's document view, or ``None`` once it has networks
    (built by it or by a shallow copy sharing the view, whose networks it
    then shares, as shallow copies of ObsPy's inventories share theirs)."""
    d = inv.__dict__
    view = d.get("_lazy")
    if view is not None and view.networks is not None:
        d["_networks"] = view.networks
        d.pop("_lazy", None)
        return None
    return view


def _obspy_caller() -> bool:
    """Whether the method calling this was called from ObsPy's own code,
    which expects ObsPy's change in place."""
    name = sys._getframe(2).f_globals.get("__name__", "")
    return name == "obspy" or name.startswith("obspy.")


class Inventory(obspy.Inventory):
    """
    An `obspy.Inventory` whose networks may not be built yet.

    See `read_inventory()`. It is an `obspy.Inventory` in every respect; built
    from networks, it is an ordinary one, and it takes the constructor
    arguments of `obspy.Inventory`.
    """

    @property
    def networks(self) -> list:
        d = self.__dict__
        if "_networks" not in d:
            # (The view stays until its networks are built, for other
            # threads and if building them fails.)
            d["_networks"] = d["_lazy"].materialize()
            d.pop("_lazy", None)
        return d["_networks"]

    @networks.setter
    def networks(self, value) -> None:
        obspy.Inventory.networks.fset(self, value)
        self.__dict__.pop("_lazy", None)

    def __len__(self) -> int:
        view = _view(self)
        return super().__len__() if view is None else len(view.tree())

    # ObsPy's methods that add networks to the inventory return a new one,
    # as seis objects are immutable (ObsPy's own code still gets its change
    # in place).

    def _new(self) -> Inventory:
        """A copy of this inventory with its own list of networks (the
        networks themselves shared)."""
        new = copy.copy(self)
        new.networks = list(self.networks)
        return new

    def __iadd__(self, other):
        if _obspy_caller():
            return super().__iadd__(other)
        return obspy.Inventory.__iadd__(self._new(), other)

    def __add__(self, other):
        return obspy.Inventory.__iadd__(self._new(), other)

    def extend(self, network_list):
        """
        Return a new inventory with more networks.

        Unlike ObsPy's, it does not change this inventory. See
        `obspy.core.inventory.inventory.Inventory.extend()`.

        Parameters
        ----------
        network_list : obspy.Inventory or list of obspy.core.inventory.Network
            The networks to add.

        Returns
        -------
        Inventory
            A new inventory; this one is unchanged.
        """
        if _obspy_caller():
            super().extend(network_list)
            return self
        new = self._new()
        obspy.Inventory.extend(new, network_list)
        return new

    def get_contents(self) -> dict:
        view = _view(self)
        if view is None:
            return super().get_contents()
        src = view.source
        out: dict[str, list] = {"networks": [], "stations": [], "channels": []}
        for n, stations in view.tree():
            net = src.net_code[n]
            out["networks"].append(net)
            for s, channels in stations:
                site = src.sta_site[s]
                out["stations"].append(f"{net}.{src.sta_code[s]} ({site or ''})")
                out["channels"].extend(".".join(src.codes(c)) for c in channels)
        for v in out.values():
            v.sort()
        return out

    def select(
        self,
        network=None,
        station=None,
        location=None,
        channel=None,
        time=None,
        starttime=None,
        endtime=None,
        sampling_rate=None,
        keep_empty=False,
        minlatitude=None,
        maxlatitude=None,
        minlongitude=None,
        maxlongitude=None,
        latitude=None,
        longitude=None,
        minradius=None,
        maxradius=None,
    ) -> Inventory:
        view = _view(self)
        if view is None:
            return super().select(
                network, station, location, channel, time, starttime, endtime,
                sampling_rate, keep_empty, minlatitude, maxlatitude, minlongitude,
                maxlongitude, latitude, longitude, minradius, maxradius,
            )  # fmt: skip
        src = view.source
        times = any(t is not None for t in (time, starttime, endtime))
        geo: dict[str, Any] = dict(
            minlatitude=minlatitude, maxlatitude=maxlatitude,
            minlongitude=minlongitude, maxlongitude=maxlongitude,
            latitude=latitude, longitude=longitude, minradius=minradius,
            maxradius=maxradius,
        )  # fmt: skip
        geo_filter = any(v is not None for v in geo.values())
        matched: dict[tuple, bool] = {}

        def match(code: str, pattern) -> bool:
            # (ObsPy's test, once per distinct code and pattern.)
            key = (code, pattern)
            if key not in matched:
                matched[key] = fnmatch.fnmatch(code.upper(), pattern.upper())
            return matched[key]

        def active(kind: str, i: int) -> bool:
            start, end = src.utc(kind)
            return _Epoch(start[i], end[i]).is_active(
                time=time, starttime=starttime, endtime=endtime
            )

        def keep_channel(c: int) -> bool:
            cha: Any = src.channels.get(c)
            if cha is None:
                start, end = src.utc("cha") if times else (None, None)
                rate = src.cha_rate[c]
                cha = _Epoch(
                    start and start[c],
                    end and end[c],
                    src.cha_position[0][c],
                    src.cha_position[1][c],
                )
                cha.location_code = src.cha_location[c]
                cha.code = src.cha_code[c]
                cha.sample_rate = None if np.isnan(rate) else rate
            if location is not None and not match(cha.location_code, location):
                return False
            if channel is not None and not match(cha.code, channel):
                return False
            if sampling_rate is not None:
                if cha.sample_rate is None:
                    warnings.warn(
                        "Omitting channel that has no sampling rate specified.",
                        stacklevel=3,
                    )
                    return False
                if not np.allclose(
                    float(sampling_rate), cha.sample_rate, rtol=1e-5, atol=1e-8
                ):
                    return False
            if times and not cha.is_active(
                time=time, starttime=starttime, endtime=endtime
            ):
                return False
            return not geo_filter or inside_geobounds(cha, **geo)

        networks = []
        for n, stations in view.tree():
            if network is not None and not match(src.net_code[n], network):
                continue
            if times and not active("net", n):
                continue
            kept_stations = []
            for s, channels in stations:
                if station is not None and not match(src.sta_code[s], station):
                    continue
                if times and not active("sta", s):
                    continue
                if geo_filter and not inside_geobounds(
                    _Epoch(None, None, src.sta_position[0][s], src.sta_position[1][s]),
                    **geo,
                ):
                    continue
                kept = tuple(c for c in channels if keep_channel(c))
                if channels and not keep_empty and not kept:
                    continue
                kept_stations.append((s, kept))
            if stations and not keep_empty and not kept_stations:
                continue
            networks.append((n, tuple(kept_stations)))
        inv = copy.copy(self)
        inv.__dict__["_lazy"] = _View(src, tuple(networks))
        return inv

    def write(self, path_or_file_object, format, **kwargs):
        """
        Write the inventory to a file.

        An inventory read from StationXML by `seis.read_inventory()`, or a
        selection of it, is written as StationXML with everything the file
        has for its networks, stations and channels, as the file has it (the
        schema version included), with elements out of the schema's order put
        into it.

        ObsPy writes every other format, with options, and once the
        inventory's ObsPy objects were used, because they may have been
        changed: after iterating over the inventory, indexing, comparing or
        plotting it, or taking a response with ``get_response``. ObsPy's
        StationXML leaves out some of what a file has: gains and decimations
        of polynomial stages, elements of other namespaces inside sites,
        equipment, comments and stages, elements ObsPy does not read, and XML
        comments; its schema version is 1.2. To keep them, write before using
        the objects, or write a newly read inventory. Coordinates
        (``get_coordinates``, ``get_channel_metadata``,
        `seis.core.channel_table()`), selections and ``remove_response`` do
        not use the objects.

        Parameters
        ----------
        path_or_file_object : str, os.PathLike or file object
            A path or a binary file object. StationXML is written to a path
            atomically, and compressed by a ``.gz``, ``.bz2``, ``.xz`` or
            ``.zst`` suffix.
        format : str
            As in `obspy.core.inventory.inventory.Inventory.write()`
            (``"STATIONXML"``, ...).
        **kwargs
            Passed on to ObsPy's writer of the format.
        """
        if str(format).upper() != "STATIONXML":
            return super().write(path_or_file_object, format, **kwargs)
        data = None if kwargs else self._document()
        if data is None:
            buf = io.BytesIO()
            super().write(buf, format, **kwargs)
            data = buf.getvalue()
        write_bytes(path_or_file_object, data)

    def _document(self) -> bytes | None:
        """The StationXML file of the inventory, from the document it was read
        from; None if it was not read by seis, or if it, or a channel of it,
        may have been changed since."""
        view = _view(self)
        if view is None or not view.unchanged():
            return None
        src = view.source
        own = {k: v for k, v in self.__dict__.items() if k != "_lazy"}
        read = src.header()
        if own != read or _exact(own["created"]) != _exact(read["created"]):
            return None
        return src.doc.write(*view.kept())

    def get_response(self, seed_id, datetime):
        view = _view(self)
        if view is None or not isinstance(seed_id, str) or seed_id.count(".") != 3:
            return super().get_response(seed_id, datetime)
        partial = view.candidates(seed_id, view.source.channel)
        return obspy.Inventory.get_response(partial, seed_id, datetime)

    def get_channel_metadata(self, seed_id, datetime=None):
        view = _view(self)
        if view is None or not isinstance(seed_id, str) or seed_id.count(".") != 3:
            return super().get_channel_metadata(seed_id, datetime)
        partial = view.candidates(seed_id, view.source.numbers)
        return obspy.Inventory.get_channel_metadata(partial, seed_id, datetime)

    def _channel_table(self) -> pd.DataFrame | None:
        """`seis.core.channel_table()` of the inventory from the document, or
        None if its ObsPy objects are to be used."""
        view = _view(self)
        if view is None or not view.unchanged():
            return None
        return document_table(view.source.frames, view.kept())


def wrap(inv: obspy.Inventory) -> Inventory:
    """``inv`` as a seis `Inventory` (sharing its networks)."""
    if isinstance(inv, Inventory):
        return inv
    new = Inventory.__new__(Inventory)
    new.__dict__.update(inv.__dict__)
    return new


def _from_bytes(data: bytes, detect: bool) -> Inventory:
    """The lazy inventory of the StationXML document ``data`` (an
    exception where ObsPy must read it; ``ValueError`` names the reason)."""
    if UTCDateTime.DEFAULT_PRECISION != 6:
        # (Lookups compare dates at microseconds, as ObsPy's objects do at
        # their default precision.)
        raise ValueError("UTCDateTime.DEFAULT_PRECISION is not 6")
    source = _Source(data)
    if source.doc.not_uris:
        raise ValueError("an identifier is not a URI (ObsPy warns)")
    if detect and source.version is None:
        # (ObsPy's format detection does not take it for StationXML.)
        raise ValueError("no schemaVersion: not detected as StationXML")
    for text in source.doc.checked_times():
        UTCDateTime(text)
    state = source.header()
    if detect and source.version not in _READABLE:
        warnings.warn(
            f"The StationXML file has version {source.version}, ObsPy can read "
            f"versions ({', '.join(_READABLE)}). Proceed with caution.",
            stacklevel=3,
        )
    warn_dropped(source.doc, 3)
    inv = Inventory.__new__(Inventory)
    inv.__dict__["_lazy"] = _View(source)
    inv.__dict__.update(state)
    return inv


def _input(obj) -> tuple[bytes | None, Any]:
    """The (decompressed) bytes of ``obj`` if seis reads it, and what to give
    ObsPy otherwise."""
    data, fallback = _raw(obj)
    compression = None if data is None else compression_of(data)
    if data is None or compression is None:
        return data, fallback
    name = obj if isinstance(obj, str | PurePath) else f"<{type(obj).__name__}>"
    data = decompress(data, compression, str(name))
    if compression in ("gzip", "bz2") and isinstance(fallback, str):
        return data, fallback  # (ObsPy decompresses these, archives included)
    return data, io.BytesIO(data)


def _raw(obj) -> tuple[bytes | None, Any]:
    """The bytes of ``obj``, None if ObsPy must read it, and what to give
    ObsPy."""
    if isinstance(obj, PurePath):
        obj = str(obj)
    if isinstance(obj, str):
        if "://" in obj[:10]:
            return None, obj
        paths = sorted(glob.glob(obj))
        if len(paths) != 1:
            return None, obj
        try:
            with open(paths[0], "rb") as f:
                return f.read(), obj
        except OSError:
            return None, obj
    if isinstance(obj, bytes):
        xml = obj.strip().startswith(b"<") or compression_of(obj) is not None
        return (obj, obj) if xml else (None, obj)
    try:
        position = obj.tell()
        # (lxml reads a file object with ``getvalue`` at its start, such as
        # ``BytesIO``, without moving it.)
        data = (
            obj.getvalue() if position == 0 and hasattr(obj, "getvalue") else obj.read()
        )
    except Exception:
        return None, obj
    if not isinstance(data, bytes):
        obj.seek(position)
        return None, obj
    return data, io.BytesIO(data)


def read_inventory(
    path_or_file_object=None, format=None, level="response", *args, **kwargs
) -> Inventory:
    """
    Read an inventory as ``obspy.read_inventory`` does, as a seis `Inventory`.

    FDSN StationXML (1.0 to 1.2, at the default ``level="response"``)
    from a file name, path, ``bytes`` or binary file object, also compressed
    (gzip, bzip2, xz or zstd), is read by seis's Rust reader into a lazy
    inventory: ObsPy's objects are built when first used, and
    ``remove_response`` evaluates responses without them. Everything else
    (other formats and levels, URLs, several files, archives, and the
    documents the Rust reader leaves to ObsPy) is read by ObsPy. The result
    equals ``obspy.read_inventory``'s; see the inventory guide for the few
    differences.

    Parameters
    ----------
    path_or_file_object : str, pathlib.Path, bytes or file-like object, optional
        A file name or URL (wildcards allowed), a path, ``bytes`` or an open
        file object. Without it ObsPy's example inventory is returned.
    format : str, optional
        Format of the file (e.g. ``"STATIONXML"``); detected when not given.
    level : str, default "response"
        Level of detail to read: ``"response"``, ``"channel"``, ``"station"``
        or ``"network"``. Lower levels can be much faster to read for some
        formats (they are read by ObsPy).
    *args
        Passed on to ``obspy.read_inventory`` (the input is then read by
        ObsPy).
    **kwargs
        Passed on to ``obspy.read_inventory`` and its format plugins (the
        input is then read by ObsPy).

    Returns
    -------
    Inventory
        The inventory.
    """
    strict = kwargs.pop("_strict", False)
    data = fallback = None
    if (
        not args
        and not kwargs
        and level == "response"
        and (
            format is None
            or (isinstance(format, str) and format.upper() == "STATIONXML")
        )
        and path_or_file_object is not None
    ):
        data, fallback = _input(path_or_file_object)
    if data is not None:
        try:
            return _from_bytes(data, detect=format is None)
        except Exception:
            if strict:
                raise
        path_or_file_object = fallback
    elif strict:
        raise ValueError("not read by seis's StationXML reader")
    return wrap(
        obspy.read_inventory(path_or_file_object, format, level, *args, **kwargs)
    )
