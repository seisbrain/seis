"""
HASH v1.2's own input files, the formats of its sample drivers
(``vendor/hash`` in the seis repository), parsed in Rust.

- `read_fpfit_phase()`: hash_driver1's phase cards with rays
  (``north1.phase``);
- `read_scedc_phase()`: the phase cards of hash_driver2 and
  hash_driver3 (``north2.phase``);
- `read_amplitudes()`: hash_driver3's amplitudes (``north3.amp``);
- `read_corrections()`: GET_COR's S/P ratio corrections
  (``north3.statcor``);
- `read_reversals()`: CHECK_POL's polarity reversals
  (``scsn.reverse``), applied with `apply_reversals()`;
- `read_stations()`: GETSTAT_TRI's stations (``scsn.stations``);
- `read_stations_5char()`: GETSTAT_SCSN's stations with 5-character
  codes (``scsn.stations_5char``);
- `read_velocity()`: MK_TABLE's velocity profiles (``vz.socal``).

Each reader takes a ``path`` (a path, ``bytes`` or a file object,
compressed or not) or ``text=``, and returns the file as it holds it
(raw): DataFrames of its rows, whose columns its docstring lists. Text
that is not the format raises ``ValueError`` naming the line. The tables
ready for `seis.source.hash.focal_mechanisms()` come from `seis.io`'s
kind-level readers (below).

Columns are where the drivers' Fortran FORMAT statements read them, which
differs from the HASH manual's tables in places (the manual puts the
takeoff angle of ``north1.phase`` in columns 66-68 and the azimuth in
79-81; hash_driver1 reads 63-65 and 76-78, as the sample cards have them).
Numbers read as Fortran reads them: blanks inside a field are ignored, and
a field without a decimal point has the format's implied decimals
(``1550`` in an ``f4.2`` field is 15.50). A blank measurement is NaN
(HASH reads it as 0); blank parts of an origin time, latitude or longitude
are 0, as in HASH.

Units follow seis (SI base units; the files' km are converted): depths,
elevations and distances in m, velocities in m/s, times as
``datetime64[ns]`` in tables, angles in degrees (takeoff angles from the
downward vertical, azimuths clockwise from north; an arrival's
``distance`` in degrees, as QuakeML has it).

Kinds (`seis.io.formats()`): `seis.io.read_events()` reads the phase files
(``hash.fpfit_phase``, ``hash.scedc_phase``) as event tables with their
picks and rays, `seis.io.read_stations()` the station files
(``hash.stations``, ``hash.stations_5char``) as channel tables and
`seis.io.read_velocity_model()` a velocity file (``hash.velocity``, with
``vp_vs_ratio=``) as a 1D model, each recognized by its content. The amplitude,
correction and reversal files are no kind of their own and are read only
here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis._seis import common as _common
from seis._seis import hash as _hash
from seis.core import tables as T
from seis.core.geo import metres_to_degrees
from seis.core.stations import channel_table
from seis.core.velocity import layered_model
from seis.io._format import Format
from seis.io._source import PREFIX, Source, open_source

__all__ = [
    "apply_reversals",
    "read_amplitudes",
    "read_corrections",
    "read_fpfit_phase",
    "read_reversals",
    "read_scedc_phase",
    "read_stations",
    "read_stations_5char",
    "read_velocity",
]

_POLARITY = np.array(["negative", "", "positive"], dtype=object)  # by code + 1
_ONSET = np.array(["", "impulsive", "emergent"], dtype=object)  # by code


def _parse(parser, src: Source) -> dict:
    try:
        return parser(src.text())
    except ValueError as e:
        raise ValueError(f"{src.name}: {e}") from e


def _text(values) -> pd.api.extensions.ExtensionArray:
    return pd.array(values, dtype="str")


def _times(ns) -> np.ndarray:
    return np.asarray(ns, dtype=np.int64).view("datetime64[ns]")


def _phase(src: Source, parser) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = _parse(parser, src)
    e, c = d["events"], d["cards"]
    ids = _text(e["event_id"])
    events = pd.DataFrame(
        {
            "event_id": ids,
            "time": _times(e["time"]),
            "latitude": e["latitude"],
            "longitude": e["longitude"],
            "depth": e["depth"],
            "magnitude": e["magnitude"],
            "horizontal_uncertainty": e["horizontal_uncertainty"],
            "vertical_uncertainty": e["vertical_uncertainty"],
        }
    )
    n = len(c["event"])
    card_ids = np.asarray(ids, dtype=object)[c["event"]] if n else []
    fpfit = "network" not in c
    blank = np.full(n, "", dtype=object)
    picks = pd.DataFrame(
        {
            "event_id": _text(card_ids),
            "resource_id": _text(
                [f"smi:local/seis/hash/pick/{e}/{k}" for k, e in enumerate(card_ids)]
            ),
            "network": _text(blank if fpfit else c["network"]),
            "station": _text(c["station"]),
            "location": _text(blank),
            "channel": _text(blank if fpfit else c["channel"]),
            "phase_hint": _text(np.full(n, "P", dtype=object)),
            "polarity": _text(_POLARITY[c["polarity"] + 1]),
            "onset": _text(_ONSET[c["onset"]]),
        }
    )
    if fpfit:
        for col, key in (
            ("weight", "weight"),
            ("epicentral_distance", "distance"),
            ("takeoff", "takeoff"),
            ("azimuth", "azimuth"),
            ("takeoff_uncertainty", "takeoff_uncertainty"),
            ("azimuth_uncertainty", "azimuth_uncertainty"),
        ):
            picks[col] = c[key]
    return events, picks


def read_fpfit_phase(path=None, *, text=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read hash_driver1's FPFIT-like phase file (HASH's ``north1.phase``) as
    written: event lines, each followed by its polarity cards with the ray of each
    and a trailer line whose station columns are blank.

    Event line: year (2 digits; below 50 is 20xx) 1-2, month 3-4, day 5-6,
    hour 7-8, minute 9-10, second 11-14 (``f4.2``), latitude degrees 15-16,
    ``S`` 17, minutes 18-21, longitude degrees 22-24, ``E`` 25, minutes
    26-29, depth (km) 30-34, magnitude 35-36 (``f2.1``), horizontal and
    vertical uncertainty (km) 81-84 and 85-88, event id 123-138. Card:
    station 1-4, polarity 7, weight 8 (0 impulsive, 1 emergent; HASH skips
    the others), distance (km) 59-62, takeoff angle 63-65, azimuth 76-78,
    takeoff and azimuth uncertainties 80-82 and 84-86.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The contents as text, instead of ``path``.

    Returns
    -------
    events : pandas.DataFrame
        One row per event line, in file order, in the columns of an obsplus
        ``events_to_df`` table: ``event_id`` (text), ``time``
        (``datetime64[ns]``, UTC), ``latitude``, ``longitude`` (degrees,
        east positive; the files' longitudes are west unless marked
        ``E``), ``depth`` (m), ``magnitude`` (NaN if blank),
        ``horizontal_uncertainty`` and ``vertical_uncertainty`` (m; NaN if
        blank, and 0 means unknown, as in HASH).
    picks : pandas.DataFrame
        One row per card, in file order, in the columns of the seis picks
        table (`seis.core.tables.SCHEMAS`): ``event_id``, ``resource_id``
        (``smi:local/seis/hash/pick/<event_id>/<row>``), ``network``, ``station``,
        ``location`` and ``channel`` (empty but the station: the cards do
        not say), ``phase_hint`` (``P``), ``polarity`` (``positive`` for
        ``U``, ``u``, ``+``, ``negative`` for ``D``, ``d``, ``-``, else
        empty, which HASH skips) and ``onset`` (``impulsive`` or
        ``emergent`` by the weight, else empty); then ``weight`` (the
        quality digit), ``epicentral_distance`` (m; an arrival's
        ``distance`` is in degrees), ``takeoff`` (degrees from the
        downward vertical, as FPFIT writes it; HASH uses ``180 -
        takeoff``), ``azimuth`` (degrees), and ``takeoff_uncertainty`` and
        ``azimuth_uncertainty`` (degrees; NaN if blank, where HASH uses 0,
        no perturbation).

    Raises
    ------
    ValueError
        If a line is not in the format (the message names the line and the
        columns).
    """
    return _phase(open_source(path, text=text), _hash.parse_fpfit_phase)


def read_scedc_phase(path=None, *, text=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read the SCEDC phase file of hash_driver2 and hash_driver3 (HASH's
    ``north2.phase``) as written: event lines, each followed by its polarity cards and
    a trailer line whose station columns are blank.

    Event line: year 1-4, month 5-6, day 7-8, hour 9-10, minute 11-12,
    second 13-17, latitude degrees 18-19, ``S`` 20, minutes 21-25,
    longitude degrees 26-28, ``E`` 29, minutes 30-34, depth (km) 35-39,
    horizontal and vertical uncertainty (km) 89-93 and 95-99, magnitude
    140-143, event id 150-165. Card: station 1-4, network 6-7, channel
    10-12, onset 14 (``I`` or ``E``), polarity 16.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The contents as text, instead of ``path``.

    Returns
    -------
    events : pandas.DataFrame
        As for `read_fpfit_phase()`.
    picks : pandas.DataFrame
        The first nine columns of `read_fpfit_phase()`'s picks, with
        the cards' ``network`` and ``channel``, and the ``onset`` of the
        card (hash_driver2 weighs a pick that is not ``impulsive`` as
        emergent; hash_driver3 uses impulsive ones only).

    Raises
    ------
    ValueError
        If a line is not in the format (the message names the line and the
        columns).
    """
    return _phase(open_source(path, text=text), _hash.parse_scedc_phase)


def read_amplitudes(path=None, *, text=None) -> pd.DataFrame:
    """
    Read hash_driver3's amplitude file (HASH's ``north3.amp``) as written: a line
    ``<event id> <number of lines>`` (free format), then that many lines of
    station 1-4, channel 6-8, network 10-11, P noise 29-38, S noise 40-49,
    P amplitude 51-60 and S amplitude 62-71 (the manual's table swaps the
    channel and network, and the S noise and P amplitude; these are the
    columns hash_driver3 reads, which make its signal-to-noise ratios
    ``|P| / P noise`` and ``S / S noise``).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The contents as text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        One row per amplitude line: ``event_id`` (the header's text;
        hash_driver3 compares it with the phase file's id as an integer,
        so ``0001234`` there is ``1234`` here), ``station``, ``channel``,
        ``network``, ``p_noise``, ``s_noise``, ``p_amplitude`` (signed) and
        ``s_amplitude`` (the units of the file; HASH uses only their
        ratios).

    Notes
    -----
    hash_driver3 makes an S/P ratio of a line when ``|p_amplitude|`` and
    ``s_amplitude`` are at least its ``ratmin`` times their noise and the
    station has a correction (`read_corrections()`): ``log10(
    s_amplitude / |p_amplitude|) - correction``. The ``sp_ratio`` of
    `seis.source.hash.focal_mechanisms()` is 10 to the power of that.

    Raises
    ------
    ValueError
        If a line is not in the format (the message names the line and the
        columns).
    """
    d = _parse(_hash.parse_amplitudes, open_source(path, text=text))
    return pd.DataFrame(
        {k: _text(v) if k in _TEXT else v for k, v in d.items()}, columns=list(d)
    )


_TEXT = {"event_id", "network", "station", "channel"}


def read_corrections(path=None, *, text=None) -> pd.DataFrame:
    """
    Read a station correction file of log10 S/P ratios (HASH's
    ``north3.statcor``) as written: station 1-4, channel 7-9, network 11-12 and
    correction 14-20 (``f7.4``), the columns of GET_COR's comment and of
    the sample file (its FORMAT statement reads one column to the left,
    which drops the correction's last digit: PORTING.md of ``seis-hash``).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The contents as text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        ``station``, ``channel``, ``network`` and ``correction``, which
        hash_driver3 subtracts from log10(S/P). GET_COR matches a ratio's
        station and the first two letters of its channel, ``V`` and ``E``
        alike in the first, whatever the network (``XX`` in the sample).

    Raises
    ------
    ValueError
        If a line is not in the format (the message names the line and the
        columns).
    """
    d = _parse(_hash.parse_corrections, open_source(path, text=text))
    return pd.DataFrame(
        {k: _text(v) if k in _TEXT else v for k, v in d.items()}, columns=list(d)
    )


def read_reversals(path=None, *, text=None) -> pd.DataFrame:
    """
    Read CHECK_POL's station polarity reversal file (HASH's
    ``scsn.reverse``) as written: station 1-4, first day 6-13 and last day 15-22
    (``YYYYMMDD``; 0 or blank for an open start or end).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The contents as text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        ``station``, ``start`` and ``end`` (``datetime64[ns]`` at the
        start of the day; NaT for an open one). HASH reverses the polarity
        of a pick at ``station`` (any network) when its event's date is
        from ``start`` to ``end``, both days included.

    Raises
    ------
    ValueError
        If a line is not in the format (the message names the line and the
        columns).
    """
    d = _parse(_hash.parse_reversals, open_source(path, text=text))
    return pd.DataFrame(
        {
            "station": _text(d["station"]),
            "start": _times(d["start"]),
            "end": _times(d["end"]),
        }
    )


def _station_table(d: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {k: _text(v) if k in _TEXT else v for k, v in d.items()}, columns=list(d)
    )


def read_stations(path=None, *, text=None) -> pd.DataFrame:
    """
    Read GETSTAT_TRI's station list (HASH's ``scsn.stations``) as written: station
    1-4, channel 6-8, latitude 42-50, longitude 52-61, elevation (m) 63-67
    and network 91-92.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The contents as text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        ``network``, ``station``, ``channel``, ``latitude``, ``longitude``
        (degrees) and ``elevation`` (m), one row per line in file order.
        `seis.io.read_stations()` gives the channel table.

    Raises
    ------
    ValueError
        If a line is not in the format (the message names the line and the
        columns).
    """
    return _station_table(_parse(_hash.parse_stations, open_source(path, text=text)))


def read_stations_5char(path=None, *, text=None) -> pd.DataFrame:
    """
    Read GETSTAT_SCSN's station list of hash_driver4 (HASH's
    ``scsn.stations_5char``) as written: network 1-2, station 5-9, channel 11-13,
    latitude 51-59, longitude 61-70 and elevation (m) 72-76 (the columns of
    its FORMAT statement; its comment's are 10 to the right).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The contents as text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        The columns of `read_stations()`.

    Raises
    ------
    ValueError
        If a line is not in the format (the message names the line and the
        columns).
    """
    return _station_table(
        _parse(_hash.parse_stations_5char, open_source(path, text=text))
    )


def read_velocity(path=None, *, text=None) -> pd.DataFrame:
    """
    Read MK_TABLE's velocity file (HASH's ``vz.socal`` and the others) as
    written: a depth and a P velocity per line, free format (km and km/s, read as m
    and m/s).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The contents as text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        ``depth`` and ``vp``: the points of a profile between which HASH
        interpolates (an interface is two points at one depth).
        `seis.io.read_velocity_model()` (``vp_vs_ratio=``) gives a 1D model
        of constant layers.

    Raises
    ------
    ValueError
        If a line is not in the format (the message names the line and the
        columns).
    """
    d = _parse(_hash.parse_velocity, open_source(path, text=text))
    return pd.DataFrame({"depth": d["depth"], "vp": d["vp"]})


_SWAP = {"positive": "negative", "negative": "positive"}


def apply_reversals(
    picks: pd.DataFrame, events: pd.DataFrame, reversals: pd.DataFrame
) -> pd.DataFrame:
    """
    The picks of a phase file with the polarity reversals of a reversal
    file applied, as HASH's CHECK_POL applies them: a ``positive`` or
    ``negative`` pick at a station of ``reversals`` (any network) is
    swapped when its event's date (UTC) is from ``start`` to ``end``, both
    days included (NaT: open), in one of the station's rows.

    Parameters
    ----------
    picks, events : pandas.DataFrame
        A phase file's tables (`read_fpfit_phase()`,
        `read_scedc_phase()`); picks find their event by ``event_id``
        (``ValueError`` if events of different dates share one).
    reversals : pandas.DataFrame
        `read_reversals()`.

    Returns
    -------
    pandas.DataFrame
        A copy of ``picks`` with the reversed polarities.
    """
    days = events.assign(day=events["time"].dt.floor("D"))
    dates = days.groupby("event_id")["day"].nunique()
    shared = dates[dates > 1].index.tolist()
    if shared:
        raise ValueError(
            "events of different dates share an id, so their picks cannot be "
            f"told apart: {shared[:5]}"
        )
    day = picks["event_id"].map(
        days.drop_duplicates("event_id").set_index("event_id")["day"]
    )
    day = day.to_numpy()
    rows = pd.DataFrame(
        {"row": np.arange(len(picks)), "station": picks["station"].to_numpy()}
    )
    hit = rows.merge(reversals, on="station")
    when = day[hit["row"].to_numpy()]
    start, end = hit["start"], hit["end"]
    inside = (start.isna().to_numpy() | (when >= start.to_numpy())) & (
        end.isna().to_numpy() | (when <= end.to_numpy())
    )
    flip = np.unique(hit["row"].to_numpy()[inside])
    out = picks.copy()
    column = out.columns.get_loc("polarity")
    out.iloc[flip, column] = [_SWAP.get(p, p) for p in out["polarity"].iloc[flip]]
    return out


# ------------------------------------------------------------------ kinds


def _event_tables(events: pd.DataFrame, picks: pd.DataFrame) -> T.EventTables:
    """A phase file's tables, whose uncertainties of 0 mean unknown."""
    names = ["horizontal_uncertainty", "vertical_uncertainty"]
    events[names] = events[names].where(events[names] > 0)
    return T.to_tables({"events": events, "picks": picks})


def _fpfit_tables(src: Source) -> T.EventTables:
    """Events of an FPFIT phase file, their picks and the arrivals that
    hold the rays. Picks of a weight above 1, which hash_driver1 skips,
    are ``undecidable``. An uncertainty of 0 (HASH: no perturbation) is missing."""
    events, picks = _phase(src, _hash.parse_fpfit_phase)
    picks.loc[picks["weight"] > 1, "polarity"] = "undecidable"
    base = _event_tables(events, picks)
    origin = base.origins.set_index("event_id")["resource_id"]
    arrivals = pd.DataFrame(
        {
            "event_id": picks["event_id"],
            "origin_id": origin.reindex(picks["event_id"]).to_numpy(),
            "pick_id": picks["resource_id"],
            "phase": "P",
            "azimuth": picks["azimuth"],
            "distance": metres_to_degrees(picks["epicentral_distance"].to_numpy()),
            "takeoff_angle": picks["takeoff"],
            "takeoff_angle_uncertainty": picks["takeoff_uncertainty"].where(
                picks["takeoff_uncertainty"] > 0
            ),
        }
    )
    return T.to_tables(base.as_dict() | {"arrivals": arrivals})


def _scedc_tables(src: Source) -> T.EventTables:
    return _event_tables(*_phase(src, _hash.parse_scedc_phase))


def _events_reader(tables):
    def read(src: Source, kind: str):
        return tables(src)

    return read


def _read_stations(parser):
    def read(src: Source, kind: str) -> pd.DataFrame:
        table = _station_table(_parse(parser, src))
        return channel_table(table.assign(location=""))

    return read


def _layers(depth: np.ndarray, vp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Constant layers of a profile HASH interpolates between points: one
    layer per pair of points at different depths, at their mean velocity
    (the mean over the layer of a linear profile), and the last point's
    velocity as the half-space; two points at one depth are an interface.
    """
    if len(depth) == 0:
        raise ValueError("no velocity points")
    if np.any(np.diff(depth) < 0):
        raise ValueError("the depths of a velocity profile must not decrease")
    if np.any(vp <= 0):
        raise ValueError("the velocities of a profile must be positive")
    thick = np.diff(depth) > 0
    tops = np.append(depth[:-1][thick], depth[-1])
    vps = np.append(((vp[:-1] + vp[1:]) / 2.0)[thick], vp[-1])
    return tops, vps


def _read_velocity(src: Source, kind: str, vp_vs_ratio=None) -> pd.DataFrame:
    if vp_vs_ratio is None:
        raise ValueError(
            f"{src.name}: a HASH velocity file holds P velocities only; give "
            "vp_vs_ratio= (S = P / vp_vs_ratio) to seis.io.read_velocity_model"
        )
    d = _parse(_hash.parse_velocity, src)
    try:
        ratio = float(vp_vs_ratio)
    except (TypeError, ValueError):
        raise ValueError(
            f"{src.name}: vp_vs_ratio must be a number, got {vp_vs_ratio!r}"
        ) from None
    try:
        tops, vp = _layers(d["depth"], d["vp"])
        return layered_model(tops, vp, vp / ratio, name="hash")
    except ValueError as e:
        raise ValueError(f"{src.name}: {e}") from e


def _head(src: Source) -> str | None:
    """The start of the content as text, cut at its last line end when the
    prefix may not hold all of it; None for binary content."""
    head = src.prefix()
    if b"\x00" in head:
        return None
    if len(head) >= PREFIX:
        head = head[: max(head.rfind(b"\n"), head.rfind(b"\r")) + 1]
    return _common.decode_text(head)


def _sniffer(parser, check, layout=None):
    """A sniffer: the start of the content parses, ``check`` is true of the
    result and ``layout`` (if given) of the text."""

    def sniff(src: Source, kind: str | None) -> bool:
        text = _head(src)
        if not text or (layout is not None and not layout(text)):
            return False
        try:
            d = parser(text)
        except ValueError:
            return False
        return bool(check(d))

    return sniff


def _phase_like(d: dict) -> bool:
    """Events with ids (the last columns of an event line), and cards."""
    ids = d["events"]["event_id"].to_pylist()
    return len(ids) > 0 and all(ids) and len(d["cards"]["station"]) > 0


def _separated(columns: tuple[int, ...], cards_only: bool):
    """A check of the text: the given columns (1-based; FORMAT ``x`` skips)
    are blank on every line, or on every card of a phase file, where an
    event line is followed by cards up to a line of blank columns 1-4."""

    def check(text: str) -> bool:
        in_event = False
        for line in text.splitlines():
            if not line.strip():
                in_event = False if cards_only else in_event
                continue
            if cards_only and not in_event:
                in_event = True  # an event line
                continue
            if cards_only and not line[:4].strip():
                in_event = False  # the trailer
                continue
            if any(line[c - 1 : c].strip() for c in columns):
                return False
        return True

    return check


def _located(d: dict) -> bool:
    """Every station has a latitude and longitude on the globe."""
    lat, lon = d["latitude"], d["longitude"]
    return bool(
        len(lat) and np.all(np.abs(lat) <= 90.0) and np.all(np.abs(lon) <= 360.0)
    )


def _two_numbers(text: str) -> bool:
    """Every line holds two numbers, as a HASH velocity file does (GrowClust's
    vzmodel, ``growclust.vzmodel``, has three or more a line)."""
    return all(
        len(line.replace(",", " ").split()) == 2
        for line in text.splitlines()
        if line.strip()
    )


def _sniff_velocity(src: Source, kind: str | None) -> bool:
    text = _head(src)
    if not text or not _two_numbers(text):
        return False
    try:
        return len(_hash.parse_velocity(text)["depth"]) > 1
    except ValueError:
        return False


#: The HASH formats of `seis.io`'s kind-level readers.
_FORMATS = (
    Format(
        name="hash.fpfit_phase",
        module="seis.source.hash.io",
        description="HASH hash_driver1 phase cards with rays (north1.phase)",
        reads=("events",),
        writes=(),
        read=_events_reader(_fpfit_tables),
        sniff=_sniffer(_hash.parse_fpfit_phase, _phase_like),
    ),
    Format(
        name="hash.scedc_phase",
        module="seis.source.hash.io",
        description="HASH hash_driver2/3 SCEDC phase cards (north2.phase)",
        reads=("events",),
        writes=(),
        read=_events_reader(_scedc_tables),
        sniff=_sniffer(
            _hash.parse_scedc_phase, _phase_like, _separated((5, 8, 9, 13, 15), True)
        ),
    ),
    Format(
        name="hash.stations",
        module="seis.source.hash.io",
        description="HASH GETSTAT_TRI station list (scsn.stations)",
        reads=("stations",),
        writes=(),
        read=_read_stations(_hash.parse_stations),
        sniff=_sniffer(_hash.parse_stations, _located, _separated((5,), False)),
    ),
    Format(
        name="hash.stations_5char",
        module="seis.source.hash.io",
        description="HASH GETSTAT_SCSN station list, 5-character codes "
        "(scsn.stations_5char)",
        reads=("stations",),
        writes=(),
        read=_read_stations(_hash.parse_stations_5char),
        sniff=_sniffer(
            _hash.parse_stations_5char, _located, _separated((3, 4, 10), False)
        ),
    ),
    Format(
        name="hash.velocity",
        module="seis.source.hash.io",
        description="HASH velocity profile, depth and P velocity (vz.socal; "
        "needs vp_vs_ratio=)",
        reads=("velocity_model",),
        writes=(),
        read=_read_velocity,
        sniff=_sniff_velocity,
        read_options=("vp_vs_ratio",),
    ),
)
