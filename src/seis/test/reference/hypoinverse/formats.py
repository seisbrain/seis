"""Hypoinverse file formats: station (#2), CRH crust model, Y2000 archive."""

from __future__ import annotations

from dataclasses import dataclass

from obspy import UTCDateTime

from seis.core.earth import LayeredModel, ModelLike, to_model
from seis.locate.hypoinverse import io
from seis.test.reference.hypoinverse._fortran import implied


def _check_code(value: str, width: int, what: str) -> str:
    if len(value) > width:
        raise ValueError(
            f"Hypoinverse {what} codes have at most {width} characters: {value!r}"
        )
    return value


def location_code(loc: str) -> str:
    """Hypoinverse writes empty SEED location codes as '--'."""
    return loc if loc else "--"


def _lat_lon_fields(lat: float, lon: float, min_width: int, min_dec: int):
    lat_hemi = "S" if lat < 0 else " "
    lon_hemi = "E" if lon >= 0 else "W"
    alat, alon = abs(lat), abs(lon)
    lat_deg, lon_deg = int(alat), int(alon)
    lat_min = (alat - lat_deg) * 60.0
    lon_min = (alon - lon_deg) * 60.0
    # rounding can produce 60.00 minutes
    if round(lat_min, min_dec) >= 60.0:
        lat_deg, lat_min = lat_deg + 1, 0.0
    if round(lon_min, min_dec) >= 60.0:
        lon_deg, lon_min = lon_deg + 1, 0.0
    return lat_deg, lat_hemi, lat_min, lon_deg, lon_hemi, lon_min


def station_line(
    station: str,
    network: str,
    channel: str,
    location: str,
    latitude: float,
    longitude: float,
    elevation: float,
    delays: tuple[float, float] = (0.0, 0.0),
) -> str:
    """Return a line of Hypoinverse station format #2, with the P delays
    (s) of delay sets 1 and 2 (the delays of crust models 1 and 2);
    ``ValueError`` for a delay its ``F5.2`` fields cannot hold."""
    for d in delays:
        if len(f"{d:5.2f}") > 5:
            raise ValueError(
                f"Hypoinverse's station file holds delays of -9.99 to 99.99 s, "
                f"not {d:g}"
            )
    _check_code(station, 5, "station")
    _check_code(network, 2, "network")
    _check_code(channel, 3, "channel")
    _check_code(location, 2, "location")
    lat_deg, lat_hemi, lat_min, lon_deg, lon_hemi, lon_min = _lat_lon_fields(
        latitude, longitude, 7, 4
    )
    elev = round(float(elevation))
    neg = " "
    if elev < -999:
        elev, neg = abs(elev), "-"
    return (
        f"{station:<5s} {network:<2s} {' '}{channel:<3s}  "
        f"{lat_deg:2d} {lat_min:7.4f}{lat_hemi}"
        f"{lon_deg:3d} {lon_min:7.4f}{lon_hemi}"
        f"{elev:4d}"
        f"{0.0:3.1f}  "
        "  "
        f"{delays[0]:5.2f} {delays[1]:5.2f} {0.0:5.2f} {0.0:5.2f} 0{1.0:6.2f}"
        f"{location_code(location):2s}{channel:<3s}{neg}"
    )


#: The most layers Hypoinverse 1.41 reads from a CRH file (``NLYR`` in
#: ``common.inc``; ``hycrh.for`` ignores the lines after them).
MAX_CRH_LAYERS = 20


def write_crh(path, model: ModelLike, phase: str = "P") -> None:
    """The CRH file of `seis.locate.hypoinverse.io.write_crh()`; ``ValueError``
    for more layers than Hypoinverse reads."""
    model = to_model(model)  # (which io.write_crh() refuses if not of layers)
    n = len(model.to_frame()) if isinstance(model, LayeredModel) else 0
    if n > MAX_CRH_LAYERS:
        raise ValueError(
            f"Hypoinverse reads at most {MAX_CRH_LAYERS} CRH layers and ignores the "
            f"rest; the model has {n}"
        )
    io.write_crh(model, path, phase=phase)


def _base_minute(time: UTCDateTime) -> UTCDateTime:
    return UTCDateTime(time.year, time.month, time.day, time.hour, time.minute)


@dataclass
class PhaseLine:
    """P and/or S readings of one channel for the archive phase file."""

    station: str
    network: str
    channel: str
    location: str
    p_time: UTCDateTime | None = None
    p_onset: str = " "
    p_polarity: str = " "
    p_weight: int = 0
    s_time: UTCDateTime | None = None
    s_onset: str = " "
    s_weight: int = 0

    def format(self) -> str:
        first = self.p_time if self.p_time is not None else self.s_time
        assert first is not None  # (a line has a P or an S reading)
        base = _base_minute(first)
        p_rmk = f"{self.p_onset}P" if self.p_time is not None else "  "
        s_rmk = f"{self.s_onset}S" if self.s_time is not None else "  "
        p_sec = (
            implied(self.p_time - base, 5, 2) if self.p_time is not None else " " * 5
        )
        s_sec = (
            implied(self.s_time - base, 5, 2) if self.s_time is not None else " " * 5
        )
        p_wt = str(self.p_weight) if self.p_time is not None else " "
        s_wt = str(self.s_weight) if self.s_time is not None else " "
        line = (
            f"{self.station:<5s}{self.network:<2s} {' '}{self.channel:<3s} "
            f"{p_rmk}{self.p_polarity if self.p_time is not None else ' '}{p_wt}"
            f"{base.year:4d}{base.month:02d}{base.day:02d}{base.hour:02d}{base.minute:02d}"
            f"{p_sec}{' ' * 4}{' ' * 3}"
            f"{s_sec}{s_rmk} {s_wt}"
        )
        line = line.ljust(111) + location_code(self.location)
        return line


def summary_header(
    time: UTCDateTime,
    latitude: float,
    longitude: float,
    depth_km: float,
    event_id: int,
) -> str:
    """Return a Y2000 summary (archive header) line with a trial hypocenter."""
    lat_deg, lat_hemi, lat_min, lon_deg, lon_hemi, lon_min = _lat_lon_fields(
        latitude, longitude, 4, 2
    )
    sec = time.second + time.microsecond / 1e6
    line = (
        f"{time.year:4d}{time.month:02d}{time.day:02d}{time.hour:02d}{time.minute:02d}"
        f"{implied(sec, 4, 2)}"
        f"{lat_deg:2d}{lat_hemi}{implied(lat_min, 4, 2)}"
        f"{lon_deg:3d}{'E' if lon_hemi == 'E' else ' '}{implied(lon_min, 4, 2)}"
        f"{implied(max(depth_km, 0.0), 5, 2)}"
    )
    return line.ljust(136) + f"{event_id:10d}"


def terminator_line(
    event_id: int,
    fix: str = " ",
    trial_depth: float | None = None,
    *,
    time: UTCDateTime | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
) -> str:
    """
    Return a Hypoinverse terminator line with an ID, an optional fix flag
    and an optional trial (hour, minute and seconds of ``time``, epicenter
    and depth in km), as read with ``H71`` terminator format 1. Omitted
    values are blank (Hypoinverse's "not given").
    """
    line = " " * 6
    if time is not None:
        sec = time.second + time.microsecond / 1e6
        line += f"{time.hour:2d}{time.minute:2d}{implied(sec, 4, 2)}"
    else:
        line += " " * 8
    if latitude is not None and longitude is not None:
        lat_deg, lat_hemi, lat_min, lon_deg, lon_hemi, lon_min = _lat_lon_fields(
            latitude, longitude, 4, 2
        )
        line += (
            f"{lat_deg:2d}{lat_hemi}{implied(lat_min, 4, 2)}"
            f"{lon_deg:3d}{'E' if lon_hemi == 'E' else ' '}{implied(lon_min, 4, 2)}"
        )
    else:
        line += " " * 15
    line += implied(trial_depth, 5, 2) if trial_depth is not None else " " * 5
    line += fix
    return line.ljust(62) + f"{event_id:10d}"
