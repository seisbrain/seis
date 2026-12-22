"""Hypoinverse file formats: station (#2), CRH crust model, Y2000 archive."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import pandas as pd
from obspy import UTCDateTime

from seis.test.reference import km_model
from seis.test.reference.hypoinverse._fortran import implied, read_field, read_text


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


def crh_number(value: float) -> str:
    """``value`` (0 to below 100) in a five-column CRH field, with as many
    decimals as fit: three below 10, else two. ``hycrh.for`` reads the
    fields with ``F5.2``, which takes an explicit decimal point, so
    ``3.646`` is read as 3.646."""
    for decimals in (3, 2):
        text = f"{value:5.{decimals}f}"
        if len(text) == 5:
            return text
    raise ValueError(f"{value} does not fit the five columns of a CRH field")


def write_crh(path, model: pd.DataFrame, wave: str = "P") -> None:
    """Write a Hypoinverse homogeneous-layer (CRH) crust model file of a 1D
    model, velocities (km/s) and layer tops (km) with as many decimals as
    the file's five columns hold (`crh_number`); ``ValueError`` for more
    layers than Hypoinverse reads. Warns when two adjacent layers are
    written with the same velocity: Hypoinverse's ``HYTRH`` then fails for
    a source in the upper of them or near their shared top (no direct ray,
    early times; seis merges such layers, see seis-hypoinverse's
    PORTING.md)."""
    model = km_model(model)
    vel = model["vp" if wave.upper() == "P" else "vs"].values
    tops = model["depth"].values
    if len(tops) > MAX_CRH_LAYERS:
        raise ValueError(
            f"Hypoinverse reads at most {MAX_CRH_LAYERS} CRH layers and ignores the "
            f"rest; the model has {len(tops)}"
        )
    depth = tops - tops[0]  # the CRH model top must be 0
    name = str(model.attrs.get("name", "seis"))
    lines = [f"{name[:3]}{wave.upper()} {name}"[:30]]
    written = []
    for v, d in zip(vel, depth, strict=True):
        if d >= 100 or v >= 100:
            raise ValueError("CRH layers must be shallower than 100 km")
        written.append((crh_number(v), crh_number(d)))
        lines.append("".join(written[-1]))
    tied = [
        float(written[i][1])
        for i in range(1, len(written))
        if written[i][0] == written[i - 1][0]
    ]
    if tied:
        warnings.warn(
            f"the {wave.upper()} CRH file has layers of the same velocity as the "
            f"layer above at {tied} km below the model top; Hypoinverse's travel "
            "times can be wrong for a source in the upper layer of such a pair or "
            "near its shared top (seis merges adjacent layers of equal velocity)",
            stacklevel=2,
        )
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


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


# --------------------------------------------------------------------------
# Archive output


@dataclass
class ArchivePhase:
    """One station line of a Hypoinverse Y2000 archive file."""

    station: str
    network: str
    channel: str
    location: str
    p_time: UTCDateTime | None
    p_remark: str
    p_polarity: str
    p_weight_code: float
    p_residual: float
    p_weight: float
    s_time: UTCDateTime | None
    s_remark: str
    s_weight_code: float
    s_residual: float
    s_weight: float
    distance_km: float
    takeoff: float
    azimuth: float
    p_delay: float = 0.0
    s_delay: float = 0.0


@dataclass
class ArchiveEvent:
    """One event (summary header and phases) of a Y2000 archive file."""

    time: UTCDateTime
    latitude: float
    longitude: float
    depth_km: float
    geoid_depth_km: float
    datum_m: float
    n_phases: float
    n_s: float
    gap: float
    min_distance_km: float
    rms: float
    erh: float
    erz: float
    principal_errors: list = field(default_factory=list)
    fix_flag: str = ""
    crust_model: str = ""
    event_id: int | None = None
    phases: list[ArchivePhase] = field(default_factory=list)

    @property
    def depth(self) -> float:
        """Depth in km below sea level: geoid depth if given, else model depth."""
        return self.depth_km if math.isnan(self.geoid_depth_km) else self.geoid_depth_km


def _time(
    line: str, minute_start: int, sec_start: int, sec_end: int
) -> UTCDateTime | None:
    sec = read_field(line, sec_start, sec_end, 2)
    if math.isnan(sec):
        return None
    year = int(line[minute_start - 1 : minute_start + 3])
    month, day, hour, minute = (
        int(line[minute_start + 3 + 2 * i : minute_start + 5 + 2 * i]) for i in range(4)
    )
    return UTCDateTime(year, month, day, hour, minute) + sec


def _parse_header(line: str) -> ArchiveEvent:
    sec = read_field(line, 13, 16, 2)
    year, month, day, hour, minute = (
        int(line[0:4]),
        int(line[4:6]),
        int(line[6:8]),
        int(line[8:10]),
        int(line[10:12]),
    )
    lat = read_field(line, 17, 18) + read_field(line, 20, 23, 2) / 60.0
    if line[18] == "S":
        lat = -lat
    lon = read_field(line, 24, 26) + read_field(line, 28, 31, 2) / 60.0
    if line[26] != "E":
        lon = -lon
    eid = read_field(line, 137, 146)
    principal = []
    for az, dip, size in ((53, 56, 58), (62, 65, 67)):
        principal.append(
            (
                read_field(line, az, az + 2),
                read_field(line, dip, dip + 1),
                read_field(line, size, size + 3, 2),
            )
        )
    principal.append((math.nan, math.nan, read_field(line, 77, 80, 2)))
    return ArchiveEvent(
        time=UTCDateTime(year, month, day, hour, minute) + sec,
        latitude=lat,
        longitude=lon,
        depth_km=read_field(line, 32, 36, 2),
        geoid_depth_km=read_field(line, 175, 179, 2),
        datum_m=read_field(line, 171, 174),
        n_phases=read_field(line, 40, 42),
        n_s=read_field(line, 83, 85),
        gap=read_field(line, 43, 45),
        min_distance_km=read_field(line, 46, 48),
        rms=read_field(line, 49, 52, 2),
        erh=read_field(line, 86, 89, 2),
        erz=read_field(line, 90, 93, 2),
        principal_errors=principal,
        fix_flag=read_text(line, 82, 82),
        crust_model=read_text(line, 111, 113),
        event_id=None if math.isnan(eid) else int(eid),
    )


def _parse_phase(line: str) -> ArchivePhase:
    return ArchivePhase(
        station=read_text(line, 1, 5),
        network=read_text(line, 6, 7),
        channel=read_text(line, 10, 12),
        location=read_text(line, 112, 113),
        p_time=_time(line, 18, 30, 34) if line[14:15] == "P" else None,
        p_remark=line[13:15],
        p_polarity=line[15:16].strip(),
        p_weight_code=read_field(line, 17, 17),
        p_residual=read_field(line, 35, 38, 2),
        p_weight=read_field(line, 39, 41, 2),
        s_time=_time(line, 18, 42, 46) if line[47:48] == "S" else None,
        s_remark=line[46:48],
        s_weight_code=read_field(line, 50, 50),
        s_residual=read_field(line, 51, 54, 2),
        s_weight=read_field(line, 64, 66, 2),
        distance_km=read_field(line, 75, 78, 1),
        takeoff=read_field(line, 79, 81),
        azimuth=read_field(line, 92, 94),
        p_delay=read_field(line, 67, 70, 2),
        s_delay=read_field(line, 71, 74, 2),
    )


def read_archive(path) -> list[ArchiveEvent]:
    """Read a Hypoinverse Y2000 archive file."""
    events: list[ArchiveEvent] = []
    current = None
    with open(path, errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n").ljust(180)
            if line.startswith("$") or not line.strip():
                continue
            if current is None:
                current = _parse_header(line)
                events.append(current)
            elif line[:4] == "    ":  # terminator
                eid = read_field(line, 63, 72)
                if current.event_id is None and not math.isnan(eid):
                    current.event_id = int(eid)
                current = None
            else:
                current.phases.append(_parse_phase(line))
    return events
