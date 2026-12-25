"""
Text as a time, read as ObsPy's ``UTCDateTime`` reads it, without ObsPy. Three
differences: ``2020-01-01 12:00:00-05:00``, with a space before the clock, is
the time it says (17:00; ObsPy refuses it, or reads the zone as digits of the
second), a year with a ``+`` is always refused (ObsPy reads a few such texts,
as another date), and so are ten characters with a control character third
(ObsPy reads some as a pickled ``datetime``).

Ported from ``UTCDateTime`` of ObsPy 1.5.2 (``obspy.core.utcdatetime``),
Copyright The ObsPy Development Team (https://obspy.org), GNU Lesser General
Public License version 3. This module is distributed under the repository's
GPL-3.0-only license.
"""

from __future__ import annotations

import contextlib
import re
from datetime import datetime, timedelta

#: An ISO 8601 calendar, week or ordinal date, with or without a time.
_ISO8601 = re.compile(
    r"""
    ^
    ([\+-]?\d{4}(?!\d{2}\b))
    ((-?)
     ((0[1-9]|1[0-2])
      (\3([12]\d|0[1-9]|3[01]))?
      |W([0-4]\d|5[0-3])(-?[1-7])?
      |(00[1-9]|0[1-9]\d|[12]\d{2}|3([0-5]\d|6[0-6]))
     )
     ([T\s]
      ((([01]\d|2[0-3])((:?)[0-5]\d)?|24\:?00)([\.,]\d+(?!:))?)?
      (\17[0-5]\d([\.,]\d+)?)?
      ([zZ]|([\+-])([01]\d|2[0-3]):?([0-5]\d)?)?
     )?
    )?
    $
    """,
    re.VERBOSE,
)
#: A date, a space, and a clock with a time zone.
_ZONE = re.compile(r"^(\S+)\s(\S+[+-]\S+)$")
_SHORT_YEAR = re.compile(r"^(\d{1,3}[-/,])(.*)$")


def parse_utc(text: str) -> datetime:
    """
    The naive UTC datetime of ``text``, to the microsecond: that of
    ``obspy.UTCDateTime(text)`` (but see the module). ``ValueError`` where
    that raises.
    """
    value = text.strip()
    if value.startswith("+"):
        raise ValueError(f"{text!r} is not a date")
    if _SHORT_YEAR.match(value):
        raise ValueError(f"{value!r} does not start with a 4 digit year")
    if _ISO8601.match(value):
        with contextlib.suppress(ValueError, OverflowError):
            return _iso8601(_ZONE.sub(r"\1T\2", value))
    for c in "T_-:,/ZW":
        value = value.replace(c, " ")
    parts = value.split(" ")
    if len(parts) == 1 and len(value) == 7 and value.isdigit():
        pattern = "%Y%j"  # a compact ordinal date
    elif len(parts) > 1 and len(parts[1]) == 3 and parts[1].isdigit():
        value = "".join(parts)
        pattern = "%Y%j%H%M%S" if len(parts) > 2 else "%Y%j"
    else:
        parts = [
            "0" + p if 0 < i < 6 and len(p) == 1 else p for i, p in enumerate(parts)
        ]
        value = "".join(parts).ljust(14, "0")
        pattern = "%Y%m%d%H%M%S"
    fraction = 0.0
    if "." in value:
        parts = value.split(".")
        value = parts[0].strip()
        with contextlib.suppress(ValueError):
            fraction = float("." + parts[1].strip())
    if not "".join(parts).isdigit():
        raise ValueError(f"{text!r} is not a date")
    try:
        return datetime.strptime(value, pattern) + timedelta(seconds=fraction)
    except OverflowError as e:
        raise ValueError(str(e)) from e


def _iso8601(value: str) -> datetime:
    """The datetime of a text of the form `_ISO8601`; ``ValueError`` for a
    reduced date or one that does not exist."""
    value = value.replace("Z", "")
    date, _, time = value.partition("T")
    date, time = date.replace("-", ""), time.replace(":", "")
    if date.count("W") == 1 and len(date) == 8:  # YYYYWwwD, Monday to Sunday
        date = date.replace("W", "")
        week, day = int(date[4:6]) - 1, int(date[6]) % 7
        date, pattern = f"{int(date[:4]):04d}{week:02d}{day}", "%Y%W%w"
    elif len(date) == 7 and date.isdigit() and value.count("-") != 2:
        pattern = "%Y%j"
    elif len(date) == 8 and date.isdigit():
        pattern = "%Y%m%d"
    else:
        raise ValueError("wrong or incomplete ISO 8601 date")
    offset = 0.0  # (s, of UTC from the text's time zone)
    for sign, towards_utc in (("+", -1), ("-", 1)):
        if time.count(sign) == 1 and sign in time[-6:]:
            time, zone = time.split(sign)
            zone = zone.ljust(3, "0")
            offset = float(towards_utc * (int(zone[:2]) * 3600 + int(zone[2:]) * 60))
            break
    fraction = 0.0
    if "." in time:
        time, digits = time.split(".")
        fraction = float("0." + digits.strip())
    clock = {6: "%H%M%S", 4: "%H%M", 2: "%H", 0: ""}.get(len(time))
    if clock is None or (time and not time.isdigit()):
        raise ValueError("wrong or incomplete ISO 8601 time")
    out = datetime.strptime(f"{date}T{time}", f"{pattern}T{clock}")
    return out + timedelta(seconds=offset + fraction)
