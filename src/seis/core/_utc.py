"""
Text as a time, read as ObsPy's ``UTCDateTime`` reads it, without ObsPy, but for
texts that ObsPy refuses or reads as another time than they show:

- With a space before the clock an ISO 8601 text is the same time as with a T
  (``2020-01-01 12:00:00-05:00`` is 17:00), a week is that of ISO 8601
  (``2007-W09-4`` is 1 March; ObsPy: 22 February), and a zone west of Greenwich may
  follow a day of the year.
- An ISO 8601 text without a whole date, or with a fraction but no second before it,
  is refused: ``2020-01T10:00`` (ObsPy: 10 January), ``2020-01-22T12.50`` (12:00:00.5).
- Other text has the four digits of the year first, then three of the day of the year
  or two of each number, or one alone: ``2020,022,12:30`` is 12:30 (ObsPy: 12:03).
  The rest is refused.

Ported from ``UTCDateTime`` of ObsPy 1.5.2 (``obspy.core.utcdatetime``) by the
ObsPy Development Team (https://obspy.org), GNU Lesser General Public License
version 3 (its text is in ``LICENSE-OBSPLUS``).
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

#: An ISO 8601 calendar, week or ordinal date, with or without a time.
_ISO8601 = re.compile(
    r"""
    ^
    (\d{4}(?!\d{2}\b))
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
#: A date, a space, and a clock.
_SPACE = re.compile(r"^(\S+)\s(\S+)$")
_NUMBER = r"\s*(\d\d|\b\d\b)"
#: Other text, spaces for its separators: a year, the day of the year or a month and a
#: day, and a clock.
_OTHER = re.compile(
    rf"(\d{{4}})(?:\s*(\d{{3}})\b|{_NUMBER}{_NUMBER})"
    rf"(?:{_NUMBER}(?:{_NUMBER}(?:{_NUMBER}(?:\.(\d*))?)?)?)?\s*"
)


def parse_utc(text: str) -> datetime:
    """
    The naive UTC datetime of ``text``, to the microsecond: that of
    ``obspy.UTCDateTime(text)`` (but see the module). ``ValueError`` where
    that raises.
    """
    value = text.strip()
    if _ISO8601.match(value):
        value = _SPACE.sub(r"\1T\2", value)
    elif parts := _OTHER.fullmatch(re.sub("[T_:,/Z-]", " ", value)):
        year, day, *rest, fraction = parts.groups("0")
        month, mday, *clock = (number.zfill(2) for number in rest)
        date = f"{year}-{day}" if parts[2] else f"{year}-{month}-{mday}"
        value = f"{date}T{''.join(clock)}.{fraction}"
    else:
        raise ValueError(f"{text!r} is not a date")
    try:
        return _iso8601(value)
    except OverflowError as e:
        raise ValueError(str(e)) from e


def _iso8601(value: str) -> datetime:
    """The datetime of a text of the form `_ISO8601`; ``ValueError`` for a
    reduced date or one that does not exist."""
    value = value.replace("Z", "")
    date, _, time = value.partition("T")
    date, time = date.replace("-", ""), time.replace(":", "")
    if "W" in date and len(date) == 8:  # YYYYWwwD, Monday to Sunday
        pattern = "%GW%V%u"
    elif len(date) == 7 and date.isdigit():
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
    if clock is None or (time and not time.isdigit()) or (fraction and len(time) < 6):
        raise ValueError("wrong or incomplete ISO 8601 time")
    out = datetime.strptime(f"{date}T{time}", f"{pattern}T{clock}")
    return out + timedelta(seconds=offset + fraction)
