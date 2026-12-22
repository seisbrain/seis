### Fixed

- The delayed STA/LTA of `seis.pick.characteristic` and `seis.pick.trigger` is right after a strong event (#125). Its running sums kept the rounding of the event to the end of the data: where an event of a 24-bit record's full scale was followed by noise of a tenth of a count, nearly every ratio was negative, down to -1.4, and two small arrivals were picked 80 and 40 ms late. Each window is now summed from its own samples, as in the classic one. A short window longer than the long one is refused, as by `"classic"`.
