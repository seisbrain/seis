"""
Draw the aseis logo: a focal-mechanism beachball.

The mark is a lower-hemisphere, equal-area beachball of an oblique-slip
mechanism (strike 29, dip 65, rake 20) with the compressional quadrants
filled in the accent colour. Run it from this directory to rewrite the four
SVGs used by great-docs.yml:

    python make_logo.py            # the default mechanism
    python make_logo.py 29 65 20   # strike, dip, rake in degrees
"""

import math
import sys
from pathlib import Path

INK_LIGHT, ACCENT_LIGHT = "#1d2b36", "#b4441f"
INK_DARK, ACCENT_DARK = "#e6e9ec", "#ef9474"

# name: (size, centre, radius, ink, accent, stroke width)
LOGOS = {
    "logo-light": (32, 16, 14, INK_LIGHT, ACCENT_LIGHT, 2),
    "logo-dark": (32, 16, 14, INK_DARK, ACCENT_DARK, 2),
    "logo-hero-light": (128, 64, 58, INK_LIGHT, ACCENT_LIGHT, 5),
    "logo-hero-dark": (128, 64, 58, INK_DARK, ACCENT_DARK, 5),
}


def vec(trend, plunge):
    """Unit vector (east, north, down) of a trend and plunge in radians."""
    return (
        math.cos(plunge) * math.sin(trend),
        math.cos(plunge) * math.cos(trend),
        math.sin(plunge),
    )


def project(v):
    """Lower-hemisphere equal-area projection of a unit vector."""
    x, y, z = v
    if z < 0:
        x, y, z = -x, -y, -z
    plunge = math.asin(max(-1.0, min(1.0, z)))
    trend = math.atan2(x, y)
    r = math.sqrt(2) * math.sin((math.pi / 2 - plunge) / 2)
    return r * math.sin(trend), r * math.cos(trend)


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def plane_vectors(strike, dip):
    """Strike and dip unit vectors of a plane given in degrees."""
    s, d = math.radians(strike), math.radians(dip)
    dip_direction = s + math.pi / 2
    along_strike = (math.sin(s), math.cos(s), 0.0)
    down_dip = (
        math.cos(d) * math.sin(dip_direction),
        math.cos(d) * math.cos(dip_direction),
        math.sin(d),
    )
    return along_strike, down_dip


def normal(strike, dip):
    return cross(*plane_vectors(strike, dip))


def arc(strike, dip, a0, a1, n=40):
    """Projected points of a nodal plane between in-plane angles a0 and a1."""
    sv, dv = plane_vectors(strike, dip)
    points = []
    for i in range(n + 1):
        a = math.radians(a0 + (a1 - a0) * i / n)
        points.append(
            project(
                tuple(
                    math.cos(a) * p + math.sin(a) * q
                    for p, q in zip(sv, dv, strict=True)
                )
            )
        )
    return points


def auxiliary_plane(slip):
    """Strike and dip of the plane whose normal is the slip vector."""
    if slip[2] > 0:
        slip = tuple(-x for x in slip)
    dip = math.degrees(math.acos(-slip[2]))
    dip_direction = math.degrees(math.atan2(slip[0], slip[1]))
    return (dip_direction - 90) % 360, dip


def in_plane_angle(strike, dip, v):
    sv, dv = plane_vectors(strike, dip)
    return math.degrees(math.atan2(dot(v, dv), dot(v, sv))) % 180


def beachball(strike, dip, rake, size, centre, radius, ink, accent, stroke):
    """SVG text of a beachball with filled compressional quadrants."""
    sv, dv = plane_vectors(strike, dip)
    r = math.radians(rake)
    slip = tuple(math.cos(r) * a - math.sin(r) * b for a, b in zip(sv, dv, strict=True))
    n = normal(strike, dip)
    strike2, dip2 = auxiliary_plane(slip)
    null_axis = cross(normal(strike, dip), normal(strike2, dip2))
    if null_axis[2] < 0:
        null_axis = tuple(-x for x in null_axis)
    b1 = in_plane_angle(strike, dip, null_axis)
    b2 = in_plane_angle(strike2, dip2, null_axis)
    paths = []
    for h1 in (arc(strike, dip, 0, b1), arc(strike, dip, 180, b1)):
        for h2 in (arc(strike2, dip2, 0, b2), arc(strike2, dip2, 180, b2)):
            # Quadrant outline: plane 1 to the null axis, plane 2 back to the
            # rim, then along the rim to the start.
            points = h1 + list(reversed(h2))
            end, start = points[-1], points[0]
            a_end = math.atan2(end[0], end[1])
            turn = (math.atan2(start[0], start[1]) - a_end + math.pi) % (
                2 * math.pi
            ) - math.pi
            for i in range(1, 24):
                a = a_end + turn * i / 24
                points.append((math.sin(a), math.cos(a)))
            # Fill the quadrant if a point inside it is compressional.
            a = a_end + turn / 2
            mx, my = 0.7 * math.sin(a), 0.7 * math.cos(a)
            plunge = math.pi / 2 - 2 * math.asin(math.hypot(mx, my) / math.sqrt(2))
            v = vec(math.atan2(mx, my), plunge)
            if dot(n, v) * dot(slip, v) > 0:
                xy = " L".join(
                    f"{centre + radius * x:.2f},{centre - radius * y:.2f}"
                    for x, y in points
                )
                paths.append(f'<path d="M{xy}Z" fill="{accent}"/>')
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {size} {size}" width="{size}" height="{size}">'
    )
    circle = (
        f'<circle cx="{centre}" cy="{centre}" r="{radius}" fill="none" '
        f'stroke="{ink}" stroke-width="{stroke}"/>'
    )
    return svg + "".join(paths) + circle + "</svg>"


if __name__ == "__main__":
    default = (29.0, 65.0, 20.0)
    strike, dip, rake = map(float, sys.argv[1:4]) if len(sys.argv) > 1 else default
    here = Path(__file__).parent
    for name, args in LOGOS.items():
        (here / f"{name}.svg").write_text(beachball(strike, dip, rake, *args))
