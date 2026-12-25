"""What the pictures share: their axes, and the looks that tell calls apart."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from seis._optional import import_pyplot

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.typing import ColorType

#: How the first, second, ... call on one axes draws its points and its lines, so
#: that they can be told apart without colours.
MARKERS = ("o", "s", "D", "v", "P", "X")
LINES = ("-", "--", "-.", ":")

type Units = Literal["km", "m"]


def begin(ax: Axes | None, holds: str, height: float = 0.0) -> Axes:
    """The axes to draw on: ``ax``, or that of a new figure, at least ``height``
    (inches) high. A picture is of what the axes ``holds``, with its units: another
    one on the same axes would change what they say of what is drawn."""
    plt = import_pyplot()
    if ax is None:
        width, usual = plt.rcParams["figure.figsize"]
        size = (width, max(usual, height))
        ax = plt.subplots(figsize=size, layout="constrained")[1]
    there = getattr(ax, "_seis_holds", holds)
    if there != holds and number(ax, ""):
        raise ValueError(f"ax: holds {there}, and this is {holds}: use other axes")
    vars(ax)["_seis_holds"] = holds
    return ax


def bar(ax: Axes, drawn, of: str, label: str, **ticks) -> None:
    """A colour bar of what is ``drawn``, as high as the axes and right of them,
    that knows what the colours are ``of``."""
    beside = ax.inset_axes((1.03, 0.0, 0.04, 1.0))
    beside.set_gid(f"seis-bar-{of}")
    ax.figure.colorbar(drawn, cax=beside, label=label, **ticks)


def dates() -> tuple:
    """Where the ticks of an axis of times are, and what they say (UTC)."""
    from datetime import UTC

    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter

    ticks = AutoDateLocator(tz=UTC)
    return ticks, ConciseDateFormatter(ticks, tz=UTC)


def end(ax: Axes, show: bool, *, inside: bool = False) -> Axes:
    """``ax`` with a legend of what has a label, if anything has, and on the screen
    if it is to ``show``. The legend is right of the axes, above them if a colour
    bar is there, or ``inside`` them in the upper right corner."""
    if ax.get_legend_handles_labels()[1]:
        if inside:
            ax.legend(loc="upper right")
        else:
            above = number(ax, "bar") > 0
            loc, at = (
                ("lower left", (0.0, 1.02)) if above else ("upper left", (1.02, 1))
            )
            ncols = 3 if above else 1
            ax.legend(loc=loc, bbox_to_anchor=at, borderaxespad=0.0, ncols=ncols)
    if show:
        import_pyplot().show()
    return ax


def number(ax: Axes, kind: str) -> int:
    """How many things of this ``kind`` (`mark()`; "": of any) are on the axes."""
    start = f"seis-{kind}-" if kind else "seis-"
    ids = (str(artist.get_gid()) for artist in ax.get_children())
    return sum(name.startswith(start) for name in ids)


def mark(ax: Axes, artist, kind: str) -> None:
    """Count ``artist`` as one more of its ``kind`` on the axes."""
    artist.set_gid(f"seis-{kind}-{number(ax, kind)}")


def ink(ax: Axes) -> ColorType:
    """The colour of the text of the axes: dark on light paper, light on dark."""
    return ax.xaxis.label.get_color()


def metres(units: Units) -> float:
    """The length of the unit of an axis (m)."""
    if units not in ("km", "m"):
        raise ValueError(f"units: must be 'km' or 'm', got {units!r}")
    return 1000.0 if units == "km" else 1.0


def few_labels(axis) -> None:
    """Labels at 1, 2 and 5 times the powers of ten of a logarithmic ``axis``."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    axis.set_minor_formatter(NullFormatter())
