"""What the pictures share: their axes, legends and the looks of further calls."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from seis._optional import import_pyplot

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: The looks of the first, second, ... call on one axes, told apart without colours.
MARKERS = ("o", "s", "D", "v", "P", "X")
LINES = ("-", "--", "-.", ":")

type Units = Literal["km", "m"]


def begin(ax: Axes | None, height: float = 0.0) -> Axes:
    """``ax``, or the axes of a new figure, at least ``height`` (inches) high."""
    plt = import_pyplot()
    if ax is not None:
        return ax
    width, usual = plt.rcParams["figure.figsize"]
    size = (width, max(usual, height))
    return plt.subplots(figsize=size, layout="constrained")[1]


def end(ax: Axes, show: bool, *, inside: bool = False) -> Axes:
    """``ax`` with a legend of what has a label, if anything has, and on the screen
    if it is to ``show``. The legend is right of the axes, above them if a colour
    bar is there, or ``inside`` them in the upper right corner."""
    if ax.get_legend_handles_labels()[1]:
        look = {"loc": "upper left", "bbox_to_anchor": (1.02, 1.0)}
        if ax.child_axes:
            look = {"loc": "lower left", "bbox_to_anchor": (0.0, 1.02), "ncols": 3}
        ax.legend(**({"loc": "upper right"} if inside else look | {"borderaxespad": 0}))
    if show:
        import_pyplot().show()
    return ax


def color_bar(ax: Axes, drawn, label: str, **look) -> None:
    """The colour bar of what is ``drawn``, right of the axes and as high, whatever
    their shape."""
    beside = ax.inset_axes((1.03, 0.0, 0.04, 1.0))
    ax.figure.colorbar(drawn, cax=beside, label=label, **look)


def metres(units: Units) -> float:
    """The length of the unit of an axis (m)."""
    if units not in ("km", "m"):
        raise ValueError(f"units: must be 'km' or 'm', got {units!r}")
    return 1000.0 if units == "km" else 1.0
