"""The comments of the events that a program has no result for."""

from __future__ import annotations

import pandas as pd

from seis.core import tables as T


def output_results(
    catalog,
    tables: T.EventTables,
    results: dict[str, pd.DataFrame],
    program: str,
    note: str,
    failed: dict[str, str],
):
    """
    `seis.core.tables.output_results()` of a ``program``'s ``results``, with a
    comment, ``"<note> (<reason>)"``, of each of the ``failed`` events (id:
    reason), and without those that an earlier run of the program left.
    """
    comments = T.new_rows(
        "events",
        program,
        event_id=list(failed),
        comments=[(f"{note} ({reason})",) for reason in failed.values()],
    )
    out = T.output_results(catalog, tables, results | {"events": comments})
    fails = tables.events["event_id"].isin(list(failed))

    def kept(comments, fails: bool) -> list:
        texts = [str(getattr(c, "text", c)) for c in comments]
        own = [i for i, text in enumerate(texts) if text.startswith(f"{note} (")]
        stale = own[:-1] if fails else own
        return [c for i, c in enumerate(comments) if i not in stale]

    if isinstance(out, T.EventTables):
        events = out.events
        cells = [
            tuple(kept(c, f)) for c, f in zip(events["comments"], fails, strict=True)
        ]
        if cells != events["comments"].tolist():
            out = out.replace(events=events.assign(comments=cells))
    else:  # (the lists of the events are the result's own)
        for event, f in zip(T.events_of(out), fails, strict=True):
            event.comments[:] = kept(event.comments, f)
    return out


__all__ = ["output_results"]
