"""
Immutable catalogs (`seis.core._frozen`): every way of changing a frozen
event object raises, ``replace`` and ``substitute`` make new objects that
share the unchanged ones, ObsPy's own operations (QuakeML, ``filter``,
slicing, pickling, deepcopy) and obsplus's extractors work on them, and
outputs share objects with frozen inputs safely.
"""

from __future__ import annotations

import copy
import io
import pickle
import warnings
from fractions import Fraction

import numpy as np
import obspy
import pytest
from obspy import UTCDateTime
from obspy.core import event as ev
from obspy.core.event.base import QuantityError
from obspy.core.util import AttribDict
from shared import assert_frozen

import seis.locate.hypoinverse as hypo
from seis import core, examples
from seis.core import _frozen
from seis.core import tables as T

_MAPPINGS = ("AttribDict", "QuantityError")
FROZEN_CLASSES = sorted(_frozen._BASE, key=lambda c: c.__name__)


@pytest.fixture(scope="module")
def ex():
    return examples.load()


@pytest.fixture(scope="module")
def located(ex):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return hypo.locate(ex.catalog, ex.inventory, ex.model)


def _attributes(cls) -> list[str]:
    base = _frozen._BASE[cls]
    if hasattr(base, "_properties"):
        return [*base._property_keys, *base._containers, "extra"]
    if base is ev.Catalog:
        return ["events", "comments", "description", "resource_id", "creation_info"]
    return ["uncertainty", "anything"]


def test_every_obspy_event_class_has_a_frozen_class():
    classes = {
        o
        for o in vars(ev).values()
        if isinstance(o, type) and (hasattr(o, "_properties") or o is ev.Catalog)
    }
    assert classes | {QuantityError, AttribDict} == set(_frozen._FROZEN_OF)
    for base, cls in _frozen._FROZEN_OF.items():
        assert issubclass(cls, base) and cls.__name__ == base.__name__
        assert getattr(_frozen, cls.__name__) is cls


class TestEveryChangeRaises:
    @pytest.mark.parametrize("cls", FROZEN_CLASSES, ids=lambda c: c.__name__)
    def test_attributes_and_items(self, cls):
        obj = cls(uncertainty=1.0) if cls.__name__ in _MAPPINGS else cls()
        for name in _attributes(cls):
            with pytest.raises(TypeError, match=r"immutable.*replace"):
                setattr(obj, name, None)
            with pytest.raises(TypeError, match="immutable"):
                delattr(obj, name)
        if cls is not _frozen.Catalog:
            name = _attributes(cls)[0]
            with pytest.raises(TypeError, match="immutable"):
                obj[name] = None
            with pytest.raises(TypeError, match="immutable"):
                del obj[name]
            with pytest.raises(TypeError, match="immutable"):
                obj.update({name: None})
            with pytest.raises(TypeError, match="immutable"):
                obj.setdefault("new", 1)
            with pytest.raises(TypeError, match="immutable"):
                obj.pop(name)
            with pytest.raises(TypeError, match="immutable"):
                obj.popitem()
            with pytest.raises(TypeError, match="immutable"):
                obj.clear()

    def test_nested_objects(self, located):
        event = located[0]
        pick = event.picks[0]
        origin = event.preferred_origin()
        arrival = origin.arrivals[0]
        cases = [
            (pick.waveform_id, "station_code"),
            (pick.time_errors, "uncertainty"),
            (origin.origin_uncertainty, "horizontal_uncertainty"),
            (origin.quality, "used_phase_count"),
            (origin.creation_info, "author"),
            (arrival, "time_residual"),
        ]
        for obj, name in cases:
            with pytest.raises(TypeError, match="immutable"):
                setattr(obj, name, 1.0)
        with pytest.raises(TypeError, match="immutable"):
            pick.time_errors["uncertainty"] = 1.0

    @pytest.mark.parametrize(
        "change",
        [
            lambda x: x.append(x[0]),
            lambda x: x.extend([x[0]]),
            lambda x: x.insert(0, x[0]),
            lambda x: x.pop(),
            lambda x: x.remove(x[0]),
            lambda x: x.clear(),
            lambda x: x.sort(key=id),
            lambda x: x.reverse(),
            lambda x: x.__setitem__(0, x[0]),
            lambda x: x.__setitem__(slice(0, 1), []),
            lambda x: x.__delitem__(0),
            lambda x: x.__iadd__([x[0]]),
            lambda x: x.__imul__(2),
        ],
    )
    def test_lists(self, located, change):
        event = located[0]
        for values in (
            located.events,
            event.picks,
            event.origins,
            event.preferred_origin().arrivals,
        ):
            n = len(values)
            with pytest.raises(TypeError, match="immutable"):
                change(values)
            assert len(values) == n

    def test_augmented_assignment(self, located):
        event = located[0]
        with pytest.raises(TypeError, match="immutable"):
            event.picks += [event.picks[0]]
        with pytest.raises(TypeError, match="immutable"):
            event.picks[0].time += 1.0

    def test_catalog_items(self, located):
        with pytest.raises(TypeError, match=r"cat\.replace"):
            located[0] = located[1]
        with pytest.raises(TypeError, match=r"cat\.replace"):
            del located[0]

    def test_extra(self, located):
        extra = {"rms": AttribDict(value=0.1, namespace="http://x")}
        origin = located[0].origins[0].replace(extra=extra)
        assert origin.extra == extra and assert_frozen(origin.extra) == 2
        with pytest.raises(TypeError, match="immutable"):
            origin.extra["new"] = AttribDict(value=1, namespace="x")
        item = next(iter(origin.extra.values()))
        with pytest.raises(TypeError, match="immutable"):
            item.value = 2.0


class TestResourceIds:
    def test_ids_cannot_change(self, located):
        event = located[0]
        pick = event.picks[0]
        rid = pick.resource_id
        assert type(rid) is _frozen.ResourceIdentifier
        for change in (
            lambda: setattr(rid, "id", "smi:local/other"),
            lambda: setattr(rid, "prefix", "smi:other"),
            rid.regenerate_uuid,
            lambda: delattr(rid, "id"),
        ):
            with pytest.raises(TypeError, match="immutable"):
                change()
        assert rid.id == located[0].picks[0].resource_id.id
        # ObsPy's re-binding leaves a frozen id bound as it was.
        event.preferred_origin_id.set_referred_object(event.origins[0], warn=False)
        assert event.preferred_origin() is event.origins[-1]

    def test_seis_binds_them(self):
        # (ObsPy's own binding, which seis uses for ids it cannot make
        # directly.)
        from seis.core import _objects

        (rid,) = _objects.frozen_rids([_objects.obspy_rid("smi:local/frozen/x")])
        pick = _frozen.Pick()
        _objects._slow_bind(rid, pick)
        assert rid.get_referred_object() is pick

    def test_an_ordinary_event_of_frozen_objects(self, located):
        # ObsPy's constructor re-scopes the ids of the objects it is given;
        # the frozen event's references stay bound to its own picks.
        event = located[0]
        arrival = event.preferred_origin().arrivals[0]
        target = arrival.pick_id.get_referred_object()
        plain_picks = core.to_obspy(located)[0].picks
        mixed = ev.Event(picks=plain_picks, origins=list(event.origins))
        assert mixed.origins[-1] is event.origins[-1]
        assert arrival.pick_id.get_referred_object() is target
        assert any(target is p for p in event.picks)

    def test_freezing_mixed_trees_binds_to_its_own_objects(self, located):
        # An ordinary event with its own picks and another catalog's frozen
        # origin: its frozen copy's arrivals refer to its own picks.
        plain = core.to_obspy(located)[0]
        mixed = ev.Event(picks=plain.picks)
        mixed.origins = list(located[0].origins)
        mixed.preferred_origin_id = located[0].preferred_origin_id.id
        frozen = _frozen.freeze(mixed)
        arrival = frozen.preferred_origin().arrivals[0]
        pick = arrival.pick_id.get_referred_object()
        assert any(pick is p for p in frozen.picks)
        assert not any(pick is p for p in located[0].picks)
        assert any(frozen.preferred_origin() is o for o in frozen.origins)
        # The other catalog's objects are as they were.
        arrival = located[0].preferred_origin().arrivals[0]
        assert any(arrival.pick_id.get_referred_object() is p for p in located[0].picks)


class TestReplace:
    def test_new_object_shares_the_rest(self, ex):
        pick = ex.catalog[0].picks[0]
        moved = pick.replace(time=pick.time + 0.5, phase_hint="Pg")
        assert type(moved) is type(pick) and moved is not pick
        assert moved.time - pick.time == 0.5 and moved.phase_hint == "Pg"
        assert pick.phase_hint == "P"
        assert moved.waveform_id is pick.waveform_id
        assert moved.time_errors is pick.time_errors
        assert moved.resource_id == pick.resource_id
        assert moved.resource_id is not pick.resource_id
        assert moved.resource_id.get_referred_object() is moved
        assert pick.replace() == pick

    def test_values_are_converted_and_frozen(self, ex):
        pick = ex.catalog[0].picks[0]
        new = pick.replace(
            time="2024-05-01T12:00:00",
            waveform_id={"network_code": "XX", "station_code": "Z"},
            comments=[ev.Comment(text="moved")],
            filter_id="smi:local/filter",
        )
        assert new.time == UTCDateTime(2024, 5, 1, 12)
        assert new.waveform_id.station_code == "Z"
        assert new.filter_id == ev.ResourceIdentifier("smi:local/filter")
        assert assert_frozen(new) == 6  # (pick, waveform id, comment, 3 errors)
        with pytest.raises(ValueError, match="not a finite"):
            pick.replace(backazimuth=float("nan"))
        with pytest.raises(ValueError, match="evaluation_mode"):
            pick.replace(evaluation_mode="sometimes")

    def test_values_go_through_obspys_checks(self, ex):
        pick = ex.catalog[0].picks[0]
        with pytest.raises(ValueError, match="not a finite"):
            pick.replace(backazimuth=np.float64(np.nan))
        new = pick.replace(resource_id={"id": "smi:local/x"}, method_id={"id": "m"})
        assert new.resource_id.id == "smi:local/x" and new.method_id.id == "m"
        assert new.resource_id.get_referred_object() is new
        assert pick.replace(resource_id=None).resource_id is None
        cat = ex.catalog.replace(resource_id={"id": "smi:local/cat"})
        assert cat.resource_id.get_referred_object() is cat

    def test_times_are_their_own(self, ex):
        pick = ex.catalog[0].picks[0]
        t = UTCDateTime(2024, 5, 1)
        new = pick.replace(time=t)
        assert new.time == t and new.time is not t

    def test_unknown_and_wrong_attributes(self, ex):
        pick = ex.catalog[0].picks[0]
        with pytest.raises(TypeError, match="unexpected attribute 'phse_hint'"):
            pick.replace(phse_hint="P")
        with pytest.raises(TypeError, match="comments must be a list"):
            pick.replace(comments="note")
        with pytest.raises(TypeError, match="unexpected attribute"):
            ex.catalog.replace(name="x")
        assert pick.time_errors.replace(uncertainty=0.5).uncertainty == 0.5
        assert AttribDict is not _frozen.AttribDict
        assert _frozen.AttribDict(a=1).replace(b=2) == AttribDict(a=1, b=2)

    def test_catalog(self, ex):
        cat = ex.catalog
        two = cat.replace(events=cat[:2], description="two")
        assert len(two) == 2 and two.description == "two"
        assert two[0] is cat[0] and len(cat) == 12
        assert two.resource_id == cat.resource_id
        info = cat.replace(creation_info={"author": "me"}).creation_info
        assert info.author == "me" and _frozen.is_frozen(info)
        assert cat.replace(resource_id=None).resource_id is not None

    def test_event_references_follow_its_objects(self, located):
        event = located[0]
        origin = event.preferred_origin()
        arrival = origin.arrivals[0]
        pick = arrival.pick_id.get_referred_object()
        moved = pick.replace(time=pick.time + 0.1)
        new = event.replace(picks=[moved if p is pick else p for p in event.picks])
        # The new event's arrival refers to the new pick (a new arrival and
        # origin); the old event's still to the old one.
        new_arrival = new.preferred_origin().arrivals[0]
        assert new_arrival.pick_id.get_referred_object() is moved
        assert arrival.pick_id.get_referred_object() is pick
        assert new.preferred_origin() is not origin
        assert event.preferred_origin() is origin
        assert new.preferred_origin().arrivals[1] is origin.arrivals[1]

    def test_ordinary_objects_are_frozen(self, ex):
        event = ex.catalog[0]
        plain = ev.Pick(time=UTCDateTime(0), waveform_id=ev.WaveformStreamID("XX", "A"))
        arrival = ev.Arrival(pick_id=plain.resource_id, phase="P")
        origin = event.origins[0].replace(arrivals=[arrival])
        new = event.replace(picks=[plain], origins=[origin])
        assert assert_frozen(new) > 5
        assert new.picks[0] is not plain and new.picks[0] == plain
        assert new.origins[0].arrivals[0].pick_id.get_referred_object() is new.picks[0]
        plain.phase_hint = "S"  # (the caller's own object)
        assert new.picks[0].phase_hint is None


class TestFreezeAndThaw:
    def test_extra_values(self):
        note = Fraction(1, 3)  # (an object of no known kind: held as it is)
        extra = {"a": {"value": {"nested": [1, 2]}, "namespace": "n"}, "b": note}
        plain = ev.Pick()
        plain.extra = extra
        pick = _frozen.freeze(plain)
        assert type(pick.extra["a"]) is _frozen.AttribDict
        assert pick.extra["a"]["value"]["nested"] == [1, 2]
        assert assert_frozen(pick.extra) == 3 and pick.extra["b"] is note
        assert _frozen.thaw(pick).extra == pick.extra
        assert _frozen.thaw(1.0) == 1.0 and _frozen.thaw(None) is None

    def test_shared_objects_stay_shared(self, ex):
        # As in a deepcopy: an object met twice is copied once.
        twice = _frozen.thaw(ex.catalog.append(ex.catalog[0]))
        assert twice[-1] is twice[0] and twice[0] == ex.catalog[0]
        pick = ev.Pick()
        frozen = _frozen.freeze([ev.Event(picks=[pick]), ev.Event(picks=[pick])])
        assert frozen[0].picks[0] is frozen[1].picks[0]

    def test_subclasses_of_obspy_classes(self):
        class MyPick(ev.Pick):
            pass

        pick = _frozen.freeze(MyPick(phase_hint="P"))
        assert type(pick) is _frozen.Pick and pick.phase_hint == "P"
        assert type(_frozen.thaw(pick)) is ev.Pick

    def test_references_to_frozen_objects_outside(self, ex):
        pick = ex.catalog[0].picks[0]
        arrival = ev.Arrival(pick_id=pick.resource_id, phase="P")
        event = _frozen.freeze(
            ev.Event(picks=[pick], origins=[ev.Origin(arrivals=[arrival])])
        )
        assert event.picks[0] is pick
        assert event.origins[0].arrivals[0].pick_id.get_referred_object() is pick
        new = pick.replace(filter_id=ev.ResourceIdentifier("smi:local/f"))
        assert new.filter_id == ev.ResourceIdentifier("smi:local/f")


class TestSubstitute:
    def test_deep(self, located):
        event = located[3]
        origin = event.preferred_origin()
        arrival = origin.arrivals[2]
        cat = located.substitute(arrival, arrival.replace(time_weight=0.0))
        assert cat[3].preferred_origin().arrivals[2].time_weight == 0.0
        assert arrival.time_weight != 0.0
        assert cat[3] is not event and cat[3].picks is event.picks
        assert all(
            a is b for i, (a, b) in enumerate(zip(cat, located, strict=True)) if i != 3
        )
        assert located[3] is event and located[3].preferred_origin() is origin

    def test_events_and_errors(self, located):
        cat = located.substitute(located[0], located[1])
        assert cat[0] is located[1]
        event = located[0]
        assert (
            event.substitute(event.picks[0], event.picks[1]).picks[0]
            is (event.picks[1])
        )
        pick = event.picks[0]
        moved = event.substitute(
            pick.waveform_id, pick.waveform_id.replace(station_code="NEW")
        )
        assert moved.picks[0].waveform_id.station_code == "NEW"
        assert moved.picks[1] is event.picks[1]
        with pytest.raises(ValueError, match="not in the catalog"):
            located.substitute(ev.Pick(), ev.Pick())
        with pytest.raises(ValueError, match="not in the event"):
            event.substitute(located[1].picks[0], ev.Pick())


class TestCatalogMethods:
    def test_list_methods_return_new_catalogs(self, ex):
        cat = ex.catalog
        event = cat[0]
        assert len(cat.append(event)) == 13 and len(cat) == 12
        assert len(cat.extend([event, event])) == 14
        assert len(cat.extend(cat)) == 24
        assert len(cat.clear()) == 0 and len(cat) == 12
        grown = cat
        grown += event
        assert len(grown) == 13 and grown is not cat and len(cat) == 12
        for out in (cat.append(event), cat + cat, cat[:3], cat.clear()):
            assert assert_frozen(out)
        with pytest.raises(TypeError, match="single Event"):
            cat.append(cat)
        with pytest.raises(TypeError, match="list of Event"):
            cat.extend([1])

    def test_filter(self, located):
        late = located.filter(f"time > {located[5].origins[-1].time}")
        assert _frozen.is_frozen(late) and 0 < len(late) < len(located)
        assert (
            late[0]
            is located[
                [str(e.resource_id) for e in located].index(str(late[0].resource_id))
            ]
        )

    def test_empty_errors_are_their_own(self, ex):
        # Substituting one empty error changes that one only.
        cat = ex.catalog
        err = cat[0].picks[0].backazimuth_errors
        out = cat.substitute(err, err.replace(uncertainty=1.5))
        assert out[0].picks[0].backazimuth_errors.uncertainty == 1.5
        assert out[0].picks[0].horizontal_slowness_errors.uncertainty is None
        assert out[0].picks[1].backazimuth_errors.uncertainty is None
        assert out[-1].picks[-1].backazimuth_errors.uncertainty is None

    def test_tuples_are_frozen(self):
        event = ev.Event(picks=[ev.Pick()])
        cat = core.to_catalog(ev.Catalog(events=(event,)))
        assert cat[0] is not event and assert_frozen(cat)
        assert type(_frozen.freeze((event,))) is _frozen.FrozenList

    def test_construction_freezes(self):
        pick = ev.Pick(time=UTCDateTime(0))
        cat = _frozen.Catalog(events=[ev.Event(picks=[pick])], description="d")
        # (catalog, its creation info, event, pick, the pick's 3 errors)
        assert assert_frozen(cat) == 7
        assert cat[0].picks[0] == pick and cat[0].picks[0] is not pick
        assert cat.resource_id.get_referred_object() is cat
        assert _frozen.freeze(cat) is cat
        assert _frozen.freeze([pick])[0] == pick
        assert _frozen.freeze(1.0) == 1.0


class TestObsPyAndObsplus:
    def test_thaw_keeps_plain_mappings(self, located, tmp_path):
        # A catalog ObsPy read holds its namespaces in a dict (None: the
        # default namespace), which an ordinary copy copies.
        path = tmp_path / "located.xml"
        located.write(path, format="QUAKEML")
        plain = obspy.read_events(path)
        assert isinstance(plain.nsmap, dict)
        assert dict(core.to_obspy(plain).nsmap) == plain.nsmap

    def test_quakeml_round_trip(self, located, tmp_path):
        path = tmp_path / "located.xml"
        located.write(path, format="QUAKEML", validate=True)
        plain = tmp_path / "plain.xml"
        core.to_obspy(located).write(plain, format="QUAKEML")
        assert path.read_bytes() == plain.read_bytes()
        back = core.to_catalog(obspy.read_events(path))
        assert len(back) == len(located) and assert_frozen(back)
        assert back[0].picks == located[0].picks
        buf = io.BytesIO()
        located[0].write(buf, format="QUAKEML")
        assert obspy.read_events(io.BytesIO(buf.getvalue()))[0].picks == (
            located[0].picks
        )
        assert_frozen(located)  # (the writer got a copy)

    def test_copies_are_the_object_itself(self, located):
        # Nothing can change it, so a copy is the object (ObsPy's
        # ``Catalog.copy`` included).
        event = located[0]
        for obj in (located, event, event.picks[0], event.picks[0].time_errors):
            assert copy.copy(obj) is obj and copy.deepcopy(obj) is obj
        assert located.copy() is located
        assert event.resource_id.get_referred_object() is event

    def test_pickle(self, located):
        copied = pickle.loads(pickle.dumps(located))
        assert copied == located and assert_frozen(copied)
        for event, before in zip(copied, located, strict=True):
            assert event is not before
            assert event.resource_id.get_referred_object() is event
            origin = event.preferred_origin()
            assert any(origin is o for o in event.origins)
            pick = origin.arrivals[0].pick_id.get_referred_object()
            assert any(pick is p for p in event.picks)
            assert before.preferred_origin() is before.origins[-1]
        pick = pickle.loads(pickle.dumps(located[0].picks[0]))
        assert pick.resource_id.get_referred_object() is pick
        assert (
            located[0].picks[0].resource_id.get_referred_object()
            is (located[0].picks[0])
        )
        assert pickle.loads(pickle.dumps(_frozen.EMPTY)) == []
        rid = pickle.loads(pickle.dumps(pick.resource_id))
        assert type(rid) is ev.ResourceIdentifier and rid == pick.resource_id

    def test_obsplus_extractors(self, located):
        obsplus = pytest.importorskip("obsplus")
        assert len(obsplus.events_to_df(located)) == len(located)
        picks = obsplus.picks_to_df(located)
        assert len(picks) == sum(len(e.picks) for e in located)
        assert len(obsplus.arrivals_to_df(located)) == len(
            T.to_tables(located).arrivals
        )
        pydantic = core.to_pydantic(located)
        assert len(pydantic.events) == len(located)
        assert core.to_catalog(pydantic) == located

    def test_str_and_plot_helpers(self, located):
        assert "12 Event(s)" in str(located)
        assert located[0].short_str()
        assert located.count() == 12


class TestConversions:
    def test_to_obspy_is_ordinary_and_shares_nothing(self, located):
        plain = core.to_obspy(located)
        assert plain == located
        seen = []

        def walk(x):
            if isinstance(x, list):
                assert type(x) is list
                for item in x:
                    walk(item)
            elif isinstance(x, ev.Catalog | AttribDict):
                assert not _frozen.is_frozen(x), type(x)
                seen.append(x)
                for value in x.__dict__.values():
                    walk(value)

        walk(plain)
        frozen_ids = set()

        def ids(x):
            if isinstance(x, list):
                for item in x:
                    ids(item)
            elif isinstance(x, ev.Catalog | AttribDict):
                frozen_ids.add(id(x))
                for value in x.__dict__.values():
                    ids(value)

        ids(located)
        assert not frozen_ids & {id(x) for x in seen}
        assert plain[0].picks[0].time is not located[0].picks[0].time
        plain[0].picks[0].time += 1.0
        plain[0].picks.append(ev.Pick())
        assert plain[0].picks[0].time != located[0].picks[0].time
        assert len(located[0].picks) == len(plain[0].picks) - 1
        origin = plain[0].preferred_origin()
        assert origin is not None and any(origin is o for o in plain[0].origins)
        # Shared frozen values (the empty errors) become objects of their own.
        errors = [p.backazimuth_errors for p in plain[1].picks]
        assert len({id(e) for e in errors}) == len(errors) > 1
        errors[0].uncertainty = 1.0
        assert errors[1].uncertainty is None

    def test_to_catalog(self, ex, located):
        assert_frozen(core.to_catalog(T.to_tables(ex.catalog)))
        again = core.to_catalog(located)
        assert all(a is b for a, b in zip(again, located, strict=True))
        plain = core.to_obspy(located)
        frozen = core.to_catalog(plain)
        assert frozen == plain and assert_frozen(frozen)
        assert core.to_catalog(located[0]) is located[0]


class TestSharing:
    def test_outputs_share_the_frozen_input(self, ex, located):
        # Unchanged objects are the input's: safe, since neither can change.
        for event, before in zip(located, ex.catalog, strict=True):
            assert all(a is b for a, b in zip(event.picks, before.picks, strict=True))
            assert event.origins[0] is before.origins[0]
        assert_frozen(located)
        again = hypo.locate(located, ex.inventory, ex.model, max_iterations=0)
        assert again[0].origins[1] is located[0].origins[1]

    def test_ordinary_input_is_copied_once(self, ex):
        plain = core.to_obspy(ex.catalog)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = hypo.locate(plain, ex.inventory, ex.model)
        assert_frozen(out)
        assert out[0].picks[0] == plain[0].picks[0]
        assert out[0].picks[0] is not plain[0].picks[0]
        plain[0].picks[0].phase_hint = "X"  # (the caller's, not the output's)
        assert out[0].picks[0].phase_hint == "P"
