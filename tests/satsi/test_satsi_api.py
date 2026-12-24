"""`seis.source.satsi.stress_tensor` on catalogs of every kind."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from satsi_helpers import apart, directions, mechanisms, random_axes, tables
from satsi_helpers import stress as stress_of

import seis.source.satsi as satsi
from seis import core
from seis.warnings import EventSkippedWarning, PoorFitWarning

STRESS = [
    "n_mechanisms",
    "tensor",
    "s1_azimuth",
    "s1_plunge",
    "s1_uncertainty",
    "s2_azimuth",
    "s2_plunge",
    "s2_uncertainty",
    "s3_azimuth",
    "s3_plunge",
    "s3_uncertainty",
    "shmax_azimuth",
    "shmax_uncertainty",
    "phi",
    "phi_uncertainty",
    "confidence_level",
    "misfit_angle",
    "condition_number",
    "plane_spread",
    "converged",
]
PLANES = [
    "event_id",
    "focal_mechanism_id",
    "fault_plane",
    "strike",
    "dip",
    "rake",
    "probability",
    "misfit_angle",
]


@pytest.fixture(scope="module")
def group():
    rng = np.random.default_rng(5)
    axes = random_axes(rng)
    *planes, _ = mechanisms(rng, axes, 0.4, 60, swap=0.5)
    return axes, planes


def test_the_stress_and_the_planes(group):
    axes, given = group
    stress, planes = satsi.stress_tensor(tables(*given), n_bootstrap=200)
    assert list(stress) == STRESS
    assert list(planes) == PLANES and len(planes) == 60
    assert stress["n_mechanisms"] == 60 and stress["confidence_level"] == 95
    s1 = directions(stress["s1_azimuth"], stress["s1_plunge"])
    assert apart(s1, axes[0]) < stress["s1_uncertainty"]
    assert planes["event_id"].tolist() == [f"event/{i}" for i in range(60)]
    assert planes["focal_mechanism_id"][3] == "mechanism/3"
    np.testing.assert_array_equal(planes["strike"], given[0])
    # the numbers of the arrays
    out = stress_of(*given, n_bootstrap=200)
    assert set(out) - set(stress) == {"planes", "samples"}
    assert all(np.array_equal(stress[k], out[k]) for k in STRESS)


@pytest.mark.parametrize("kind", ["obspy", "pydantic"])
def test_catalogs_give_the_same(group, kind):
    given = tables(*group[1])
    convert = {"obspy": core.to_catalog, "pydantic": core.to_pydantic}[kind]
    want = satsi.stress_tensor(given, n_bootstrap=20)
    got = satsi.stress_tensor(convert(given), n_bootstrap=20)
    for name in STRESS:
        np.testing.assert_allclose(got[0][name], want[0][name], rtol=1e-6)
    numbers = ["fault_plane", "strike", "dip", "rake", "misfit_angle"]
    pd.testing.assert_frame_equal(got[1][numbers], want[1][numbers], rtol=1e-6)


def test_the_preferred_plane_is_the_one_given(group):
    """With plane 2 preferred and known to be the fault, the result is that
    of the second planes."""
    given = tables(*group[1], preferred_plane=2.0)
    stress, planes = satsi.stress_tensor(
        given, fault_plane_probability=1.0, n_bootstrap=0
    )
    second = given.focal_mechanisms[["strike_2", "dip_2", "rake_2"]].to_numpy().T
    want = stress_of(*second.copy(), fault_plane_probability=1.0, n_bootstrap=0)
    assert (planes["fault_plane"] == 2).all()
    np.testing.assert_array_equal(planes["dip"], second[1])
    assert stress["phi"] == want["phi"]
    # and known not to be: plane 1
    _, planes = satsi.stress_tensor(given, fault_plane_probability=0.0, n_bootstrap=0)
    assert (planes["fault_plane"] == 1).all()
    np.testing.assert_allclose(planes["dip"], group[1][1], atol=1e-6)
    # and less probable than plane 1, whose probability is then given
    _, planes = satsi.stress_tensor(given, fault_plane_probability=0.3, n_bootstrap=0)
    assert (planes["fault_plane"] == 1).all()
    assert planes["probability"].tolist() == [0.7] * 60


def test_known_faults_are_named(group):
    """Of two planes the catalog must say which is the fault; one plane alone is
    the fault."""
    given = tables(*group[1])
    options = dict(fault_plane_probability=1.0, n_bootstrap=0)
    groups = dict.fromkeys(given.events["event_id"], 1)
    wanted = "no preferred_plane .*, got 1.0 with 60 event.* event/2 and 57 more$"
    with pytest.raises(ValueError, match=wanted):
        satsi.stress_tensor(given, **options)
    with pytest.raises(ValueError, match=wanted):
        satsi.stress_field(given, groups=groups, **options)
    rows = given.focal_mechanisms
    want = stress_of(*group[1], **options)["phi"]
    for known in (
        rows.assign(preferred_plane=1),
        rows.drop(columns=["strike_2", "dip_2", "rake_2"]),
    ):
        stress, planes = satsi.stress_tensor({"focal_mechanisms": known}, **options)
        assert stress["phi"] == want and (planes["fault_plane"] == 1).all()


def test_mechanisms_that_are_too_alike():
    """Faults that scatter about one direction, 17 degrees from S1: it is far off,
    with a warning. Faults of any direction in the same stress: it is right, without."""
    rng = np.random.default_rng(1)
    axes = random_axes(rng)
    normals = axes[0] + 0.3 * axes[2] + 0.1 * rng.normal(size=(60, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    alike, varied = (
        tables(*mechanisms(rng, axes, 0.5, 60, swap=0.5, normals=n)[:3])
        for n in (normals, None)
    )
    with pytest.warns(PoorFitWarning, match="^condition_number .*, above 2.8: .*alike"):
        stress, _ = satsi.stress_tensor(alike)
    s1 = directions(stress["s1_azimuth"], stress["s1_plunge"])
    assert apart(s1, axes[0]) > 20 > 2 * stress["s1_uncertainty"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stress, _ = satsi.stress_tensor(varied)
    s1 = directions(stress["s1_azimuth"], stress["s1_plunge"])
    assert apart(s1, axes[0]) < stress["s1_uncertainty"]


def test_whether_the_choice_of_the_planes_came_to_rest(group):
    given = tables(*group[1])
    for choose, n_iterations, expected in (
        (False, None, True),
        (True, None, True),
        (True, 1, False),
    ):
        out = stress_of(
            *group[1], choose_planes=choose, n_bootstrap=0, _n_iterations=n_iterations
        )
        assert out["converged"] is expected
    stress, _ = satsi.stress_tensor(given, choose_planes=True, n_bootstrap=0)
    assert stress["converged"] is True
    ids = given.events["event_id"]
    for n, expected in ((60, True), (2, False)):
        # (two mechanisms determine no stress)
        stress, _, _ = satsi.stress_field(
            given,
            groups=dict.fromkeys(ids[:n], 1),
            choose_planes=True,
            n_bootstrap=0,
        )
        assert stress.attrs["converged"] is expected


def test_one_mechanism_per_event(group):
    """The preferred mechanism, else the first; events without are left out."""
    strike, dip, rake = (x[:10] for x in group[1])
    rows = tables(strike, dip, rake).focal_mechanisms
    more = rows.iloc[[0, 1]].assign(resource_id=["other/0", "other/1"], strike_1=5.0)
    rows = pd.concat([rows, more], ignore_index=True)
    rows.loc[4, "strike_1"] = np.nan
    events = pd.DataFrame({"event_id": [*rows["event_id"][:10], "event/none"]})
    events["preferred_focal_mechanism_id"] = ["other/0", *[""] * 10]
    catalog = core.EventTables(events=events, focal_mechanisms=rows)
    with pytest.warns(EventSkippedWarning, match="2 event.*event/4, event/none"):
        stress, planes = satsi.stress_tensor(catalog, n_bootstrap=0)
    assert stress["n_mechanisms"] == len(planes) == 9
    assert planes["focal_mechanism_id"][:2].tolist() == ["other/0", "mechanism/1"]
    assert planes["strike"][0] == 5.0
    assert "event/4" not in set(planes["event_id"])


def test_hash_mechanisms():
    """What HASH returns goes in as it is. The example's events share one
    mechanism, which a warning and the spread of the planes tell."""
    import seis.locate.hypoinverse as hypo
    import seis.source.hash as hash
    from seis import examples

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    found = hash.focal_mechanisms(located, ex.inventory, ex.model)
    with pytest.warns(PoorFitWarning, match="too alike to determine the stress"):
        stress, planes = satsi.stress_tensor(found, n_bootstrap=10)
    assert stress["plane_spread"] < 18
    assert stress["n_mechanisms"] == len(planes) == len(found.events)


def test_errors_come_before_the_catalog_is_read(group):
    with pytest.raises(ValueError, match="n_bootstrap"):
        satsi.stress_tensor(None, n_bootstrap=-1)
    with pytest.raises(ValueError, match="fault_plane_probability: must be from 0"):
        satsi.stress_tensor(None, fault_plane_probability=2.0)
    with pytest.raises(ValueError, match="fault_plane_probability: expected a number"):
        satsi.stress_tensor(None, fault_plane_probability=[0.5, 1.0])
    # Planes that are known stay.
    for known in (0.0, 1.0):
        for run in (satsi.stress_tensor, satsi.stress_field):
            with pytest.raises(ValueError, match="above 0 and below 1 with choose_pl"):
                run(None, fault_plane_probability=known, choose_planes=True)
    for run in (satsi.stress_tensor, satsi.stress_field):
        for name in ("confidence_level", "n_bootstrap", "seed"):
            with pytest.raises(ValueError, match=f"^{name}: must be given, got None"):
                run(None, **{name: None})
        with pytest.raises(ValueError, match="confidence_level: must be in per cent"):
            run(None, confidence_level=0.95)
    with pytest.raises(ValueError, match="the 2 mechanisms do not determine"):
        satsi.stress_tensor(tables(*(x[:2] for x in group[1])))


def test_the_choice_of_the_planes(group):
    """The settings weigh the planes only with ``choose_planes``."""
    given = tables(*group[1])
    options = dict(choose_planes=True, n_bootstrap=0)
    _, planes = satsi.stress_tensor(given, **options)
    assert planes["probability"].nunique() > 10
    _, same = satsi.stress_tensor(given, **options, settings=dict(satsi.SETTINGS))
    pd.testing.assert_frame_equal(planes, same)
    _, other = satsi.stress_tensor(given, **options, settings={"friction": [0.1]})
    assert (planes["probability"] != other["probability"]).any()
    with pytest.raises(ValueError, match=r"friction.*choose_planes False"):
        satsi.stress_tensor(given, settings={"friction": [0.6]})
    with pytest.raises(ValueError, match="instability_weight, friction"):
        satsi.stress_tensor(given, choose_planes=True, settings={"seed": 1})
