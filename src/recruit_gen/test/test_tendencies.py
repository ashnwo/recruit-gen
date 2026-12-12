"""Piece 13: 2K tendencies from ratings (how often a player TRIES each shot or move)."""
import csv
import json

import numpy as np
import pytest
from pydantic import ValidationError

from recruit_gen.cli import write_csv
from recruit_gen.models import SportConfig, TendencyRule
from recruit_gen.pipeline import run_pipeline
from recruit_gen.tendencies import tendency


@pytest.fixture(scope="module")
def big_class(basketball):
    return [r for seed in range(3) for r in run_pipeline(1000, seed=seed, config=basketball)]


def T(players, name):
    return float(np.mean([r["tendencies"][name] for r in players]))


def of(players, **match):
    return [r for r in players if all(r[k] == v for k, v in match.items())]


# ---- the ramp ---------------------------------------------------------------------
def test_ramp_goes_from_min_to_max():
    rule = TendencyRule.model_validate({"from": {"Three-Point Shot": 1}, "zero_at": 50, "full_at": 85, "max": 95})
    at = lambda v: tendency(rule, {"Three-Point Shot": v}, nudge=0.0, noise=0.0)
    assert at(40) == 0 and at(50) == 0
    assert at(85) == 95 and at(99) == 95
    assert at(60) < at(70) < at(80)
    assert at(67.5) == round(95 / 2)


def test_negative_weights_make_a_versus_tendency():
    rule = TendencyRule.model_validate({"from": {"Standing Dunk": 1, "Three-Point Shot": -1},
                                        "offset": 50, "zero_at": 25, "full_at": 75})
    roller = tendency(rule, {"Standing Dunk": 80, "Three-Point Shot": 30}, 0.0, 0.0)
    popper = tendency(rule, {"Standing Dunk": 45, "Three-Point Shot": 75}, 0.0, 0.0)
    assert roller == 100 and popper == 0


# ---- settings rules ---------------------------------------------------------------
@pytest.mark.parametrize("breakage, message", [
    (lambda d: d["tendencies"]["rules"]["Shot Three"]["from_"].update({"Moonball": 1}), "rating 'Moonball'"),
    (lambda d: d["archetypes"]["Stretch Big"]["tendencies"].update({"Skyhook": 5}), "tendency 'Skyhook'"),
    (lambda d: d["tendencies"]["rules"]["Shot Three"].update({"full_at": 40}), "must be above zero_at"),
    (lambda d: d["tendencies"]["rules"]["Shot Three"].update({"min": 50, "max": 20}), "must be at least min"),
])
def test_typos_and_bad_ramps_are_caught(basketball, breakage, message):
    d = basketball.model_dump()
    breakage(d)
    with pytest.raises(ValidationError, match=message):
        SportConfig.model_validate(d)


# ---- the problems from your save -----------------------------------------------------
def test_poor_shooters_almost_never_shoot_threes(big_class):
    """The Minor problem: under 50 from three = a three-point tendency near zero."""
    poor = [r for r in big_class if r["ratings"]["Three-Point Shot"] < 50]
    assert len(poor) > 500
    assert T(poor, "Shot Three") < 1
    assert np.mean([r["tendencies"]["Shot Three"] > 10 for r in poor]) < 0.01
    assert T(poor, "Spot Up Shot Three") < 1 and T(poor, "Drive Pull Up Three") < 1


def test_better_shooters_shoot_more_threes(big_class):
    bands = [[r for r in big_class if lo <= r["ratings"]["Three-Point Shot"] < hi]
             for lo, hi in ((50, 60), (60, 70), (70, 80), (80, 100))]
    values = [T(b, "Shot Three") for b in bands]
    assert values == sorted(values)
    assert values[-1] > 75


def test_stretch_bigs_shoot_and_pop_rim_protectors_roll(big_class):
    stretch = of(big_class, position="C", archetype="Stretch Big")
    rim = of(big_class, position="C", archetype="Rim Protector")
    assert T(stretch, "Shot Three") > 25 and T(rim, "Shot Three") < 2
    assert T(stretch, "Roll Vs. Pop") < 40 < 80 < T(rim, "Roll Vs. Pop")     # high = rolls


def test_post_scorers_post_up_and_guards_dont(big_class):
    post = [r for r in big_class if r["archetype"] == "Post Scorer"]
    guards = [r for r in big_class if r["position"] in ("PG", "SG")]
    assert T(post, "Post Up") > 50 and T(guards, "Post Up") < 5


def test_slashers_drive_more_than_shooters(big_class):
    slash = of(big_class, position="SG", archetype="Slasher")
    shoot = of(big_class, position="SG", archetype="Sharpshooter")
    assert T(slash, "Drive") > T(shoot, "Drive") + 15
    assert T(shoot, "Spot Up Shot Three") > T(slash, "Spot Up Shot Three") + 25


def test_pull_ups_need_a_handle(big_class):
    """Two players who shoot equally well: the better ball handler pulls up more."""
    shooters = [r for r in big_class if 68 <= r["ratings"]["Three-Point Shot"] <= 74]
    handle = np.median([r["ratings"]["Ball Handle"] for r in shooters])
    good = [r for r in shooters if r["ratings"]["Ball Handle"] > handle]
    poor = [r for r in shooters if r["ratings"]["Ball Handle"] <= handle]
    assert T(good, "Drive Pull Up Three") > T(poor, "Drive Pull Up Three") + 5


def test_bigs_crash_the_glass(big_class):
    assert T(of(big_class, position="C"), "Crash") > T(of(big_class, position="PG"), "Crash") + 25


# ---- output -------------------------------------------------------------------------
def test_csv_has_tendency_columns_after_the_ratings(basketball, tmp_path):
    out = tmp_path / "class.csv"
    write_csv(run_pipeline(10, seed=2, config=basketball), out, basketball)
    with open(out) as f:
        header = next(csv.reader(f))
    names = [basketball.tendencies.prefix + t for t in basketball.tendencies.rules]
    start = header.index(names[0])
    assert header[start:start + len(names)] == names            # in the settings' order
    assert header.index(basketball.attributes.order[-1]) == start - 1     # right after the ratings
    assert "T: Driving Layup" in header and "Driving Layup" in header   # no clash


def test_every_value_is_0_to_100(big_class, basketball):
    for r in big_class[:500]:
        assert set(r["tendencies"]) == set(basketball.tendencies.rules)
        assert all(0 <= v <= 100 for v in r["tendencies"].values())


def test_football_has_no_tendencies(football, tmp_path):
    rs = run_pipeline(10, seed=3, config=football)
    assert all(r["tendencies"] == {} for r in rs)
    out = tmp_path / "fb.csv"
    write_csv(rs, out, football)
    with open(out) as f:
        assert not any(h.startswith("T: ") for h in next(csv.reader(f)))


def test_json_includes_tendencies(basketball):
    from recruit_gen.export import lore_json
    data = lore_json(run_pipeline(5, seed=4, config=basketball), basketball, seed=4, top=True, requests=[])
    player = json.loads(json.dumps(data))["recruits"][0]
    assert "Shot Three" in player["ratings"]["tendencies"]
