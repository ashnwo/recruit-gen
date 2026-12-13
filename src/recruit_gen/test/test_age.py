"""Piece 17: growth by age. At the same board slot, older prospects are more finished and
younger ones have more room to grow; scouts lean toward older prospects."""
import numpy as np
import pytest
from collections import Counter

from recruit_gen.export import story_hints
from recruit_gen.pipeline import run_pipeline
from recruit_gen.ratings import frame, ovr_target


@pytest.fixture(scope="module")
def boards(basketball):
    return [r for seed in range(30) for r in run_pipeline(60, seed=1800 + seed, config=basketball, top=True)]


def by_age(players, lo, hi):
    return [r for r in players if lo <= r["age"] <= hi]


def vs_slot(players, config):
    return float(np.mean([r["ovr"] - ovr_target(r["rank"], config) for r in players]))


def room(players):
    return float(np.mean([r["potential"] - r["ovr"] for r in players]))


def test_older_prospects_start_higher_for_their_slot(boards, basketball):
    young, old = by_age(boards, 18, 19), by_age(boards, 21, 23)
    assert vs_slot(old, basketball) > vs_slot(young, basketball) + 1


def test_younger_prospects_have_more_room_to_grow(boards):
    rooms = [room(by_age(boards, a, a)) for a in (18, 19, 20, 21)]
    assert rooms == sorted(rooms, reverse=True)
    assert room(by_age(boards, 18, 19)) > room(by_age(boards, 21, 23)) + 4


def test_scouts_lean_toward_older_prospects(boards):
    def share(g, verdicts):
        c = Counter(r["verdict"] for r in g)
        return sum(c[v] for v in verdicts) / len(g)
    young, old = by_age(boards, 18, 19), by_age(boards, 21, 23)
    assert share(old, ("Bust", "Overrated")) > share(young, ("Bust", "Overrated")) + 0.03
    assert share(young, ("Steal", "Underrated")) > share(old, ("Steal", "Underrated"))


def test_light_for_height_means_more_potential(boards, basketball):
    def wz(r):
        _, _, mw, sw = frame(basketball.positions[r["position"]])
        return (r["weight"] - mw) / sw
    light = [r for r in boards if wz(r) < -1]
    heavy = [r for r in boards if wz(r) > 1]
    assert np.mean([r["potential"] for r in light]) > np.mean([r["potential"] for r in heavy]) + 1.5


def test_draft_slot_calibration_still_holds(boards):
    top5 = [r for r in boards if r["rank"] <= 5]
    late = [r for r in boards if 21 <= r["rank"] <= 30]
    assert 74 <= np.mean([r["ovr"] for r in top5]) <= 80
    assert 68 <= np.mean([r["ovr"] for r in late]) <= 72


def test_age_hints_are_public_info(boards, basketball):
    young = next(r for r in boards if r["age"] <= 18)
    old = next(r for r in boards if r["age"] >= 22)
    assert any("Young for the class" in h for h in story_hints(young, basketball))
    assert any("older prospect" in h for h in story_hints(old, basketball))


def test_football_has_no_age_effects(football):
    assert football.age_effects is None
