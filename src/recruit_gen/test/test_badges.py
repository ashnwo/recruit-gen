"""Piece 15: starter badges from ratings, count by draft slot, a better stack for
generational prospects."""
import csv

import numpy as np
import pytest
from pydantic import ValidationError

from recruit_gen.badges import how_far, tier_reached
from recruit_gen.cli import badge_text, write_csv
from recruit_gen.models import BadgeRule, SportConfig
from recruit_gen.pipeline import run_pipeline

TIERS = ["Bronze", "Silver", "Gold", "Hall of Fame", "Legend"]


@pytest.fixture(scope="module")
def boards(basketball):
    return [r for seed in range(40) for r in run_pipeline(60, seed=1200 + seed, config=basketball, top=True)]


def count(players):
    return float(np.mean([len(r["badges"]) for r in players]))


def band(players, lo, hi):
    return [r for r in players if lo <= r["rank"] <= hi]


# ---- the requirement rules -------------------------------------------------------------
def test_tier_reached_and_or_rules():
    both = BadgeRule(need={"Strength": [60, 67, 75, 83, 97], "Driving Layup": [70, 80, 90, 96, 97]})
    either = BadgeRule(need={"Driving Dunk": [64, 70, 80, 89, 97], "Standing Dunk": [60, 75, 84, 92, 98]}, mode="any")
    assert tier_reached(both, {"Strength": 80, "Driving Layup": 72}, 78, TIERS) == 0     # AND: weakest decides
    assert tier_reached(both, {"Strength": 59, "Driving Layup": 99}, 78, TIERS) == -1
    assert tier_reached(either, {"Driving Dunk": 50, "Standing Dunk": 85}, 84, TIERS) == 2   # OR: best decides


def test_height_limits():
    mini = BadgeRule(need={"Three-Point Shot": [71, 82, 94, 97, 99]}, height=(69, 75))
    assert tier_reached(mini, {"Three-Point Shot": 85}, 74, TIERS) == 1
    assert tier_reached(mini, {"Three-Point Shot": 85}, 78, TIERS) == -1


def test_how_far_counts_in_tiers_not_points():
    rule = BadgeRule(need={"Three-Point Shot": [73, 85, 92, 95, 99]})
    assert how_far(rule, {"Three-Point Shot": 72}) == 0
    assert how_far(rule, {"Three-Point Shot": 73}) == 1.0
    assert how_far(rule, {"Three-Point Shot": 79}) == pytest.approx(1.5)
    assert how_far(rule, {"Three-Point Shot": 99}) == 5.0


@pytest.mark.parametrize("breakage, message", [
    (lambda d: d["badges"]["rules"]["Deadeye"]["need"].update({"Moonball": [1, 2, 3, 4, 5]}), "rating 'Moonball'"),
    (lambda d: d["badges"]["rules"]["Deadeye"]["need"].update({"Three-Point Shot": [73, 85]}), "needs 5 thresholds"),
    (lambda d: d["badges"]["rules"]["Deadeye"]["need"].update({"Three-Point Shot": [90, 85, 92, 95, 99]}), "go up tier by tier"),
    (lambda d: d["badges"].update({"max_tier": "Platinum"}), "isn't one of the tiers"),
])
def test_settings_mistakes_are_caught(basketball, breakage, message):
    d = basketball.model_dump()
    breakage(d)
    with pytest.raises(ValidationError, match=message):
        SportConfig.model_validate(d)


# ---- how many, by draft slot -------------------------------------------------------
@pytest.mark.parametrize("lo, hi, low, high", [(1, 14, 3, 8), (15, 30, 1.5, 4), (46, 60, 0, 2)])
def test_badge_count_follows_the_board(boards, lo, hi, low, high):
    assert low <= count(band(boards, lo, hi)) <= high


def test_generational_prospects_get_a_better_stack(boards, basketball):
    gen_ovr = basketball.badges.generational.min_ovr
    gen = [r for r in boards if r["ovr"] >= gen_ovr]
    near = [r for r in boards if gen_ovr - 2 <= r["ovr"] < gen_ovr]
    assert len(gen) >= 10
    assert count(gen) > count(near) + 1.5
    gold = lambda g: np.mean([sum(t == "Gold" for t in r["badges"].values()) for r in g])
    assert gold(gen) > gold(near) + 1


def test_rookies_rarely_carry_gold(boards, basketball):
    regular = [r for r in boards if r["ovr"] < basketball.badges.generational.min_ovr]
    tiers = [t for r in regular for t in r["badges"].values()]
    assert np.mean([t == "Gold" for t in tiers]) < 0.08
    assert not {"Hall of Fame", "Legend"} & set(tiers)


# ---- the right badges for the player --------------------------------------------------
def test_every_badge_is_earned(boards, basketball):
    """He only gets badges his ratings and height qualify for (rookies one tier lower)."""
    b = basketball.badges
    for r in boards[:600]:
        for name, tier in r["badges"].items():
            reached = tier_reached(b.rules[name], r["ratings"], r["height"], b.tiers)
            assert reached >= 0, (name, r["ratings"])
            assert b.tiers.index(tier) <= min(reached + 1, b.tiers.index(b.max_tier))


def test_badges_fit_the_archetype(boards):
    def share(arch, badge_names):
        g = [r for r in boards if r["archetype"] == arch and r["badges"]]
        return np.mean([bool(set(r["badges"]) & badge_names) for r in g])
    shooting = {"Deadeye", "Set Shot Specialist", "Limitless Range", "Shifty Shooter", "Mini Marksman"}
    rim = {"Paint Patroller", "High-Flying Denier", "Post Lockdown"}
    post = {"Post-Up Poet", "Hook Specialist", "Post Fade Phenom", "Post Powerhouse"}
    assert share("Sharpshooter", shooting) > 0.8
    assert share("Rim Protector", rim) > 0.6
    assert share("Post Scorer", post) > 0.8


def test_athletic_badges_dont_crowd_out_skills(boards):
    from collections import Counter
    top5 = [name for name, _ in Counter(b for r in boards for b in r["badges"]).most_common(5)]
    assert "Pogo Stick" not in top5 and "Slippery Off-Ball" not in top5


# ---- output -----------------------------------------------------------------------------
def test_csv_has_one_readable_badges_column_at_the_end(basketball, tmp_path):
    rs = run_pipeline(14, seed=2, config=basketball, top=True)
    out = tmp_path / "class.csv"
    write_csv(rs, out, basketball)
    rows = list(csv.DictReader(open(out)))
    assert list(rows[0])[-1] == "badges"
    assert rows[0]["badges"] == badge_text(rs[0]["badges"])
    assert all(" (" in part for part in rows[0]["badges"].split("; ") if part)


def test_badge_text():
    assert badge_text({"Deadeye": "Silver", "Dimer": "Bronze"}) == "Deadeye (Silver); Dimer (Bronze)"
    assert badge_text({}) == ""


def test_football_has_no_badges(football, tmp_path):
    rs = run_pipeline(10, seed=3, config=football)
    assert all(r["badges"] == {} for r in rs)
    out = tmp_path / "fb.csv"
    write_csv(rs, out, football)
    assert "badges" not in next(csv.reader(open(out)))
