"""Piece 12: ratings that hang together.

Archetype roles (a Stretch Big's shooting starts from a forward's level), rating links
(Perimeter Defense follows Lateral Quickness), the archetype label check, wingspans
at ~6% longer than height, and fewer centers near the top of the board.
"""
import numpy as np
import pytest
from pydantic import ValidationError

from recruit_gen.checks import problem_kind, realism_problems
from recruit_gen.models import SportConfig
from recruit_gen.pipeline import build_class, run_pipeline
from recruit_gen.ratings import frame, role_of
from recruit_gen.report import position_targets
from recruit_gen.stages import positions

SHOOTING_LABELS = ("Stretch Big", "Stretch Four", "Stretch Wing", "Sharpshooter")


@pytest.fixture(scope="module")
def big_class(basketball):
    """4,000 prospects spread across the whole board."""
    return [r for seed in range(4) for r in run_pipeline(1000, seed=seed, config=basketball)]


def avg(players, attr):
    return float(np.mean([r["ratings"][attr] for r in players]))


def of(players, **match):
    return [r for r in players if all(r[k] == v for k, v in match.items())]


# ---- settings rules -----------------------------------------------------------------
@pytest.mark.parametrize("breakage, message", [
    (lambda d: d["archetypes"]["Stretch Big"]["roles"].update({"Juggling": "core"}), "role 'Juggling'"),
    (lambda d: d["attributes"]["links"].update({"Steal": ["Moonwalk", 0.3]}), "links 'Moonwalk'"),
    (lambda d: d["attributes"]["links"].update({"Lateral Quickness": ["Speed", 0.3]}), "can't both follow and lead"),
    (lambda d: d["attributes"]["links"].update({"Hustle": ["Speed", 0.3]}), "fixed rating"),
    (lambda d: d["checks"]["signature"].update({"Wizard": ["Block"]}), "signature archetype 'Wizard'"),
    (lambda d: d["checks"]["signature"].update({"Rim Protector": ["Swatting"]}), "rating 'Swatting'"),
])
def test_typos_in_new_settings_are_caught(basketball, breakage, message):
    d = basketball.model_dump()
    breakage(d)
    with pytest.raises(ValidationError, match=message):
        SportConfig.model_validate(d)


def test_link_weight_must_be_between_0_and_1(basketball):
    d = basketball.model_dump()
    d["attributes"]["links"]["Perimeter Defense"] = ["Lateral Quickness", 1.5]
    with pytest.raises(ValidationError):
        SportConfig.model_validate(d)


# ---- archetype roles ------------------------------------------------------------------
def test_archetype_role_wins_over_the_position(basketball):
    c = basketball.positions["C"]
    stretch, rim = basketball.archetypes["Stretch Big"], basketball.archetypes["Rim Protector"]
    assert role_of("Three-Point Shot", c, rim, basketball) == "low"          # center's own role
    assert role_of("Three-Point Shot", c, stretch, basketball) == "major"    # Stretch Big's role
    assert role_of("Free Throw", c, None, basketball) == "major"             # position override
    pf_point = basketball.archetypes["Point Forward"]
    pf = basketball.positions["PF"]
    assert role_of("Pass Accuracy", pf, pf_point, basketball) == "core"      # single rating beats group
    assert role_of("Pass Vision", pf, pf_point, basketball) == "major"       # group role


def test_stretch_bigs_can_shoot(big_class):
    stretch = of(big_class, position="C", archetype="Stretch Big")
    rim = of(big_class, position="C", archetype="Rim Protector")
    assert avg(stretch, "Three-Point Shot") >= 60
    assert avg(stretch, "Three-Point Shot") > avg(rim, "Three-Point Shot") + 25
    four = of(big_class, position="PF", archetype="Stretch Four")
    assert avg(four, "Three-Point Shot") >= 60


def test_point_forwards_can_pass(big_class):
    for pos in ("SF", "PF"):
        g = of(big_class, position=pos, archetype="Point Forward")
        assert avg(g, "Pass Accuracy") > np.mean([r["ovr"] for r in g])


def test_free_throws_vary_less_by_position_than_threes(big_class):
    """Big men shoot free throws worse than guards, but nowhere near as much worse as threes."""
    sg = of(big_class, position="SG")
    c = [r for r in of(big_class, position="C") if r["archetype"] != "Stretch Big"]
    ft_gap = avg(sg, "Free Throw") - avg(c, "Free Throw")
    three_gap = avg(sg, "Three-Point Shot") - avg(c, "Three-Point Shot")
    assert 0 < ft_gap < three_gap / 2
    assert avg(c, "Free Throw") > avg(c, "Three-Point Shot") + 15      # bigs: FT well above their 3PT


# ---- rating links -----------------------------------------------------------------
def test_perimeter_defense_follows_lateral_quickness(basketball, big_class):
    guards = [r for r in big_class if r["position"] in ("PG", "SG")]
    linked = np.corrcoef(*[[r["ratings"][a] for r in guards] for a in ("Lateral Quickness", "Perimeter Defense")])[0, 1]
    # Since Piece 14 (OVR set by board rank) less of this comes from talent level alone,
    # so the link does most of the work: ~0.35 without it, ~0.55 with it.
    assert linked >= 0.5
    # Same seed without the link: same draws, weaker connection.
    attrs = basketball.attributes.model_copy(update={"links": {}})
    unlinked_cfg = basketball.model_copy(update={"attributes": attrs})
    plain = [r for seed in range(4) for r in run_pipeline(1000, seed=seed, config=unlinked_cfg)
             if r["position"] in ("PG", "SG")]
    unlinked = np.corrcoef(*[[r["ratings"][a] for r in plain] for a in ("Lateral Quickness", "Perimeter Defense")])[0, 1]
    assert linked > unlinked + 0.05


def test_speed_and_lateral_quickness_move_together(big_class):
    g = of(big_class, position="SF")
    assert np.corrcoef([r["ratings"]["Speed"] for r in g], [r["ratings"]["Lateral Quickness"] for r in g])[0, 1] > 0.7


# ---- archetype label check ----------------------------------------------------------
def test_every_label_matches_the_ratings(basketball, big_class):
    margin, need = basketball.checks.signature_margin, basketball.checks.signature
    for r in big_class:
        for attr in need.get(r["archetype"], []):
            assert r["ratings"][attr] >= r["ovr"] - margin, (r["archetype"], attr, r["ratings"][attr], r["ovr"])


def test_mislabeled_player_is_caught(basketball):
    p = dict(build_class(1, seed=3, config=basketball).recruits[0])
    p["archetype"] = "Stretch Big"
    p["ratings"] = {**p["ratings"], "Three-Point Shot": p["ovr"] - 12}
    problems = realism_problems(p, basketball)
    assert any("Stretch Big Three-Point Shot" in x for x in problems)
    assert problem_kind(next(x for x in problems if "below OVR" in x)) == "Stretch Big Three-Point Shot"


def test_label_check_rarely_needs_a_rebuild(basketball):
    res = build_class(1000, seed=21, config=basketball)
    label_rejects = [j for j in res.rejects if "below OVR" in j["reasons"]]
    assert len(label_rejects) <= 10            # about 0.2% of players


# ---- bodies and the board ---------------------------------------------------------
def test_wingspans_run_about_6_percent_longer_than_height(basketball, big_class):
    for pos, cfg in basketball.positions.items():
        g = of(big_class, position=pos)
        extra = np.mean([r["wingspan"] - r["height"] for r in g])
        assert abs(extra - 0.06 * frame(cfg)[0]) < 0.45, (pos, round(extra, 2))


def test_centers_are_rarer_at_the_top_of_the_board(basketball):
    lottery = position_targets(list(range(1, 15)), basketball)["C"]
    assert 0.10 < lottery < 0.14                         # ~1.5-2 centers per lottery
    picks = [r for seed in range(30) for r in run_pipeline(14, seed=200 + seed, config=basketball, top=True)]
    share = np.mean([r["position"] == "C" for r in picks])
    assert share < basketball.positions["C"].share


def test_unranked_players_ignore_the_tilt(basketball):
    out = positions([{} for _ in range(20_000)], np.random.default_rng(5), basketball)
    assert abs(np.mean([r["position"] == "C" for r in out]) - basketball.positions["C"].share) < 0.015
