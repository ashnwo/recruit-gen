"""Piece 18: medical flags. A few prospects carry a known injury history: lower durability,
a small slide on the board, and it's public (not a spoiler)."""
import csv
from collections import Counter

import numpy as np
import pytest
from pydantic import ValidationError

from recruit_gen.cli import write_csv
from recruit_gen.export import story_hints
from recruit_gen.models import SportConfig
from recruit_gen.pipeline import run_pipeline

DUR = "Overall Durability"


@pytest.fixture(scope="module")
def big_class(basketball):
    return [r for seed in range(5) for r in run_pipeline(1000, seed=seed, config=basketball)]


def flagged(players):
    return [r for r in players if r["medical"]]


def test_a_small_share_is_flagged(big_class):
    share = len(flagged(big_class)) / len(big_class)
    assert 0.05 < share < 0.12


def test_big_men_and_very_tall_players_get_flagged_more(big_class):
    rate = lambda g: np.mean([bool(r["medical"]) for r in g])
    assert rate([r for r in big_class if r["position"] == "C"]) > rate([r for r in big_class if r["position"] == "PG"]) * 1.4
    assert rate([r for r in big_class if r["height"] >= 85]) > rate(big_class) * 1.4


def test_injury_types_fit_the_position(big_class):
    c = Counter(r["medical"].split(" (")[0] for r in flagged(big_class) if r["position"] == "C")
    g = Counter(r["medical"].split(" (")[0] for r in flagged(big_class) if r["position"] in ("PG", "SG"))
    feet = ("Foot stress fracture", "Navicular stress fracture")
    share = lambda cnt, names: sum(cnt[n] for n in names) / sum(cnt.values())
    assert share(c, feet) > share(g, feet) * 2
    assert share(g, ("Chronic ankle sprains", "Recurring hamstring strains")) > share(c, ("Chronic ankle sprains", "Recurring hamstring strains"))


def test_flags_lower_durability(big_class):
    dur = lambda g: np.mean([r["ratings"][DUR] for r in g])
    clean = [r for r in big_class if not r["medical"]]
    assert dur(flagged(big_class)) < dur(clean) - 5
    assert all(25 <= r["ratings"][DUR] <= 99 for r in big_class)


def test_teams_slide_flagged_players(big_class):
    under = lambda g: np.mean([r["verdict"] in ("Steal", "Underrated") for r in g])
    clean = [r for r in big_class if not r["medical"]]
    assert under(flagged(big_class)) > under(clean)


def test_medical_is_public_in_csv_and_hints(basketball, tmp_path):
    rs = run_pipeline(300, seed=4, config=basketball)
    out = tmp_path / "class.csv"
    write_csv(rs, out, basketball)                         # no spoilers, still shows medicals
    rows = list(csv.DictReader(open(out)))
    assert "medical" in rows[0]
    hurt = next(r for r in rs if r["medical"])
    assert any(r["medical"] == hurt["medical"] for r in rows)
    assert any("Medical history" in h for h in story_hints(hurt, basketball))
    healthy = next(r for r in rs if not r["medical"])
    assert not any("Medical history" in h for h in story_hints(healthy, basketball))


@pytest.mark.parametrize("breakage, message", [
    (lambda d: d["medicals"].update({"rating": "Toughness"}), "medicals rating 'Toughness'"),
    (lambda d: d["medicals"]["injuries"]["Torn ACL"].update({"durability": [-5, -15]}), "worst, mildest"),
    (lambda d: d["medicals"]["injuries"]["Torn ACL"]["positions"].update({"QB": 2}), "position 'QB'"),
])
def test_settings_mistakes_are_caught(basketball, breakage, message):
    d = basketball.model_dump()
    breakage(d)
    with pytest.raises(ValidationError, match=message):
        SportConfig.model_validate(d)


def test_football_has_no_medicals(football, tmp_path):
    rs = run_pipeline(10, seed=3, config=football)
    assert all(r["medical"] == "" for r in rs)
    out = tmp_path / "fb.csv"
    write_csv(rs, out, football)
    assert "medical" not in next(csv.reader(open(out)))
