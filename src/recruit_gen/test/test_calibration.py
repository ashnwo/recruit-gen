"""Piece 14: starting OVR set by board rank (like real 2K rookies), hidden truth in
potential, and no spoilers in the output unless you ask."""
import csv
import json

import numpy as np
import pytest
from pydantic import ValidationError

from recruit_gen.cli import summary_table, write_csv
from recruit_gen.export import lore_json, story_hints
from recruit_gen.models import SportConfig
from recruit_gen.pipeline import run_pipeline
from recruit_gen.ratings import ovr_target


@pytest.fixture(scope="module")
def boards(basketball):
    """40 draft classes of 60 (the top of the board)."""
    return [r for seed in range(40) for r in run_pipeline(60, seed=700 + seed, config=basketball, top=True)]


def avg(players, key):
    return float(np.mean([r[key] for r in players]))


def band(players, lo, hi):
    return [r for r in players if lo <= r["rank"] <= hi]


# ---- the curve -----------------------------------------------------------------------
def test_curve_reads_between_points(basketball):
    assert ovr_target(1, basketball) == 79
    assert ovr_target(14, basketball) == 72
    assert 72 > ovr_target(20, basketball) > ovr_target(25, basketball) > 69
    assert ovr_target(5000, basketball) == basketball.ratings.ovr_by_rank[1000]


def test_curve_must_go_down(basketball):
    d = basketball.model_dump()
    d["ratings"]["ovr_by_rank"] = {1: 70, 10: 75}
    with pytest.raises(ValidationError, match="must go down"):
        SportConfig.model_validate(d)


# ---- starting OVR follows the board, like real 2K rookies ------------------------------
@pytest.mark.parametrize("lo, hi, low, high", [
    (1, 5, 74, 80),        # top picks ~74-80
    (6, 14, 71, 76),       # rest of the lottery
    (20, 30, 68, 72),      # late first round ~68-72
    (46, 60, 64, 68),      # late second round
])
def test_ovr_by_draft_slot(boards, lo, hi, low, high):
    assert low <= avg(band(boards, lo, hi), "ovr") <= high


def test_hidden_busts_start_like_their_slot(boards, basketball):
    """A bust at #5 still rates like a #5 on day one; his truth shows up later. Compared
    with his own slot, a low OVR never gives a bust away (if anything busts look a bit
    better: overrated prospects lean polished, like the 'can't-miss' guy in real drafts)."""
    vs_slot = lambda g: np.mean([r["ovr"] - ovr_target(r["rank"], basketball) for r in g])
    top30 = band(boards, 1, 30)
    busts = [r for r in top30 if r["verdict"] in ("Bust", "Overrated")]
    steals = [r for r in top30 if r["verdict"] in ("Steal", "Underrated")]
    assert 0 <= vs_slot(busts) - vs_slot(steals) < 2.5


def test_polished_players_start_higher_than_raw_ones(boards, basketball):
    gap = {d: np.mean([r["ovr"] - ovr_target(r["rank"], basketball) for r in boards if r["development"] == d])
           for d in basketball.development.trajectories}
    assert gap["Early Bloomer"] > gap["Steady Climber"] > gap["Late Bloomer"] > gap["Raw Project"]
    assert gap["Early Bloomer"] - gap["Raw Project"] < 6


def test_strengths_keep_their_shape(basketball):
    """Calibration sets the level, not the shape: shooters still shoot, bigs still block."""
    rs = run_pipeline(400, seed=12, config=basketball)
    sg = [r for r in rs if r["position"] == "SG" and r["archetype"] == "Sharpshooter"]
    c = [r for r in rs if r["position"] == "C" and r["archetype"] == "Rim Protector"]
    assert np.mean([r["ratings"]["Three-Point Shot"] for r in sg]) > np.mean([r["ratings"]["Block"] for r in sg]) + 20
    assert np.mean([r["ratings"]["Block"] for r in c]) > np.mean([r["ratings"]["Three-Point Shot"] for r in c]) + 30


# ---- potential carries the truth, blurred ----------------------------------------------
def test_potential_hints_at_the_truth_without_giving_it_away(boards):
    """Compared with others at his slot: most steals show above-average potential and most
    busts below, but not so reliably that potential gives the answer away."""
    typical = {}
    for r in boards:
        typical.setdefault((r["rank"] - 1) // 5, []).append(r["potential"])
    typical = {k: np.median(v) for k, v in typical.items()}
    above = lambda v: np.mean([r["potential"] > typical[(r["rank"] - 1) // 5] for r in boards if r["verdict"] == v])
    assert 0.6 < above("Steal") < 0.85                        # the truth is in there...
    assert 0.05 < above("Bust") < 0.25                        # ...but blurred
    room = lambda v: np.mean([r["potential"] - r["ovr"] for r in boards if r["verdict"] == v])
    assert room("Steal") > room("Bust") + 4


def test_potential_is_never_below_ovr(boards):
    assert all(r["potential"] > r["ovr"] or r["ovr"] == 99 for r in boards)


def test_recruit_sports_keep_the_old_way(football):
    """No ovr_by_rank in football.yaml: OVR still comes from true talent."""
    assert not football.ratings.ovr_by_rank
    rs = run_pipeline(300, seed=3, config=football)
    steals = [r for r in rs if r["verdict"] in ("Steal", "Underrated")]
    busts = [r for r in rs if r["verdict"] in ("Bust", "Overrated")]
    assert avg(steals, "ovr") > avg(busts, "ovr")


# ---- no spoilers unless you ask ------------------------------------------------------
def test_csv_hides_the_truth_by_default(basketball, tmp_path):
    rs = run_pipeline(10, seed=5, config=basketball)
    plain, spoiled = tmp_path / "a.csv", tmp_path / "b.csv"
    write_csv(rs, plain, basketball)
    write_csv(rs, spoiled, basketball, spoilers=True)
    head = lambda p: next(csv.reader(open(p)))
    assert "true_rank" not in head(plain) and "verdict" not in head(plain)
    assert "potential" in head(plain)                         # you type this one in
    assert "true_rank" in head(spoiled) and "verdict" in head(spoiled)


def test_table_hides_the_verdict_by_default(basketball):
    rs = run_pipeline(10, seed=5, config=basketball)
    verdicts = ("Steal", "Underrated", "As Advertised", "Overrated", "Bust")
    assert not any(v in summary_table(rs, 10) for v in verdicts)
    assert "Verdict" in summary_table(rs, 10, spoilers=True)


def test_json_hides_the_truth_by_default(basketball):
    rs = run_pipeline(300, seed=6, config=basketball)
    data = json.loads(json.dumps(lore_json(rs, basketball, 6, False, [])))
    assert all("hidden_truth" not in p["scouting"] for p in data["recruits"])
    text = json.dumps(data)
    assert "hidden gem" not in text and "bust waiting" not in text
    steal = next(r for r in rs if r["verdict"] == "Steal")
    assert not any("hidden gem" in h for h in story_hints(steal, basketball))
    spoiled = lore_json(rs, basketball, 6, False, [], spoilers=True)
    assert all("hidden_truth" in p["scouting"] for p in spoiled["recruits"])
