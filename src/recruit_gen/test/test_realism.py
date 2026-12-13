"""Piece 19: the realism report. Compares each class with real drafts and flags anything
outside normal ranges, so you can look before you build."""
import copy

import pytest
from pydantic import ValidationError

from recruit_gen.models import SportConfig
from recruit_gen.pipeline import run_pipeline
from recruit_gen.report import format_realism, realism_report


@pytest.fixture(scope="module")
def healthy(basketball):
    return [run_pipeline(60, seed=7000 + s, config=basketball, top=True) for s in range(60)]


def off(checks):
    return [c.label for c in checks if c.off]


def test_healthy_classes_rarely_trip_a_check(healthy, basketball):
    tripped = sum(bool(off(realism_report(rs, basketball))) for rs in healthy)
    assert tripped / len(healthy) <= 0.15


def test_every_check_shows_up_for_a_full_draft(healthy, basketball):
    labels = [c.label for c in realism_report(healthy[0], basketball)]
    assert "OVR, picks 1-5" in labels and "OVR, picks 31-60" in labels
    assert "Three-Point Shot, C average" in labels
    assert any("Bigs who can't shoot" in x for x in labels) and "7-footers" in labels
    assert any("Wingspan minus height" in x for x in labels) and "Cs in the top 14" in labels


@pytest.mark.parametrize("damage, flagged", [
    (lambda r: r["ratings"].update({"Three-Point Shot": r["ratings"]["Three-Point Shot"] - 15})
     if r["position"] == "SG" else None, "Three-Point Shot, SG average"),
    (lambda r: r.update({"ovr": r["ovr"] - 6}) if r["rank"] <= 5 else None, "OVR, picks 1-5"),
    (lambda r: r.update({"height": 85}), "7-footers"),
    (lambda r: r.update({"wingspan": r["height"] + 10}), "Freak wingspans (+9 in or more)"),
    (lambda r: r.update({"position": "C"}) if r["rank"] <= 14 else None, "Cs in the top 14"),
    (lambda r: r["ratings"].update({"Three-Point Shot": 30}) if r["position"] in ("PF", "C") else None,
     "Bigs who can't shoot (PF/C under 50 from three)"),
])
def test_each_check_catches_its_problem(healthy, basketball, damage, flagged):
    rs = copy.deepcopy(healthy[1])
    assert flagged not in off(realism_report(rs, basketball))
    for r in rs:
        damage(r)
    assert flagged in off(realism_report(rs, basketball))


def test_a_broken_setting_gets_flagged(basketball):
    """Wingspans set far too long in the settings: the report notices."""
    positions = {p: c.model_copy(update={"wingspan": (c.wingspan[0] + 3, c.wingspan[1])})
                 for p, c in basketball.positions.items()}
    checks = basketball.checks.model_copy(update={"wingspan_vs_height": (-2, 20)})
    broken = basketball.model_copy(update={"positions": positions, "checks": checks})
    assert "Wingspan minus height, average (in)" in off(realism_report(run_pipeline(60, seed=5, config=broken, top=True), basketball))


def test_small_groups_are_skipped(basketball):
    rs = run_pipeline(30, seed=9, config=basketball)          # a spread across the whole board
    checks = realism_report(rs, basketball)
    assert len(checks) < 8
    assert not any(c.label == "Cs in the top 14" for c in checks)


def test_report_text(healthy, basketball):
    text = format_realism(realism_report(healthy[2], basketball), custom=False)
    assert text.startswith("Realism check vs. real drafts")
    assert "normal" in text
    rs = copy.deepcopy(healthy[2])
    for r in rs:
        r["height"] = 86
    text = format_realism(realism_report(rs, basketball), custom=False)
    assert "<- !" in text and "Look at these before you build" in text
    assert "Custom requests" in format_realism(realism_report(rs, basketball), custom=True)


@pytest.mark.parametrize("breakage, message", [
    (lambda d: d["realism"]["averages"].update({"Moonball": {"PG": [1, 2]}}), "averages rating 'Moonball'"),
    (lambda d: d["realism"]["averages"]["Three-Point Shot"].update({"QB": [1, 2]}), "averages position 'QB'"),
    (lambda d: d["realism"]["shares"].append({"label": "x", "range": [0, 1], "height_at_least": 84,
                                              "wingspan_extra_at_least": 9}), "exactly one condition"),
])
def test_settings_mistakes_are_caught(basketball, breakage, message):
    d = basketball.model_dump()
    breakage(d)
    with pytest.raises(ValidationError, match=message):
        SportConfig.model_validate(d)


def test_football_has_no_realism_report(football):
    assert realism_report(run_pipeline(20, seed=1, config=football), football) == []
    assert format_realism([], custom=False) == ""
