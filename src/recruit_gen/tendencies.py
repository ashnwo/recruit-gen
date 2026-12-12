"""2K tendencies (Piece 13): how often a player TRIES each kind of shot or move.

Ratings say how good he is; tendencies say what he looks for. A new player in 2K gets
generic tendencies, so a 45 three-point shooter fires away from deep. Here every
tendency comes from the ratings behind it:

    score    = offset + sum(weight x rating) + archetype nudge + noise    (rating points)
    tendency = `min` at or below zero_at, rising in a straight line to `max` at full_at

Example: Shot Three is 0 at a 50 three-point rating and climbs to 95 at 85, so a
player under 50 almost never shoots threes, and a 70 shooter sits in the middle.
"""
from __future__ import annotations

from recruit_gen.models import SportConfig, TendencyRule


def tendency(rule: TendencyRule, ratings: dict[str, int], nudge: float, noise: float) -> int:
    score = rule.offset + sum(w * ratings[attr] for attr, w in rule.from_.items()) + nudge + noise
    share = min(max((score - rule.zero_at) / (rule.full_at - rule.zero_at), 0.0), 1.0)
    return int(round(rule.min + (rule.max - rule.min) * share))


def tendencies(recruits: list[dict], rng, config: SportConfig) -> list[dict]:
    """Fill in r["tendencies"] for every player (sports without a tendencies section skip this)."""
    t = config.tendencies
    if t is None:
        return recruits
    for r in recruits:
        arch = config.archetypes.get(r.get("archetype") or "")
        nudges = arch.tendencies if arch else {}
        r["tendencies"] = {name: tendency(rule, r["ratings"], nudges.get(name, 0.0), rng.normal(0, t.noise))
                           for name, rule in t.rules.items()}
    return recruits
