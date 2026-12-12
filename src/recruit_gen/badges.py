"""Starter badges (Piece 15).

2K doesn't hand badges to players you create: your prospects came in with 0-2. MyNBA
may add badges as players improve, but rookies start well behind real ones. So each
player gets a small starter set:

  1. Every badge his ratings and height qualify for, at the highest tier he reaches
     (2K26's MyPLAYER requirements), capped at max_tier for rookies.
  2. How many he keeps comes from his OVR (count_by_ovr, +/- count_noise), so it follows
     the draft board: ~3-8 for lottery picks, ~0-2 late in the draft.
  3. He keeps his best: furthest up the tiers (x the badge's weight, so generic athletic
     badges like Pogo Stick don't crowd out what he's known for). Rookies get one tier
     below what they reach (step_down), never below Bronze.
  4. Generational prospects (OVR >= generational.min_ovr) get a few extra, and their
     best badges move up a tier.

Badges come only from ratings you can see, so they don't give away the hidden truth.
"""
from __future__ import annotations

from recruit_gen.models import BadgeRule, SportConfig


def tier_reached(rule: BadgeRule, ratings: dict[str, int], height: int, tiers: list[str]) -> int:
    """Highest tier index this player reaches for one badge (-1 = not eligible)."""
    lo, hi = rule.height
    if not lo <= min(max(height, 69), 88) <= hi:          # 2K's builder runs 5'9" to 7'4"
        return -1
    per_attr = [sum(ratings[attr] >= t for t in steps) - 1 for attr, steps in rule.need.items()]
    return min(per_attr) if rule.mode == "all" else max(per_attr)


def how_far(rule: BadgeRule, ratings: dict[str, int]) -> float:
    """How far up the tiers he is, with fractions: 1.0 = just made Bronze, 1.5 = halfway to
    Silver. Measured in tiers, not points, so badges with easy requirements don't win."""
    def one(value: int, steps: list[int]) -> float:
        done = sum(value >= t for t in steps)
        if done == 0:
            return 0.0
        if done == len(steps):
            return float(done)
        return done + (value - steps[done - 1]) / (steps[done] - steps[done - 1])
    parts = [one(ratings[attr], steps) for attr, steps in rule.need.items()]
    return min(parts) if rule.mode == "all" else max(parts)


def badge_count(ovr: int, config: SportConfig) -> float:
    points = sorted(config.badges.count_by_ovr.items())
    if ovr <= points[0][0]:
        return points[0][1]
    for (o0, c0), (o1, c1) in zip(points, points[1:]):
        if ovr <= o1:
            return c0 + (ovr - o0) / (o1 - o0) * (c1 - c0)
    return points[-1][1]


def badges(recruits: list[dict], rng, config: SportConfig) -> list[dict]:
    """Fill in r["badges"] (name -> tier, best first). Sports without a badges section skip."""
    b = config.badges
    if b is None:
        return recruits
    top = b.tiers.index(b.max_tier)
    for r in recruits:
        earned = []
        for name, rule in b.rules.items():
            tier = tier_reached(rule, r["ratings"], r["height"], b.tiers)
            if tier >= 0:
                tier = min(max(tier - b.step_down, 0), top)
                earned.append((tier, rule.weight * how_far(rule, r["ratings"]), name))
        earned.sort(key=lambda x: (-x[1], x[2]))
        n = int(round(badge_count(r["ovr"], config))) + int(rng.integers(-b.count_noise, b.count_noise + 1))
        gen = b.generational
        is_generational = gen is not None and r["ovr"] >= gen.min_ovr
        if is_generational:
            n += gen.extra
        keep = earned[:max(n, 0)]
        if is_generational:
            keep = [(min(t + 1, top) if i < gen.upgrade else t, x, name) for i, (t, x, name) in enumerate(keep)]
        r["badges"] = {name: b.tiers[t] for t, _, name in keep}
    return recruits
