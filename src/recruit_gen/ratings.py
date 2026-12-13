"""2K-style ratings (Piece 6).

  skill rating = level middle + level spread x talent + group bonus + archetype mod + noise
  body rating  = position base + athletic x A + height x H + weight x W + talent x T + noise
  links        = a linked rating also picks up part of its source's random part
                 (Perimeter Defense follows Lateral Quickness)
  role         = archetype role > archetype group role > position override > position group role
  OVR          = weighted average: core skills count most, low skills not at all
  potential    = center + per_sd x (mostly TRUE) talent (+ noise), never below OVR

"talent" for ratings is CURRENT ability. High school recruits: true talent minus his
development gap. Draft classes (ovr_by_rank): set so OVR lands on the target for his
board rank, like real 2K rookie ratings; the hidden truth lives in potential.
It's on a bell-curve scale for ranked recruits: 0 = typical ranked recruit,
+3 = the very best, -3 = the bottom of the rankings.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm, skewnorm

from recruit_gen.models import PositionConfig, SportConfig


def frame(pos: PositionConfig) -> tuple[float, float, float, float]:
    """Average height, height spread, average weight and weight spread at a position."""
    h = pos.height
    if h.distribution == "skewnormal":
        mean_h, sd_h = skewnorm.mean(h.a, h.loc, h.scale), skewnorm.std(h.a, h.loc, h.scale)
    else:
        mean_h, sd_h = h.loc, h.scale
    w = pos.weight
    mean_w = w.at_ref + w.lbs_per_inch * (mean_h - w.ref_height)
    sd_w = math.sqrt(w.sd ** 2 + (w.lbs_per_inch * sd_h) ** 2)
    return float(mean_h), float(sd_h), float(mean_w), sd_w


def talent_index(true_z: float, config: SportConfig) -> float:
    """Population talent score -> bell-curve score among ranked recruits.
    Where would his true talent rank him? Turn that rank into a normal score."""
    t = config.talent
    share = t.population * norm.sf(true_z) / t.pool_size     # true rank as a share of the pool
    return float(norm.isf(min(max(share, 1e-4), 0.999)))


def role_of(attr: str, pos: PositionConfig, arch, config: SportConfig) -> str:
    """How much a skill rating matters for this player (core / major / minor / low / none).
    The archetype wins over the position, and a single rating wins over its group."""
    group = config.attributes.group_of[attr]
    roles = arch.roles if arch else {}
    return roles.get(attr) or roles.get(group) or pos.overrides.get(attr) \
        or pos.roles.get(group, config.ratings.default_role)


def mean_gap(config: SportConfig) -> float:
    """Average development gap. Added back so a typical ranked recruit's CURRENT talent is 0."""
    tr = config.development.trajectories.values()
    return sum(x.weight * x.gap for x in tr) / sum(x.weight for x in tr)


def seen_index(rank: int, config: SportConfig) -> float:
    """What scouts see: his board rank as a bell-curve score among ranked players."""
    pool = config.talent.pool_size
    return float(norm.isf(min(max((rank - 0.5) / pool, 1e-6), 1 - 1e-6)))


def ovr_target(rank: int, config: SportConfig) -> float:
    """Starting OVR for a board rank, read off ovr_by_rank along a log scale."""
    points = sorted(config.ratings.ovr_by_rank.items())
    if rank <= points[0][0]:
        return points[0][1]
    for (r0, v0), (r1, v1) in zip(points, points[1:]):
        if rank <= r1:
            f = (math.log(rank) - math.log(r0)) / (math.log(r1) - math.log(r0))
            return v0 + f * (v1 - v0)
    return points[-1][1]


def rate(r: dict, rng, config: SportConfig) -> None:
    """Fill in ratings, ovr and potential for one recruit.

    Every random part (athleticism, group strengths, per-rating noise) is drawn once, so
    his strengths and weaknesses have a fixed shape. Then his current ability sets the
    level: either straight from true talent, or (draft classes, ovr_by_rank) solved so his
    OVR lands on the target for his board rank: what 2K does with real rookies."""
    rc, attrs = config.ratings, config.attributes
    pos = config.positions[r["position"]]
    arch = config.archetypes.get(r.get("archetype", ""))
    mods = arch.mods if arch else {}
    shift = arch.shift if arch else {}
    group_of = attrs.group_of
    calibrated = bool(rc.ovr_by_rank)

    true_t = talent_index(r["true_z"], config)
    seen_t = seen_index(r["rank"], config)
    a = rc.athletic_from_talent
    # Athleticism is visible: on a draft board it follows what scouts see.
    expected_athletic = a * (seen_t if calibrated else true_t) + shift.get("athletic", 0.0)
    athletic = expected_athletic + math.sqrt(1 - a * a) * rng.normal()
    mean_h, sd_h, mean_w, sd_w = frame(pos)
    hz, wz = (r["height"] - mean_h) / sd_h, (r["weight"] - mean_w) / sd_w

    group_bonus = {g: rng.normal(0, rc.group_spread) for g in attrs.groups}
    noise, fixed = {}, {}
    for attr in attrs.order:
        if attr in attrs.fixed:
            mu, sd = attrs.fixed[attr]
            fixed[attr] = rng.normal(mu, sd)
        else:
            noise[attr] = rng.normal(0, rc.attr_noise)
    roles = {attr: role_of(attr, pos, arch, config) for attr in group_of}
    weights = {attr: rc.ovr_weights.get(roles[attr], 0.0) if attr in group_of else pos.ovr_body.get(attr, 0.0)
               for attr in attrs.order}

    luck = {}                  # the random part: how far each rating landed from what was expected
    for attr in attrs.order:
        if attr in attrs.body:
            luck[attr] = attrs.body[attr].athletic * (athletic - expected_athletic) + noise[attr]
        elif attr in group_of:
            luck[attr] = group_bonus[group_of[attr]] + noise[attr]

    def build(current: float) -> dict[str, float]:
        raw = {}
        for attr in attrs.order:
            if attr in attrs.body:
                load = attrs.body[attr]
                v = (pos.body.get(attr, 50) + load.athletic * athletic + load.height * hz
                     + load.weight * wz + load.talent * current + noise[attr])
            elif attr in attrs.fixed:
                v = fixed[attr]
            else:
                middle, spread = rc.levels[roles[attr]]
                v = middle + spread * current + luck[attr]
            raw[attr] = v + mods.get(attr, 0.0)
        for target, (source, weight) in attrs.links.items():
            raw[target] += weight * luck[source]
        return {attr: min(max(v, rc.min), rc.max) for attr, v in raw.items()}

    def ovr_of(values: dict[str, float]) -> float:
        den = sum(weights.values())
        return sum(weights[k] * v for k, v in values.items()) / den if den else rc.min

    if calibrated:
        # Polished players start a bit above their slot, raw ones a bit below.
        ready = rc.ready_points * (mean_gap(config) - r["gap"])
        ae = config.age_effects
        if ae is not None and r.get("age") is not None:
            ready += ae.ovr_per_year * (r["age"] - ae.pivot)       # older = more finished
        target = ovr_target(r["rank"], config) + ready + rng.normal(0, rc.ovr_noise)
        lo, hi = -8.0, 10.0                    # OVR rises with current ability: bisect
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ovr_of(build(mid)) < target else (lo, mid)
        current = (lo + hi) / 2
    else:
        current = true_t - r["gap"] + mean_gap(config)

    out = {attr: int(round(v)) for attr, v in build(current).items()}
    if r.get("durability_hit") and config.medicals is not None:            # known injury history
        attr = config.medicals.rating
        out[attr] = int(min(max(out[attr] + r["durability_hit"], rc.min), rc.max))
    r["ratings"] = out
    r["ovr"] = int(round(ovr_of(out))) if sum(weights.values()) else rc.min

    # Potential carries the hidden truth (blurred by truth_weight and noise), so how good he
    # really is shows up as the seasons go by, not on day one.
    p = rc.potential
    idx = p.truth_weight * true_t + (1 - p.truth_weight) * seen_t
    pot = p.center + p.per_sd * idx + rng.normal(0, p.noise)
    ae = config.age_effects
    if ae is not None and r.get("age") is not None:
        pot -= ae.potential_per_year * (r["age"] - ae.pivot)         # younger = more room to grow
        pot -= ae.frame_potential * min(max(wz, -2.0), 2.0)          # light for his height = filling out
    pot = int(round(min(max(pot, p.min), p.max)))
    r["potential"] = max(pot, min(r["ovr"] + 1, rc.max))     # ceiling is never below current

    if config.dev_traits is not None:        # e.g. College Football: Normal / Impact / Star / Elite
        dv = config.dev_traits
        score = true_t + rng.normal(0, dv.noise)
        r["dev_trait"] = next((name for name, need in dv.levels.items() if score >= need),
                              list(dv.levels)[-1])
    if config.forty is not None:             # 40-yard dash from the speed rating
        f = config.forty
        t = f.at_95 + (95 - out[f.rating]) * f.per_point + rng.normal(0, f.noise)
        r["forty"] = round(min(max(t, f.min), f.max), 2)
