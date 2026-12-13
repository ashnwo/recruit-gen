"""Medical flags (Piece 18): a few prospects carry a known injury history.

  - About `rate` of prospects are flagged; more often big men (foot trouble) and very
    tall players. Injury types lean by position (bigs: feet and back; guards: knees, ankles).
  - A flag lowers his durability rating, the one 2K uses for injury risk, so whether he
    stays healthy plays out in your save.
  - Teams discount medicals, so flagged players slide a little on the board (some become
    believable steals).
  - Teams see the medicals, so this is public information: it shows in the CSV
    (`medical`) and the backstory hints. Not a spoiler.
"""
from __future__ import annotations

from recruit_gen.models import SportConfig
from recruit_gen.sampling import WeightedPicker


def medicals(recruits: list[dict], rng, config: SportConfig) -> list[dict]:
    m = config.medicals
    if m is None:
        return recruits
    when = WeightedPicker(m.when)
    pickers: dict[str, WeightedPicker] = {}
    for r in recruits:
        pos = r["position"]
        chance = m.rate * m.position_mult.get(pos, 1.0)
        if m.tall is not None and r["height"] >= m.tall[0]:
            chance *= m.tall[1]
        if rng.random() >= min(chance, 1.0):
            continue
        if pos not in pickers:
            pickers[pos] = WeightedPicker({n: i.weight * i.positions.get(pos, 1.0) for n, i in m.injuries.items()})
        name = pickers[pos].pick(rng)
        inj = m.injuries[name]
        r["medical"] = f"{name} ({when.pick(rng)})"
        r["durability_hit"] = int(rng.integers(inj.durability[0], inj.durability[1] + 1))   # working value
        r["medical_slide"] = inj.slide                                                    # working value
    return recruits
