from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator

Ethnicity = Literal["Black", "White", "Hispanic", "Asian", "Polynesian"]
ETHNICITIES: tuple[str, ...] = Ethnicity.__args__
Role = Literal["core", "major", "minor", "low", "none"]   # how important a skill group is at a position
Weight = Annotated[float, Field(gt=0)]          # a relative weight: any positive number
Share = Annotated[float, Field(ge=0, le=1)]     # a fraction from 0 to 1


def check_adds_to_one(mix: dict, what: str) -> dict:
    total = sum(mix.values())
    if abs(total - 1.0) > 0.01:
        raise ValueError(f"{what} adds up to {total:.3f}; it must add up to 1")
    return mix


Rating = Annotated[int, Field(ge=1, le=99)]


class Recruit(BaseModel):
    """The contract every finished recruit must meet.
    Field order = CSV column order (the 2K ratings get flattened onto the end)."""
    rank: int = Field(ge=1)              # national rank (scouted); for draft sports, the big board
    projection: str = ""                 # draft sports: Lottery / 1st round / 2nd round / Undrafted
    projected_pick: Optional[int] = Field(default=None, ge=1)   # draft sports: projected pick number
    stars: Optional[int] = Field(default=None, ge=1, le=5)      # draft sports: high school stars (background)
    rating: Optional[float] = Field(default=None, ge=0, le=101) # 247-style rating, e.g. 98.6
    first_name: str = Field(min_length=1)   # the name he goes by (CJ, Trey, DeAndre...)
    last_name: str = Field(min_length=1)
    suffix: str                          # "", Jr., II, III, IV
    position: str
    secondary_position: str              # "" if none
    pos_rank: int = Field(ge=1)          # rank among this class's players at his position
    team: str = ""                       # where he plays now (draft sports): Duke, Real Madrid...
    level: str = ""                      # College / Overseas pro / NBL Next Stars / Overtime Elite / G League
    class_year: str = ""                 # college players: Fr / So / Jr / Sr
    age: Optional[int] = Field(default=None, ge=14, le=30)
    archetype: str
    ovr: Rating                          # current overall
    potential: Rating                    # "Potential": his ceiling
    dev_trait: str = ""                  # Normal / Impact / Star / Elite (sports that use them)
    development: str                     # Early Bloomer / Steady Climber / Late Bloomer / Raw Project
    growth: str                          # Low / Medium / High / Very High
    medical: str = ""                    # injury history teams know about ("" = clean)
    height: int = Field(ge=60, le=96)    # inches; outside 5'0"-8'0" = something broke
    height_ft: str                       # same height written like 6'5"
    weight: int = Field(ge=100, le=400)  # lbs; outside this = something broke
    wingspan: Optional[float] = Field(default=None, ge=60, le=104)   # inches
    wingspan_ft: str = ""
    forty: Optional[float] = Field(default=None, ge=4.0, le=7.0)   # 40-yard dash (sports that use it)
    ethnicity: Ethnicity
    hometown: str                        # "Atlanta, GA" or "Lagos, Nigeria"
    origin: str                          # state code (GA) or country code (NGA)
    state_rank: int = Field(ge=1)        # rank among this class's players from the same state/country
    high_school: str
    true_rank: int = Field(ge=1)         # where his REAL talent would rank him (hidden from scouts)
    verdict: str                         # Steal / Underrated / As Advertised / Overrated / Bust
    ratings: dict[str, Rating]           # 2K attributes, e.g. {"Three-Point Shot": 74, ...}
    tendencies: dict[str, Annotated[int, Field(ge=0, le=100)]] = {}   # 2K tendencies (sports that use them)
    badges: dict[str, str] = {}          # starter badges: name -> tier, best first (sports that use them)

    @model_validator(mode="after")
    def ceiling_not_below_current(self):
        if self.potential < self.ovr:
            raise ValueError(f"potential {self.potential} is below ovr {self.ovr}")
        return self


# ---- height distributions (Days 8-14) ------------------------------------------
class NormalParams(BaseModel):
    loc: float
    scale: float = Field(gt=0)
    distribution: Literal["normal"]


class SkewNormalParams(BaseModel):
    loc: float
    scale: float = Field(gt=0)
    distribution: Literal["skewnormal"]
    a: float


PhysicalsConfig = Annotated[
    NormalParams | SkewNormalParams,
    Field(discriminator="distribution"),
]

# PhysicalsConfig is a *label* for "one of these two classes", not a class itself,
# so you can't call PhysicalsConfig(...). A TypeAdapter is the tool that reads the
# "distribution" field and builds the right class.
_physicals_adapter = TypeAdapter(PhysicalsConfig)


def parse_physicals_config(data: dict) -> NormalParams | SkewNormalParams:
    """Plain dict -> NormalParams or SkewNormalParams. Raises ValidationError if wrong."""
    return _physicals_adapter.validate_python(data)


# ---- per-position bodies (Piece 2) ---------------------------------------------
class WeightParams(BaseModel):
    """Weight moves with height: center = at_ref + lbs_per_inch * (height - ref_height)."""
    ref_height: float = Field(gt=0)
    at_ref: float = Field(gt=0)
    lbs_per_inch: float = Field(ge=0)
    sd: float = Field(gt=0)


class OriginOverride(BaseModel):
    """rate of players at this position come from these places instead (Australian punters)."""
    rate: Share
    states: dict[str, Weight] = {}
    countries: dict[str, Weight] = {}


class PositionConfig(BaseModel):
    share: float = Field(gt=0, le=1)
    height: PhysicalsConfig
    weight: WeightParams
    ethnicity: dict[Ethnicity, Share]    # mix for US-born players at this position
    secondary: dict[str, Share] = {}     # second position -> chance ("" = none)
    wingspan: Optional[tuple[float, Annotated[float, Field(ge=0)]]] = None   # [inches past height, spread]
    roles: dict[str, Role] = {}          # skill group -> role
    overrides: dict[str, Role] = {}      # single rating -> role
    body: dict[str, float] = {}          # body rating starting points
    ovr_body: dict[str, Annotated[float, Field(ge=0)]] = {}
    archetypes: dict[str, Weight] = {}
    elite_tilt: float = Field(default=0.0, le=0)   # below 0 = rarely ranked near the top
    origin_override: Optional["OriginOverride"] = None   # some positions come from special places

    @field_validator("ethnicity")
    @classmethod
    def ethnicity_adds_to_one(cls, mix):
        return check_adds_to_one(mix, "ethnicity mix")


# ---- places (Piece 4): configs/shared/places.yaml -------------------------------
class StateInfo(BaseModel):
    name: str
    cities: dict[str, Weight] = Field(min_length=1)
    eth_mult: dict[Ethnicity, Annotated[float, Field(ge=0)]] = {}   # nudges the ethnicity odds


class CountryInfo(BaseModel):
    name: str
    cities: dict[str, Weight] = Field(min_length=1)
    ethnicity: dict[Ethnicity, Share]
    name_pools: dict[Ethnicity, dict[str, Weight]] = {}   # group -> {pool: weight}

    @field_validator("ethnicity")
    @classmethod
    def ethnicity_adds_to_one(cls, mix):
        return check_adds_to_one(mix, "country ethnicity mix")


class SchoolPattern(BaseModel):
    text: str
    weight: Weight


class SchoolNames(BaseModel):
    patterns: list[SchoolPattern] = Field(min_length=1)
    international: str
    directions: list[str] = Field(min_length=1)
    namesakes: list[str] = Field(min_length=1)
    saints: list[str] = Field(min_length=1)


class PlacesData(BaseModel):
    default_eth_mult: dict[Ethnicity, Annotated[float, Field(ge=0)]] = {}   # for states that don't say
    states: dict[str, StateInfo] = Field(min_length=1)
    countries: dict[str, CountryInfo] = {}
    schools: SchoolNames


# ---- names (Piece 5): configs/shared/names/names.yaml ------------------------------
US_NAME_POOLS = {"us_white", "us_black", "us_hispanic", "us_asian"}


class FitRules(BaseModel):
    min_group_births: float = Field(ge=0)
    min_group_share: Share
    surname_min_group_people: float = Field(ge=0)
    surname_min_group_share: Share
    cross_mix: Share
    polynesian_us_min_births: float = Field(ge=0)


class DistinctiveRules(BaseModel):
    distinctive_share: Share
    distinctive_boost: dict[Literal["low", "normal", "high"], Annotated[float, Field(ge=0)]]
    style_rate: Share
    camel_share: Share
    prefixes: list[str]
    roots: list[str]


class NicknameRules(BaseModel):
    initials_rate: Share
    initials: dict[str, Weight]
    dotted_share: Share
    trey_rate: Share


class NamePool(BaseModel):
    first: list[str] = Field(min_length=1)
    last: list[str] = Field(min_length=1)


class Heritage(BaseModel):
    groups: list[Ethnicity] = Field(min_length=1)
    heritage_first_share: Share
    pools: list[str] = []                # also use these hand-built pools' names
    surnames: list[str] = []
    surname_prefixes: list[str] = []
    first: list[str] = []
    reserve_first: bool = False          # these first names are ONLY for this heritage
    suffixes: bool = False               # allow Jr./II/III
    default_for: Optional[Ethnicity] = None
    max_white_share: Optional[Share] = None        # skip listed surnames that are common white names
    mainstream_max_share: Share = 0.6              # "mainstream" first names stay below this group share
    mainstream_min_births: float = Field(default=1000, ge=0)   # ...and are at least this common
    mainstream_max_hispanic: Optional[Share] = None            # ...and aren't this Hispanic
    auto_first_min_share: Optional[Share] = None   # also count first names at least this typical
    surname_patterns: list[str] = []               # regexes for unlisted surnames
    first_patterns: list[str] = []                 # regexes for first names that belong here


class NamesConfig(BaseModel):
    folder: Path                         # where first_names.csv / surnames.csv live (set by the loader)
    fit: FitRules
    distinctive: DistinctiveRules
    sharpen: dict[Literal["white", "black", "hispanic", "asian"], Annotated[float, Field(ge=0)]]
    nicknames: NicknameRules
    suffix_rates: dict[str, dict[str, Share]]
    never_use: list[str] = []
    famous_names: list[str] = []
    rejoin_prefixes: dict[str, str] = {}   # prefix -> separator ("-" or ". ")
    rejoin_remainders: list[str] = []
    pools: dict[str, NamePool] = {}
    heritage: dict[str, Heritage] = {}

    @model_validator(mode="after")
    def heritage_pools_exist(self):
        for name, h in self.heritage.items():
            missing = [p for p in h.pools if p not in self.pools]
            if missing:
                raise ValueError(f"heritage '{name}' uses unknown pools: {', '.join(missing)}")
        if "default" not in self.suffix_rates:
            raise ValueError("suffix_rates needs a 'default' entry")
        return self


# ---- where a sport's players come from (Piece 4) ---------------------------------
class OriginsConfig(BaseModel):
    international_rate: Share
    states: dict[str, Weight] = Field(min_length=1)
    countries: dict[str, Weight] = {}

    @model_validator(mode="after")
    def countries_if_international(self):
        if self.international_rate > 0 and not self.countries:
            raise ValueError("international_rate is above 0 but no countries are listed")
        return self


class PrepConfig(BaseModel):
    rate: Share
    star_boost: dict[int, Annotated[float, Field(ge=0)]] = {}
    international_rate: Share
    schools: dict[str, Weight] = Field(min_length=1)


class StarBand(BaseModel):
    stars: int = Field(ge=1, le=5)
    last_rank: int = Field(ge=1)
    rating: tuple[float, float]          # (best, worst) rating inside this band

    @model_validator(mode="after")
    def best_rating_first(self):
        if self.rating[0] < self.rating[1]:
            raise ValueError(f"{self.stars}-star rating range must go best to worst, got {list(self.rating)}")
        return self


class VerdictCutoffs(BaseModel):
    """How many times better/worse the true rank must be than the scouted rank."""
    steal: float = Field(gt=1)
    underrated: float = Field(gt=1)
    overrated: float = Field(gt=1)
    bust: float = Field(gt=1)
    min_gap: int = Field(ge=0)        # and at least this many rank spots apart

    @model_validator(mode="after")
    def extremes_are_bigger(self):
        if self.steal < self.underrated or self.bust < self.overrated:
            raise ValueError("steal must be >= underrated and bust must be >= overrated")
        return self


class TalentConfig(BaseModel):
    international_error_mult: float = Field(default=1.0, ge=1)
    population: int = Field(gt=0)
    pool_size: int = Field(gt=0)
    scout_error: float = Field(ge=0)
    stars: list[StarBand] = Field(min_length=1)
    verdicts: VerdictCutoffs

    @model_validator(mode="after")
    def bands_make_sense(self):
        if self.pool_size > self.population:
            raise ValueError("pool_size can't be bigger than population")
        last = [b.last_rank for b in self.stars]
        if last != sorted(last) or len(set(last)) != len(last):
            raise ValueError(f"star bands must go best to worst with growing last_rank, got {last}")
        if last[-1] < self.pool_size:
            raise ValueError(f"the last star band must cover the whole pool (last_rank >= {self.pool_size})")
        return self


# ---- development, ratings, archetypes (Piece 6) ----------------------------------
class Trajectory(BaseModel):
    weight: Weight
    gap: float = Field(ge=0)             # current ability below ceiling, in talent units
    bias: float                          # scouting bias, in scouting errors (+ = overrated)
    noise: float = Field(ge=0)           # extra scouting uncertainty
    growth: str


class DevelopmentConfig(BaseModel):
    gap_spread: float = Field(ge=0)
    trajectories: dict[str, Trajectory] = Field(min_length=1)


class PotentialRules(BaseModel):
    center: float
    per_sd: float
    noise: float = Field(ge=0)
    min: int
    max: int
    # How much potential comes from his TRUE talent vs. what scouts see (1 = all truth).
    # Below 1 blurs it, so potential hints at steals and busts without giving them away.
    truth_weight: float = Field(default=1.0, ge=0, le=1)


class RatingsConfig(BaseModel):
    default_role: Role = "low"           # role for skill groups a position doesn't list
    min: int = Field(ge=1)
    max: int = Field(le=99)
    levels: dict[Role, tuple[float, Annotated[float, Field(ge=0)]]]   # role -> [middle, spread]
    group_spread: float = Field(ge=0)
    attr_noise: float = Field(ge=0)
    ovr_weights: dict[Role, Annotated[float, Field(ge=0)]]
    potential: PotentialRules
    athletic_from_talent: float = Field(ge=0, lt=1)
    # Draft classes: starting OVR set by board rank, like real 2K rookie ratings.
    # {rank: OVR} points, read along a log scale between them (flat past the ends).
    # Empty = OVR comes from true talent instead (high school recruits).
    ovr_by_rank: dict[int, float] = {}
    ovr_noise: float = Field(default=1.5, ge=0)      # player-to-player wobble around the curve
    ready_points: float = Field(default=3.0, ge=0)   # OVR points per unit of development gap
                                                     # (polished players a bit above, raw below)

    @field_validator("ovr_by_rank")
    @classmethod
    def better_ranks_rate_higher(cls, v: dict[int, float]) -> dict[int, float]:
        ranks = sorted(v)
        if ranks and ranks[0] < 1:
            raise ValueError("ovr_by_rank ranks start at 1")
        values = [v[k] for k in ranks]
        if values != sorted(values, reverse=True):
            raise ValueError("ovr_by_rank must go down as rank goes up (#1 rates highest)")
        return v


class DevTraitsConfig(BaseModel):
    """Trait levels from TRUE talent (+ noise), checked top-down: first one he reaches."""
    noise: float = Field(ge=0)
    levels: dict[str, float] = Field(min_length=1)


class FortyConfig(BaseModel):
    """40-yard dash from a speed rating: at_95 + (95 - rating) x per_point (+ noise)."""
    rating: str
    at_95: float
    per_point: float
    noise: float = Field(ge=0)
    min: float
    max: float


class BodyLoad(BaseModel):
    athletic: float = 0.0
    height: float = 0.0
    weight: float = 0.0
    talent: float = 0.0


class AttributesConfig(BaseModel):
    order: list[str] = Field(min_length=1)
    groups: dict[str, list[str]] = Field(min_length=1)
    # target rating -> [source rating, weight]. The target picks up `weight` x the source's
    # random part (how far the source landed above or below what was expected for him).
    # Example: Perimeter Defense follows Lateral Quickness, so slow players rarely defend well.
    links: dict[str, tuple[str, Annotated[float, Field(ge=0, le=1)]]] = {}
    body: dict[str, BodyLoad] = {}
    fixed: dict[str, tuple[float, Annotated[float, Field(ge=0)]]] = {}

    @model_validator(mode="after")
    def every_attribute_has_one_home(self):
        homes = Counter([a for lst in self.groups.values() for a in lst] + list(self.body) + list(self.fixed))
        doubled = [a for a, n in homes.items() if n > 1]
        missing = [a for a in self.order if a not in homes]
        extra = [a for a in homes if a not in self.order]
        if doubled or missing or extra:
            raise ValueError(f"attributes don't line up: in two places {doubled}, "
                             f"not in any group {missing}, not in order {extra}")
        return self

    @property
    def group_of(self) -> dict[str, str]:
        return {a: g for g, lst in self.groups.items() for a in lst}


class ArchetypeConfig(BaseModel):
    mods: dict[str, float] = {}
    # Role changes for players of this style, by skill group or single rating. They win over
    # the position's roles: a Stretch Big's shooting matters like a forward's, not a center's.
    roles: dict[str, Role] = {}
    # Tendency nudges, in rating points added to the tendency's score (Stretch Bigs pop).
    tendencies: dict[str, float] = {}
    shift: dict[Literal["height", "weight", "athletic", "wingspan"], float] = {}


# ---- tendencies (Piece 13) ---------------------------------------------------------
class TendencyRule(BaseModel):
    """score   = offset + sum(weight x rating) + archetype nudge + noise   (in rating points)
    tendency = min at or below zero_at, rising in a straight line to max at full_at."""
    from_: dict[str, float] = Field(alias="from", min_length=1)
    offset: float = 0.0
    zero_at: float
    full_at: float
    min: float = Field(default=0.0, ge=0, le=100)
    max: float = Field(default=100.0, ge=0, le=100)

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def ramp_goes_up(self):
        if self.full_at <= self.zero_at:
            raise ValueError(f"full_at ({self.full_at}) must be above zero_at ({self.zero_at})")
        if self.max < self.min:
            raise ValueError(f"max ({self.max}) must be at least min ({self.min})")
        return self


class TendenciesConfig(BaseModel):
    noise: float = Field(default=3.0, ge=0)     # random wobble in the score, in rating points
    prefix: str = "T: "                         # CSV column prefix (some names match ratings)
    rules: dict[str, TendencyRule] = Field(min_length=1)  # in the game's edit-screen order


# ---- realism report (Piece 19) ------------------------------------------------------------
class OvrBand(BaseModel):
    ranks: tuple[int, int]
    ovr: tuple[float, float]             # normal range for the band's average OVR


class ShareCheck(BaseModel):
    """Share of players meeting ONE condition, among `positions` (all if empty)."""
    label: str
    range: tuple[float, float]
    positions: list[str] = []
    rating: Optional[str] = None
    below: Optional[float] = None        # rating < below
    at_least: Optional[float] = None     # rating >= at_least
    height_at_least: Optional[int] = None
    wingspan_extra_at_least: Optional[float] = None   # wingspan - height

    @model_validator(mode="after")
    def one_condition(self):
        conds = [self.rating is not None and (self.below is not None) != (self.at_least is not None),
                 self.height_at_least is not None, self.wingspan_extra_at_least is not None]
        if sum(conds) != 1 or (self.rating is None and (self.below is not None or self.at_least is not None)):
            raise ValueError(f"realism check '{self.label}' needs exactly one condition "
                             "(rating + below/at_least, height_at_least, or wingspan_extra_at_least)")
        return self


class TopMax(BaseModel):
    ranks: int                           # the top N of the board (14 = the lottery)
    max: dict[str, int]                  # position -> most that's normal


class RealismConfig(BaseModel):
    """Checks against real drafts, printed after each class so you can look before you
    build. Ranges are set so a healthy class rarely trips one (about 1-3% each)."""
    ranks_up_to: int = Field(default=60, ge=1)        # only check the draftable players
    min_players: int = Field(default=4, ge=1)         # skip a group smaller than this
    ovr_by_rank: list[OvrBand] = []
    averages: dict[str, dict[str, tuple[float, float]]] = {}   # rating -> position -> range
    shares: list[ShareCheck] = []
    wingspan_average: Optional[tuple[float, float]] = None     # average wingspan - height
    top_max: Optional[TopMax] = None


# ---- medicals (Piece 18) ------------------------------------------------------------------
class Injury(BaseModel):
    weight: Weight                                   # how common, among flagged players
    positions: dict[str, Annotated[float, Field(ge=0)]] = {}   # position -> x weight (missing = 1)
    durability: tuple[int, int]                      # durability change: [worst, mildest]
    slide: float = 0.0                               # in scouting errors: teams discount him


class MedicalsConfig(BaseModel):
    """A few prospects carry a known injury history: lower durability, and teams slide them
    a little on the board. Public information (teams see the medicals), not a spoiler."""
    rate: Share                                      # share of prospects with a flag
    position_mult: dict[str, Annotated[float, Field(ge=0)]] = {}   # bigs: more foot trouble
    tall: Optional[tuple[int, float]] = None         # [height in inches, x rate at or above it]
    rating: str                                      # the durability rating to lower
    when: dict[str, Weight] = Field(min_length=1)    # "last season": 3, ...
    injuries: dict[str, Injury] = Field(min_length=1)

    @model_validator(mode="after")
    def ranges_make_sense(self):
        for name, inj in self.injuries.items():
            lo, hi = inj.durability
            if lo > hi or hi > 0:
                raise ValueError(f"injury {name}: durability is [worst, mildest], both 0 or below")
        return self


# ---- growth by age (Piece 17) ----------------------------------------------------------
class AgeEffects(BaseModel):
    """At the same board slot, older prospects are more finished and younger ones have more
    room to grow. All measured from `pivot` (a typical prospect's age)."""
    pivot: float = 19.5
    ovr_per_year: float = Field(default=0.0, ge=0)        # older = starts higher (OVR points)
    potential_per_year: float = Field(default=0.0, ge=0)  # younger = more potential
    scout_bias_per_year: float = 0.0     # in scouting errors: older = overrated (draft research)
    frame_potential: float = Field(default=0.0, ge=0)     # potential per sd lighter than his
                                                          # height suggests (still filling out)


# ---- badges (Piece 15) ----------------------------------------------------------------
class BadgeRule(BaseModel):
    """need: rating -> threshold for each tier (Bronze first). mode: all = every rating must
    reach the tier (AND), any = one is enough (OR). height: [shortest, tallest] in inches."""
    need: dict[str, list[int]] = Field(min_length=1)
    mode: Literal["all", "any"] = "all"
    height: tuple[int, int] = (60, 96)
    weight: float = Field(default=1.0, gt=0)   # below 1 = picked less often (generic athletic badges)


class GenerationalRule(BaseModel):
    min_ovr: int                         # OVR that marks a generational prospect
    extra: int = Field(default=2, ge=0)  # badges on top of the normal count
    upgrade: int = Field(default=2, ge=0)   # his best N badges go up one tier (up to max_tier)


class BadgesConfig(BaseModel):
    tiers: list[str] = Field(min_length=1)          # lowest first
    max_tier: str                                   # rookies top out here
    step_down: int = Field(default=1, ge=0)         # rookies get this many tiers below what they reach
    count_by_ovr: dict[int, float] = Field(min_length=1)   # {OVR: badges}, straight line between
    count_noise: int = Field(default=1, ge=0)       # +/- this many, at random
    generational: Optional[GenerationalRule] = None
    rules: dict[str, BadgeRule] = Field(min_length=1)

    @model_validator(mode="after")
    def tiers_line_up(self):
        if self.max_tier not in self.tiers:
            raise ValueError(f"max_tier '{self.max_tier}' isn't one of the tiers {self.tiers}")
        for name, rule in self.rules.items():
            for attr, steps in rule.need.items():
                if len(steps) != len(self.tiers):
                    raise ValueError(f"badge {name}: {attr} needs {len(self.tiers)} thresholds, one per tier")
                if steps != sorted(steps):
                    raise ValueError(f"badge {name}: {attr} thresholds must go up tier by tier")
        return self


# ---- clean-up check (Piece 7) -----------------------------------------------------
Range = tuple[float, float]


class BodyBounds(BaseModel):
    height: Optional[Range] = None
    weight: Optional[Range] = None


class ChecksConfig(BaseModel):
    max_reject_share: Share
    always_allow: int = Field(default=2, ge=0)
    normal_reject_share: Share = 0.015   # fail rate when settings are fine (luck allowance for small classes)
    max_rebuilds: int = Field(ge=0)
    body: dict[str, BodyBounds] = {}
    wingspan_vs_height: Optional[Range] = None
    # archetype -> ratings that define the style. Each must be at least his OVR minus
    # signature_margin, so the label matches the player (no Stretch Big who can't shoot).
    signature: dict[str, list[str]] = {}
    signature_margin: float = Field(default=5.0, ge=0)


# ---- draft prospects (Piece 11) ---------------------------------------------------
class ProjectionBand(BaseModel):
    label: str
    last_rank: int = Field(ge=1)


class HighSchoolHistory(BaseModel):
    shift: dict[str, float] = {}         # development type -> how his old HS ranking compared to now
    noise: float = Field(ge=0)


class DraftConfig(BaseModel):
    """Makes a sport's class a draft class: rank = big board, stars = high school background."""
    default_top: bool = True
    picks: int = Field(ge=1)
    projection: list[ProjectionBand] = Field(min_length=1)
    high_school: HighSchoolHistory

    @model_validator(mode="after")
    def bands_in_order(self):
        last = [b.last_rank for b in self.projection]
        if last != sorted(last) or len(set(last)) != len(last):
            raise ValueError(f"projection bands must go best to worst with growing last_rank, got {last}")
        return self


class ClassYear(BaseModel):
    share: Weight
    tilt: float = 0.0


class CollegeTier(BaseModel):
    share: Weight
    tilt: float = 0.0
    teams: list[str] = Field(min_length=1)


COLLEGE, OVERSEAS = "College", "Overseas pro"


class Visibility(BaseModel):
    """How well scouts can see players at one level (Piece 16)."""
    error: float = Field(default=1.0, gt=0)   # x scouting error (1.45 = 45% harder to read)
    bias: float = 0.0                         # in scouting errors; below 0 = tends to be underrated


class TeamsConfig(BaseModel):
    """Where draft prospects play now."""
    paths: dict[str, dict[str, Weight]] = Field(min_length=1)   # "US" / country / "abroad" -> {path: weight}
    college_tiers: dict[str, CollegeTier] = Field(min_length=1)
    class_years: dict[str, ClassYear] = Field(min_length=1)
    development_nudge: dict[str, dict[str, Annotated[float, Field(ge=0)]]] = {}
    college_age: dict[str, int] = Field(min_length=1)
    pro_ages: dict[int, Weight] = Field(min_length=1)
    pro_teams: dict[str, list[str]] = {}                 # path -> teams
    overseas_clubs: dict[str, list[str]] = {}            # country (or "other") -> clubs
    # college tier or pro path -> how well scouts see it (missing = 1.0, no lean)
    visibility: dict[str, Visibility] = {}

    @model_validator(mode="after")
    def everything_has_a_home(self):
        problems = []
        for where, paths in self.paths.items():
            for path in paths:
                if path not in (COLLEGE, OVERSEAS) and path not in self.pro_teams:
                    problems.append(f"path '{path}' (in {where}) has no teams in pro_teams")
                if path == OVERSEAS and "other" not in self.overseas_clubs:
                    problems.append("overseas_clubs needs an 'other' list")
        if "US" not in self.paths or "abroad" not in self.paths:
            problems.append("paths needs both 'US' and 'abroad'")
        missing_age = [y for y in self.class_years if y not in self.college_age]
        if missing_age:
            problems.append(f"college_age is missing {missing_age}")
        for dev, nudges in self.development_nudge.items():
            problems += [f"development_nudge {dev} year '{y}'" for y in nudges if y not in self.class_years]
        levels = set(self.college_tiers) | {p for paths in self.paths.values() for p in paths} - {COLLEGE}
        problems += [f"visibility '{k}' isn't a college tier or pro path" for k in self.visibility if k not in levels]
        if problems:
            raise ValueError("; ".join(problems))
        return self


class SportConfig(BaseModel):
    sport: str
    game: str = ""                       # which video game this sport's settings are built for
    positions: dict[str, PositionConfig] = Field(min_length=1)
    talent: TalentConfig
    origins: OriginsConfig
    prep: PrepConfig
    places: PlacesData                   # filled in from configs/shared/places.yaml by the loader
    names: Optional[NamesConfig] = None  # filled in from configs/shared/names/names.yaml by the loader
    development: Optional[DevelopmentConfig] = None
    ratings: Optional[RatingsConfig] = None
    attributes: Optional[AttributesConfig] = None
    archetypes: dict[str, ArchetypeConfig] = {}
    tendencies: Optional[TendenciesConfig] = None
    badges: Optional[BadgesConfig] = None
    age_effects: Optional[AgeEffects] = None
    medicals: Optional[MedicalsConfig] = None
    realism: Optional[RealismConfig] = None
    checks: Optional[ChecksConfig] = None
    position_groups: dict[str, list[str]] = {}   # words you can type for --position (guard, big...)
    dev_traits: Optional[DevTraitsConfig] = None
    forty: Optional[FortyConfig] = None
    draft: Optional[DraftConfig] = None          # draft sports (NBA prospects)
    teams: Optional[TeamsConfig] = None          # where draft prospects play now
    ages: Optional[dict[int, Weight]] = None     # ages for sports without teams (HS recruits)

    @model_validator(mode="after")
    def rating_names_line_up(self):
        """Catch typos: every attribute, group, archetype and position named anywhere must exist."""
        problems = []
        known_pos = set(self.positions) | {""}
        if self.checks is not None:
            problems += [f"checks body position '{x}'" for x in self.checks.body if x not in self.positions]
        for group, members in self.position_groups.items():
            problems += [f"position group {group} '{x}'" for x in members if x not in self.positions]
        for pos, p in self.positions.items():
            ov = p.origin_override
            if ov is not None:
                problems += [f"{pos} origin_override '{x}'" for x in ov.states if x not in self.places.states]
                problems += [f"{pos} origin_override '{x}'" for x in ov.countries if x not in self.places.countries]
        if self.forty is not None and self.attributes is not None and self.forty.rating not in self.attributes.order:
            problems.append(f"forty rating '{self.forty.rating}'")
        trajectories = set(self.development.trajectories) if self.development else set()
        if self.draft is not None:
            if self.draft.projection[-1].last_rank < self.talent.pool_size:
                problems.append(f"draft projection must cover the whole pool (last_rank >= {self.talent.pool_size})")
            problems += [f"draft high_school shift '{x}'" for x in self.draft.high_school.shift if x not in trajectories]
        if self.teams is not None:
            problems += [f"teams paths country '{x}'" for x in self.teams.paths
                         if x not in ("US", "abroad") and x not in self.places.countries]
            problems += [f"teams overseas_clubs country '{x}'" for x in self.teams.overseas_clubs
                         if x != "other" and x not in self.places.countries]
            problems += [f"teams development_nudge '{x}'" for x in self.teams.development_nudge if x not in trajectories]
        for pos, p in self.positions.items():
            problems += [f"{pos} secondary '{x}'" for x in p.secondary if x not in known_pos]
            problems += [f"{pos} archetype '{x}'" for x in p.archetypes if x not in self.archetypes]
        if self.attributes is not None:
            a = self.attributes
            skills, body = set(a.group_of), set(a.body)
            for pos, p in self.positions.items():
                problems += [f"{pos} role group '{x}'" for x in p.roles if x not in a.groups]
                problems += [f"{pos} override '{x}'" for x in p.overrides if x not in skills]
                problems += [f"{pos} body '{x}'" for x in list(p.body) + list(p.ovr_body) if x not in body]
            for name, arch in self.archetypes.items():
                problems += [f"archetype {name} mod '{x}'" for x in arch.mods if x not in a.order]
                problems += [f"archetype {name} role '{x}'" for x in arch.roles
                             if x not in a.groups and x not in skills]
            fixed = set(a.fixed)
            for target, (source, _) in a.links.items():
                problems += [f"links '{x}'" for x in (target, source) if x not in a.order]
            sources = {src for src, _ in a.links.values()}
            problems += [f"links '{x}' can't both follow and lead" for x in a.links if x in sources]
            problems += [f"links '{x}' is a fixed rating" for x in list(a.links) + list(sources) if x in fixed]
            if self.tendencies is not None:
                names = set(self.tendencies.rules)
                for tname, rule in self.tendencies.rules.items():
                    problems += [f"tendency {tname} rating '{x}'" for x in rule.from_ if x not in a.order]
                for name, arch in self.archetypes.items():
                    problems += [f"archetype {name} tendency '{x}'" for x in arch.tendencies if x not in names]
            else:
                for name, arch in self.archetypes.items():
                    problems += [f"archetype {name} tendency '{x}' (no tendencies section)" for x in arch.tendencies]
            if self.realism is not None:
                rz = self.realism
                for attr, by_pos in rz.averages.items():
                    problems += [f"realism averages rating '{attr}'"] if attr not in a.order else []
                    problems += [f"realism averages position '{p}'" for p in by_pos if p not in self.positions]
                for chk in rz.shares:
                    if chk.rating is not None and chk.rating not in a.order:
                        problems.append(f"realism check '{chk.label}' rating '{chk.rating}'")
                    problems += [f"realism check '{chk.label}' position '{p}'" for p in chk.positions if p not in self.positions]
                if rz.top_max is not None:
                    problems += [f"realism top_max position '{p}'" for p in rz.top_max.max if p not in self.positions]
            if self.medicals is not None:
                if self.medicals.rating not in a.order:
                    problems.append(f"medicals rating '{self.medicals.rating}'")
                problems += [f"medicals position '{p}'" for p in self.medicals.position_mult if p not in self.positions]
                for iname, inj in self.medicals.injuries.items():
                    problems += [f"injury {iname} position '{p}'" for p in inj.positions if p not in self.positions]
            if self.badges is not None:
                for bname, rule in self.badges.rules.items():
                    problems += [f"badge {bname} rating '{x}'" for x in rule.need if x not in a.order]
            if self.checks is not None:
                for name, need in self.checks.signature.items():
                    if name not in self.archetypes:
                        problems.append(f"checks signature archetype '{name}'")
                    problems += [f"checks signature {name} rating '{x}'" for x in need if x not in a.order]
        if problems:
            raise ValueError("unknown names: " + "; ".join(problems))
        return self

    @model_validator(mode="after")
    def origins_exist_in_places(self):
        missing = [c for c in self.origins.states if c not in self.places.states]
        missing += [c for c in self.origins.countries if c not in self.places.countries]
        if missing:
            raise ValueError(f"origin codes not found in places.yaml: {', '.join(missing)}")
        return self

    @model_validator(mode="after")
    def name_pools_exist(self):
        if self.names is None:
            return self
        known = US_NAME_POOLS | {"polynesian"} | set(self.names.pools)
        for code, country in self.places.countries.items():
            for group, pools in country.name_pools.items():
                missing = [p for p in pools if p not in known]
                if missing:
                    raise ValueError(f"{code} {group} uses unknown name pools: {', '.join(missing)}")
        return self

    @model_validator(mode="after")
    def shares_add_up_to_one(self):
        total = sum(p.share for p in self.positions.values())
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"position shares add up to {total:.2f}; they must add up to 1")
        return self


PositionConfig.model_rebuild()
