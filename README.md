# Recruit Generator

Makes realistic fictional players for sports video games and saves them as a spreadsheet
(CSV) you read while building players in the game:

| Sport | Who they are | Built for | How you use the sheet |
|---|---|---|---|
| Basketball | **NBA draft prospects** (college, overseas, G League...) | NBA 2K26 (MyNBA draft classes) | Create the players in the draft class editor |
| Football | **High school recruits** headed to college | EA College Football 26/27 (Dynasty) | Re-skin the game's own top recruits to match the sheet (CFB has no import) |

Every player hangs together: his body fits his position, his ratings fit his body and
talent, his name fits his background, and his hometown fits where real recruits come from.

---

## Setup (once)

You need [uv](https://docs.astral.sh/uv/). From the project folder:

```bash
uv sync          # installs everything the project needs
uv run pytest    # optional: runs the checks (should all pass)
```

## Quick start

```bash
uv run python -m recruit_gen.cli                        # asks you questions, one at a time
uv run python -m recruit_gen.cli --count 60             # top 60 of the draft board (a full draft)
uv run python -m recruit_gen.cli --count 80 --mix       # 80 prospects spread across the whole board
uv run python -m recruit_gen.cli --sport football --count 40          # 40 recruits, a realistic mix
uv run python -m recruit_gen.cli --sport football --count 25 --top    # the 25 best in the country
```

Each run prints a quick table, a class check, and where the files went:

```
output/basketball_80_seed123456.csv     the edit sheet (one row per player, one column per rating)
output/basketball_80_seed123456.json    the same class arranged for writing backstories
```

**Top or mix:** `--top` = the best N; `--mix` = a realistic spread. Basketball defaults to
`--top` (a draft class is the top of the board); football defaults to `--mix`.

**Same class again:** every run prints its seed. Add `--seed 123456` to get the exact same class.

## Asking for specific players

Lock any field. Everything you leave out is filled in to match.

```bash
uv run python -m recruit_gen.cli --position guard --ethnicity white --count 3
uv run python -m recruit_gen.cli --position C --projection lottery --count 3
uv run python -m recruit_gen.cli --state TX --projection 1st,2nd --count 10
uv run python -m recruit_gen.cli --sport football --state TX --stars 4-5 --count 10
uv run python -m recruit_gen.cli --height 7-0 --development late
uv run python -m recruit_gen.cli --first Jaylen --last Okafor --position PF
uv run python -m recruit_gen.cli --sport football --position OL --ethnicity polynesian --count 4
```

| Option | Examples |
|---|---|
| `--position` | `PG`, `C`, `PG,SG`, or a group: `guard`, `wing`, `forward`, `big` (football: `OL`, `DL`, `DB`, `skill`...) |
| `--ethnicity` | `black`, `white`, `hispanic`, `asian`, `polynesian` |
| `--state` (or `--country`, `--from`) | `TX`, `Georgia`, `Nigeria` |
| `--projection` (basketball) | `lottery`, `1st`, `2nd`, `undrafted`, or `1st,2nd` |
| `--stars` (football) | `5`, `4-5`, `4+`, `3,4` |
| `--archetype` | `"Rim Protector"`, `"Speed Rusher"` (see the sport's settings file) |
| `--development` | `Early Bloomer`, `Steady Climber`, `Late Bloomer`, `Raw Project` (or just `late`) |
| `--height` / `--weight` | `6-5` or `77` / `215` |
| `--first` / `--last` | any name |

Locks shape the rest realistically. Lock "white" and you get more big men; lock 7'0" and
he's almost always a center; lock "Polynesian" and he's most likely from Hawaii, Utah,
California or Texas. With `--top`, a position lock gives the best players at that
position, ranked where they'd really rank (the top 3 centers aren't simply #1-#3).

In basketball, stars are a prospect's **high school** recruiting stars (background), so
`--stars` is refused there with a pointer to `--projection`.

Impossible requests are refused with a reason ("No PG plays as a Rim Protector").
Unusual ones get a heads-up and are made anyway, because you asked.

### Many custom players at once (a "board")

Make a CSV with one request per row; blank cells are filled in. See `examples/board.csv`
(basketball) and `examples/football_board.csv` (football uses a `stars` column instead):

```
count,position,ethnicity,state,projection,archetype,development,height,weight,first,last
1,PG,,TX,lottery,Floor General,,,,,
2,guard,white,,1st,,,,,,
1,C,,,lottery,Rim Protector,,7-2,,,
```

```bash
uv run python -m recruit_gen.cli --spec-file examples/board.csv
uv run python -m recruit_gen.cli --sport football --spec-file examples/football_board.csv
```

### Other options

| Option | What it does |
|---|---|
| `--distinctive low/normal/high` | How often creative names (DeAndre, Ja'Marr, Zy'Quez) appear |
| `--out path/file.csv` | Save somewhere else |
| `--show 30` | Rows in the terminal table (`0` = none) |
| `--no-json` | Skip the backstory file |
| `--no-report` | Skip the class check and realism check |
| `--spoilers` | Show how good each player REALLY is: `true_rank` and `verdict` in the CSV and table, `hidden_truth` and steal/bust hints in the JSON. Off by default so the seasons surprise you |

`uv run python -m recruit_gen.cli --help` lists everything.

---

## What's in a player

- **Football - rank, stars, rating:** national recruit rank in a talent pyramid (a few 5-stars, many 2-3 stars), 247-style rating, age 17-18
- **Basketball - the draft:** big-board rank, projected round (Lottery, 1st, 2nd, Undrafted) and projected pick (1-60)
- **Basketball - where he plays now:** team, level, class year and age. Most play at real NCAA schools (top prospects land at bigger programs more often). The rest play pro: overseas clubs (most international prospects stay home), NBL Next Stars, Overtime Elite, G League. Top prospects are mostly freshmen (one-and-done); late bloomers stay in school longer.
- **Basketball - high school stars:** how he was rated as a recruit. Early bloomers were rated higher back then, late bloomers lower, so some stars "rose" and some "slid". International prospects have none (`-`).
- **Name:** from real birth records (boys born 2005-2010) and Census surnames, checked to fit his background. Heritage families get matching first names (Okafor, Diallo, Jean-Baptiste, Patel, Khan...). International players get names from their country.
- **Position, archetype, second position.** Basketball lotteries lean toward guards and wings (about 1.5-2 centers per 14 picks).
- **Body:** height and weight that fit the position (no undersized linemen), wingspan (basketball, about 6% longer than height, like real NBA players), 40-yard dash (football)
- **Ratings:** every in-game attribute in edit-screen order, plus OVR and potential (his ceiling). Basketball: starting OVR follows the draft board like real 2K rookies (#1 ~79, top 5 ~75-79, late 1st ~69-70, late 2nd ~66); polished players start a little above their slot, raw ones a little below. Potential is where the hidden truth lives, blurred on purpose: it leans toward the truth but doesn't give it away. Age matters too: at the same slot, a 22-year-old senior starts ~2 OVR higher with ~5 less potential than a 19-year-old, and players still filling out (light for their height) get a little more potential. Ratings hang together: shooting ratings rise and fall as a group, speed and lateral quickness come from the same athleticism, and perimeter defense follows lateral quickness. The archetype label matches the ratings: a Stretch Big can shoot, a Point Forward can pass.
- **Tendencies (basketball):** 27 2K tendencies (Shot Three, Spot Up Shot Three, Drive Pull Up Three, Drive, Post Up, Crash, Roll Vs. Pop...), worked out from his ratings and archetype, in columns named `T: Shot Three` and so on right after the ratings. A player under 50 from three almost never shoots threes; a Stretch Big pops, a Rim Protector rolls. Without these, 2K gives new players generic tendencies.
- **Medicals (basketball):** about 8% of prospects carry a known injury history (more often big men and 7'1"+ players; bigs lean toward foot and back trouble, guards toward knees, ankles and hamstrings), shown in a `medical` column like `Navicular stress fracture (last season)`. It lowers his Overall Durability (2K's injury risk), and teams slide him a little on the board. Teams see the medicals, so it isn't a spoiler.
- **Starter badges (basketball):** 2K doesn't give badges to players you create. Each player gets a small set his ratings earn (2K26 requirements, one tier below what he reaches, Bronze to Gold), best first, in one column at the end: `Deadeye (Silver); Set Shot Specialist (Bronze)`. How many follows the board: ~4-8 in the lottery, ~2-3 late in the 1st, ~1 late in the 2nd. Generational prospects (80+ OVR) get ~10 with their top two at Gold.
- **Development:** Early Bloomer / Steady Climber / Late Bloomer / Raw Project, and dev trait (football)
- **Background:** hometown, state rank, ethnicity, high school (top recruits often go to national prep schools)
- **The hidden truth:** `true_rank` and `verdict` (only with `--spoilers`). Scouts aren't perfect: some players are steals, some are busts. Early bloomers tend to be overrated and late bloomers underrated. Where he plays matters too: low-major, overseas and NBL players are seen less, so their rankings are bigger guesses and they tend to be underrated (more steals); blue bloods are watched by everyone. In basketball it reaches the game only through potential.

## The checks that run every time

1. **Clean-up check.** Every player must pass the rules (sane values, believable size for
   his position, no duplicate names, and his archetype's key ratings can't sit far below
   his OVR). A player who fails is listed in `<file>_rejects.csv`
   with the reason and replaced by a new player at the same rank. If more than 5% fail,
   the run stops and names the problem, because that means a setting is off. Small classes
   get extra room for bad luck (a 20-player class stops at 6 failures, not 2).
2. **Class check.** Compares the class's ethnicity, positions, stars (basketball: projected
   round) and international share to what your settings promise. A `!` means a difference bigger than chance explains.
3. **Realism check (basketball).** Compares the draftable players (top 60) with real drafts:
   average OVR by pick range, three-point rating by position, bigs who can't shoot, elite
   shooters, 7-footers, wingspans, centers in the lottery. Anything outside the normal range
   gets `<- !`, so you can look before you build. A healthy class trips one now and then
   (each check about 1-3% of the time); if it keeps happening, a setting is probably off.

## The JSON file (for backstories)

For a separate Claude project that writes player backstories. Each recruit is grouped into
`bio`, `body`, `career` (team, level, class year, age), `scouting` (including projected
round and pick) and `ratings`, with his top 3 `strengths` and `weaknesses` and
`story_hints` (plain facts like "Only a 3-star recruit in high school; now projected as a
lottery pick. A big riser." or "Freshman at Houston, expected to be one-and-done."), and
`ratings.tendencies`. With `--spoilers`, it also gets a `hidden_truth` section and hints
like "Ranked #14, but his real talent is closer to #2": good for foreshadowing, but it
tells you who the steals and busts are.

---

## Changing the settings

Everything realistic about the players lives in settings files, not in the code:

| File | What's in it |
|---|---|
| `configs/basketball.yaml` | Positions (share, height, weight, ethnicity, roles, archetypes, elite tilt), talent and star bands, where players come from, prep schools, development, ratings (with `links` between ratings), archetypes (rating bonuses, body shifts, role changes and tendency nudges), `tendencies` (how each one is worked out from ratings; delete rows you don't want to type in), `badges` (requirements, how many by OVR, the generational bonus), `age_effects` (growth by age), `medicals` (injury flags), `realism` (normal ranges for the realism check), size limits and archetype `signature` ratings, plus `draft` (projected rounds) and `teams` (paths, real college lists by tier, class years, pro teams, overseas clubs) |
| `configs/football.yaml` | Same format for football, plus `ages` (no draft or teams: they're recruits) |
| `configs/shared/places.yaml` | States, countries, hometowns, ethnicity nudges by state, high school name patterns |
| `configs/shared/names/names.yaml` | Name rules, creative-name styling, nicknames, suffixes, heritage lists, international name pools, famous names to avoid |
| `configs/shared/names/*.csv` | The big name tables (from public SSA and Census data) |

Change a number, run again. If a setting is wrong (a typo in a position name, shares that
don't add up to 1), the run stops and tells you what and where. Each file has comments
explaining every setting.

**Don't like a name?** Add it to `never_use` in `configs/shared/names/names.yaml`.

**Adding a sport** means adding a `configs/<sport>.yaml` file in the same format. The
engine never checks which sport it's running (a test makes sure of that).

---

## For developers

```
src/recruit_gen/
  cli.py        command line, question mode, output files
  pipeline.py   runs the stages in order: build_board / build_class / run_pipeline
  stages.py     class shape -> positions -> origins -> archetypes -> physicals ->
                development -> careers (team, class year, age) -> medicals -> talent (+ draft board)
                -> backgrounds -> ratings -> tendencies -> badges -> names
  locks.py      custom requests: parsing, the joint table, request checks
  names.py      name engine         ratings.py   ratings, OVR, potential
  checks.py     clean-up check      report.py    class check vs. targets + realism check
  export.py     JSON lore file      models.py    every setting and the Recruit contract
  sampling.py   weighted draws      tendencies.py  2K tendencies from ratings
  badges.py     starter badges from ratings     medicals.py  injury flags
  test/         the tests (uv run pytest)
```

**Golden files.** `test/basketball_seed42.json` and `test/football_seed42.json` pin down the
exact output for seed 42. If you change the settings or code **on purpose**, rebuild them
and look at the diff before committing:

```bash
uv run python src/recruit_gen/test/update_golden.py
git diff --stat
```

## Troubleshooting

- **`Expected a Python module at: src/recruit_gen/__init__.py`:** that file got deleted
  (usually by dragging a folder in Finder and choosing "Replace"). Restore it with
  `git restore src/recruit_gen/__init__.py`. Unzip updates with `unzip -o file.zip` in
  Terminal instead.
- **`No config for 'basketball'`:** run the command from the project folder, or point to
  the file with `--config path/to/basketball.yaml`.
- **`Stopped by the clean-up check`:** a recent settings change makes too many players
  fail. The message names the most common problem.

## Data sources

- SSA baby names by birth year, 2005-2010 (public domain)
- US Census 2010 surname file with race/ethnicity shares (public domain)
- Rosenman et al. (2023) first-name race shares from US voter files
