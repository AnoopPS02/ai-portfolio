"""Who should a team go for next? A shortlist from the auction pool, made in code.

For each role a team still needs (same gaps as get_team_needs, on the LIVE squad), rank the
players still available in the pool by the one number that matters for that role:

  powerplay batter  -> powerplay strike rate (higher is better)
  finisher          -> death-over strike rate (higher is better)
  death bowler      -> death-over economy    (lower is better)
  frontline bowler  -> economy               (lower is better)

Only players the team can actually buy are listed: base price within its max bid right now,
and overseas players only while it has an overseas slot. A player counts for a role by the same
workload rules as the squad (roles_of), so the bar is identical on both sides.

Deterministic: SQL + Python, no model. The model only explains the shortlist, and on auction
day the Live board shows it instantly without any model call.

Run:  uv run python -m auction_room.targets RCB
"""
import sys

import duckdb
import pandas as pd

from auction_room.auction import TEAMS, team_state
from auction_room.prices import predictions_df
from auction_room.team_needs import RECENT_FROM, SQUAD_SQL, TARGETS, bowl_type, bowling_mix, mix_text, roles_of

TOP_N = 3     # candidates per role

POOL_SQL = """
WITH recent AS (
    -- w = weight: balls from the LAST season count twice, so recent form matters more than old form
    SELECT d.*, CASE WHEN m.season = (SELECT MAX(season) FROM matches) THEN 2 ELSE 1 END AS w
    FROM deliveries d JOIN matches m USING (match_id)
    WHERE m.season >= ? AND NOT d.is_super_over
),
bat AS (
    SELECT batter_id AS player_id,
           SUM(is_ball_faced::INT) FILTER (WHERE phase = 'powerplay') AS pp_balls_faced,
           SUM(is_ball_faced::INT) FILTER (WHERE phase = 'death')     AS death_balls_faced,
           SUM(w * is_ball_faced::INT) FILTER (WHERE phase = 'powerplay') AS pp_balls_w,
           SUM(w * runs_batter)        FILTER (WHERE phase = 'powerplay') AS pp_runs_w,
           SUM(w * is_ball_faced::INT) FILTER (WHERE phase = 'death')     AS death_balls_w,
           SUM(w * runs_batter)        FILTER (WHERE phase = 'death')     AS death_runs_w
    FROM recent
    GROUP BY ALL
),
bowl AS (
    SELECT bowler_id AS player_id,
           SUM(is_legal_ball::INT)                                    AS balls_bowled,
           SUM(is_legal_ball::INT) FILTER (WHERE phase = 'death')     AS death_balls_bowled,
           SUM(w * is_legal_ball::INT)                                AS balls_w,
           SUM(w * runs_conceded)                                     AS runs_w,
           SUM(w * is_legal_ball::INT) FILTER (WHERE phase = 'death') AS death_balls_bowled_w,
           SUM(w * runs_conceded)      FILTER (WHERE phase = 'death') AS death_runs_w2
    FROM recent
    GROUP BY ALL
)
SELECT a.player, a.overseas, a.base_price_cr::DOUBLE AS base_price_cr, a.set_no, a.specialism,
       COALESCE(a.bowling_style, '') AS bowling_style, a.age, COALESCE(a.last_season_games, 0) AS last_season_games,
       COALESCE(a.ipl_caps, 0) AS ipl_caps,
       a.went_unsold,
       COALESCE(b.pp_balls_faced, 0)::INT     AS pp_balls_faced,
       COALESCE(b.death_balls_faced, 0)::INT  AS death_balls_faced,
       COALESCE(w.balls_bowled, 0)::INT       AS balls_bowled,
       COALESCE(w.death_balls_bowled, 0)::INT AS death_balls_bowled,
       b.pp_balls_w, b.pp_runs_w, b.death_balls_w, b.death_runs_w,
       w.balls_w, w.runs_w, w.death_balls_bowled_w, w.death_runs_w2
FROM auction_available a
LEFT JOIN bat  b USING (player_id)
LEFT JOIN bowl w USING (player_id)
"""

# Outside the IPL (load_other_t20.py): Syed Mushtaq Ali, T20 leagues, T20 internationals.
# Same shape as POOL_SQL but no weighting, and kept SEPARATE: these numbers aren't IPL numbers.
OTHER_SQL = """
WITH d AS (SELECT * FROM t20_deliveries WHERE NOT is_super_over),
bat AS (
    SELECT batter_id AS t20_id,
           SUM(is_ball_faced::INT) FILTER (WHERE phase = 'powerplay') AS o_pp_faced,
           SUM(runs_batter)        FILTER (WHERE phase = 'powerplay') AS o_pp_runs,
           SUM(is_ball_faced::INT) FILTER (WHERE phase = 'death')     AS o_death_faced,
           SUM(runs_batter)        FILTER (WHERE phase = 'death')     AS o_death_runs
    FROM d GROUP BY ALL
),
bowl AS (
    SELECT bowler_id AS t20_id,
           SUM(is_legal_ball::INT) AS o_balls, SUM(runs_conceded) AS o_runs,
           SUM(is_bowler_wicket::INT) AS o_wkts,
           SUM(is_legal_ball::INT) FILTER (WHERE phase = 'death') AS o_death_balls,
           SUM(runs_conceded)      FILTER (WHERE phase = 'death') AS o_death_conceded
    FROM d GROUP BY ALL
),
comps AS (
    SELECT pid AS t20_id, string_agg(DISTINCT m.competition, ', ') AS o_comps,
           COUNT(DISTINCT x.match_id) AS o_games
    FROM (SELECT batter_id AS pid, match_id FROM d UNION SELECT bowler_id, match_id FROM d
          UNION SELECT non_striker_id, match_id FROM d) x
    JOIN t20_matches m USING (match_id)
    GROUP BY ALL
)
SELECT l.player, c.o_comps, c.o_games,
       COALESCE(b.o_pp_faced, 0) AS o_pp_faced, b.o_pp_runs,
       COALESCE(b.o_death_faced, 0) AS o_death_faced, b.o_death_runs,
       COALESCE(w.o_balls, 0) AS o_balls, w.o_runs, w.o_wkts,
       COALESCE(w.o_death_balls, 0) AS o_death_balls, w.o_death_conceded
FROM pool_t20_link l
JOIN comps c USING (t20_id)
LEFT JOIN bat b USING (t20_id)
LEFT JOIN bowl w USING (t20_id)
"""
# role -> (other-T20 rate column, other-T20 sample column)
OTHER_RANK = {"powerplay batter": ("o_pp_sr", "o_pp_faced"), "finisher": ("o_death_sr", "o_death_faced"),
              "death bowler": ("o_death_econ", "o_death_balls"), "frontline bowler": ("o_econ", "o_balls")}


def have_other_t20(con) -> bool:
    return con.execute("SELECT COUNT(*) FROM information_schema.tables "
                       "WHERE table_name IN ('t20_deliveries', 'pool_t20_link')").fetchone()[0] == 2


# Below the role bar but not nothing: used to fill a role that has too few qualified players,
# clearly labelled "small sample". Same sample column as the role, a lower bar.
SMALL_SAMPLE = {"powerplay batter": 40, "finisher": 20, "death bowler": 24, "frontline bowler": 60}
OLD_AGE, FEW_GAMES = 35, 5
CROWDED = 2           # a team with this many overseas spinners (or pacers) doesn't need another one
OTHER_EXTRA = 2        # places per role always kept for players with only non-IPL T20 numbers

# role -> (column, True if higher is better, how to say it, the sample it's based on)
RANK_BY = {
    "powerplay batter": ("pp_sr", True, "powerplay strike rate", "pp_balls_faced", "powerplay balls faced"),
    "finisher": ("death_sr", True, "death-over strike rate", "death_balls_faced", "death balls faced"),
    "death bowler": ("death_econ", False, "death-over economy", "death_balls_bowled", "death balls bowled"),
    "frontline bowler": ("econ", False, "economy", "balls_bowled", "balls bowled"),
}


def squad_mix(con, team: str) -> dict:
    """The team's current bowlers by type (retained + bought), see team_needs.bowling_mix."""
    return bowling_mix(con.execute(SQUAD_SQL, [RECENT_FROM, team]).df())


def _gaps(con, team: str) -> dict:
    squad = con.execute(SQUAD_SQL, [RECENT_FROM, team]).df()
    counts = {role: 0 for role in TARGETS}
    for p in squad.itertuples():
        for r in roles_of(p):
            counts[r] += 1
    return {role: want - counts[role] for role, want in TARGETS.items() if counts[role] < want}


DEPTH_ROLES = 2        # with no role gaps left: show depth options for the 2 thinnest roles


def depth_plan(con, team: str):
    """For a team with NO role gaps: ([roles, thinnest first], thin bowling type or None, note).
    Thinnest = fewest players above the role's target. A bowling type is 'thin' when fewer than 3
    of the squad's frontline bowlers (by IPL workload, not just on paper) bowl it. If one is thin,
    frontline bowler goes first and only that type is shown for the bowling roles."""
    squad = con.execute(SQUAD_SQL, [RECENT_FROM, team]).df()
    counts = {role: 0 for role in TARGETS}
    real = {"spin": [], "pace": []}
    for p in squad.itertuples():
        rs = roles_of(p)
        for r in rs:
            counts[r] += 1
        kind = bowl_type(p.bowling_style)
        if kind and "frontline bowler" in rs:
            real[kind].append(p.player)
    order = sorted(TARGETS, key=lambda r: counts[r] - TARGETS[r])
    thin = next((k for k in ("spin", "pace") if len(real[k]) < 3
                 and len(real[k]) < len(real["pace" if k == "spin" else "spin"])), None)
    if thin:
        order = ["frontline bowler"] + [r for r in order if r != "frontline bowler"]
    note = (f"Thinnest area: {thin}. Only {len(real[thin])} {thin} bowler(s) in the squad have an IPL "
            f"workload since {RECENT_FROM} ({', '.join(real[thin]) or 'none'}), so bowling depth options "
            f"are {'spinners' if thin == 'spin' else 'pace bowlers'} only." if thin else "No thin bowling type.")
    return order[:DEPTH_ROLES], thin, note


def pool_with_roles(con) -> pd.DataFrame:
    df = con.execute(POOL_SQL, [RECENT_FROM]).df()
    if df.empty:
        return df
    # Rates from the WEIGHTED sums (last season counts twice). Dividing by .where(>0) turns
    # "no balls" into NaN, which is never ranked.
    def rate(num, den, scale):
        return (scale * df[num] / df[den].where(df[den] > 0)).astype(float)
    df["pp_sr"] = rate("pp_runs_w", "pp_balls_w", 100).round(1)
    df["death_sr"] = rate("death_runs_w", "death_balls_w", 100).round(1)
    df["econ"] = rate("runs_w", "balls_w", 6).round(2)
    df["death_econ"] = rate("death_runs_w2", "death_balls_bowled_w", 6).round(2)
    df["age"] = pd.to_numeric(df.age, errors="coerce")

    # Other T20 numbers, if load_other_t20.py has been run
    other_cols = ["o_comps", "o_games", "o_pp_faced", "o_death_faced", "o_balls", "o_death_balls"]
    if have_other_t20(con):
        df = df.merge(con.execute(OTHER_SQL).df(), on="player", how="left")
        for c in ["o_pp_faced", "o_death_faced", "o_balls", "o_death_balls", "o_games"]:
            df[c] = df[c].fillna(0).astype(int)
        df["o_pp_sr"] = (100 * df.o_pp_runs / df.o_pp_faced.where(df.o_pp_faced > 0)).astype(float).round(1)
        df["o_death_sr"] = (100 * df.o_death_runs / df.o_death_faced.where(df.o_death_faced > 0)).astype(float).round(1)
        df["o_econ"] = (6 * df.o_runs / df.o_balls.where(df.o_balls > 0)).astype(float).round(2)
        df["o_death_econ"] = (6 * df.o_death_conceded / df.o_death_balls.where(df.o_death_balls > 0)).astype(float).round(2)
    else:
        for c in other_cols:
            df[c] = 0 if c != "o_comps" else ""
        for c in ["o_pp_sr", "o_death_sr", "o_econ", "o_death_econ"]:
            df[c] = float("nan")
    df["roles"] = [roles_of(p) for p in df.itertuples()]
    df["bowl_type"] = df.bowling_style.map(bowl_type)
    return df


def flags_of(p) -> str:
    """Warnings a scout would want next to the numbers."""
    out = []
    if pd.notna(p.age) and p.age >= OLD_AGE:
        out.append(f"aged {OLD_AGE}+")
    if p.ipl_caps == 0:
        pass                                   # never played IPL: "no 2026 games" would be noise
    elif p.last_season_games == 0:
        out.append("no 2026 IPL games")
    elif p.last_season_games < FEW_GAMES:
        out.append(f"only {p.last_season_games} game{'s' if p.last_season_games > 1 else ''} in 2026")
    return ", ".join(out)


def target_table(con, team: str, role: str | None = None, bowling: str | None = None,
                 indian_only: bool = False, top_n: int = TOP_N, exclude=()):
    """(state, gaps, shortlist DataFrame, number of pool players with too little IPL data).

    bowling: 'pace' or 'spin' to keep only that kind of bowler (from the official list's styles);
    indian_only: leave out overseas players, e.g. to keep a team's last overseas slot free.
    exclude: players the person has ruled out ("Not for us"); the list refills without them.
    Ranking: players who played in the last IPL season come first, then by the role's number
    (which already weights the last season double). Too few qualified? Small-sample players fill in.
    """
    state = team_state(con, team)
    gaps = _gaps(con, team)
    if role:
        gaps = {role: gaps.get(role, 0)} if role in TARGETS else {}
    pool = pool_with_roles(con)
    if pool.empty:
        return state, gaps, pd.DataFrame(), 0

    buyable = pool[pool.base_price_cr <= state["max_bid"]]
    if state["overseas_left"] <= 0 or indian_only:
        buyable = buyable[~buyable.overseas]
    if bowling in ("pace", "spin"):
        buyable = buyable[buyable.bowl_type == bowling]
    if exclude:
        buyable = buyable[~buyable.player.isin(set(exclude))]

    # Overseas bowlers of a type the squad already has plenty of (e.g. CSK with Noor Ahmad and
    # Akeal Hosein: another overseas spinner) are flagged and ranked after everyone else.
    os_count = {kind: sum(o for _, o in players) for kind, players in squad_mix(con, team).items()}
    # The price model's likely price: a player CAN be bought if his base fits the max bid, but if he
    # is likely to go for more than the team can bid, he is ranked after the ones it can afford.
    preds = predictions_df(con)
    if not preds.empty:
        buyable = buyable.merge(preds[["player", "price_cr"]].rename(columns={"price_cr": "likely_cr"}),
                                on="player", how="left")
    else:
        buyable = buyable.assign(likely_cr=float("nan"))
    buyable = buyable.assign(pricey=buyable.likely_cr.fillna(0) > state["max_bid"])
    all_buyable = buyable

    # No role gaps left but slots and money: show DEPTH options (thinnest areas first) rather than
    # nothing. With nothing, the model filled the silence with the team's OWN players.
    depth, thin = False, None
    loop = gaps
    if not role and not any(n > 0 for n in gaps.values()) and state["slots_left"] > 0:
        depth_roles, thin, _ = depth_plan(con, team)
        depth, loop = True, {r: 0 for r in depth_roles}
        if bowling in ("pace", "spin"):
            thin = None                  # the person chose a bowling type: respect it

    rows = []
    for gap_role, needed in loop.items():
        col, higher, label, sample_col, sample_label = RANK_BY[gap_role]
        if all_buyable.empty:        # squad full or no money left: nobody to rank (and pandas
            break                    # drops the columns when filtering an empty frame)
        buyable = all_buyable.assign(crowded=(all_buyable.overseas
                                              & all_buyable.bowl_type.map(lambda k: os_count.get(k, 0) >= CROWDED))
                                     if "bowler" in gap_role else False)
        if depth and thin and "bowler" in gap_role:
            buyable = buyable[buyable.bowl_type == thin]
            if buyable.empty:
                continue
        fits = buyable[buyable.roles.map(lambda r: gap_role in r).astype(bool)].assign(small=False)
        if (~fits.crowded).sum() < top_n:      # fill up with clearly-labelled small samples
            extra = buyable[(buyable[sample_col] >= SMALL_SAMPLE[gap_role])
                            & ~buyable.player.isin(fits.player)].assign(small=True)
            fits = pd.concat([fits, extra])
        # Tiers before numbers: regulars last season (5+ games) first, then fringe (1-4), then none.
        # A good economy from 4 games shouldn't outrank a full season.
        fits = fits.assign(other_only=False,
                           tier=pd.cut(fits.last_season_games, [-1, 0, FEW_GAMES - 1, 999],
                                       labels=[2, 1, 0]).astype(int))
        fits = fits.sort_values(["crowded", "pricey", "small", "tier", col],
                                ascending=[True, True, True, True, not higher]).head(top_n)

        # Players with OTHER T20 numbers only (no IPL record) ALWAYS get a few places of their own,
        # after the IPL players, so domestic options are never crowded out by overseas IPL names.
        o_col, o_sample = OTHER_RANK[gap_role]
        other = buyable[(buyable[sample_col] < SMALL_SAMPLE[gap_role])
                        & (buyable[o_sample] >= SMALL_SAMPLE[gap_role])
                        & ~buyable.player.isin(fits.player)]
        n_other = OTHER_EXTRA + max(top_n - len(fits), 0)
        other = other.sort_values(["crowded", "pricey", o_col], ascending=[True, True, not higher]).head(n_other)
        fits = pd.concat([fits, other.assign(small=True, other_only=True, tier=3)])
        for rank, p in enumerate(fits.itertuples(), 1):
            rows.append({"role": gap_role, "needs": needed, "rank": rank, "player": p.player,
                         "overseas": bool(p.overseas), "set": p.set_no, "base_cr": p.base_price_cr,
                         "measure": label,
                         "value": getattr(p, o_col) if p.other_only else getattr(p, col),
                         "other_only": bool(p.other_only),
                         "sample": (f"{getattr(p, o_sample)} balls outside the IPL" if p.other_only
                                    else f"{getattr(p, sample_col)} {sample_label}"),
                         "other_t20": (f"{label} {getattr(p, o_col)} from {getattr(p, o_sample)} balls "
                                       f"({p.o_comps})" if getattr(p, o_sample) > 0 else ""),
                         "unsold_earlier": bool(p.went_unsold),
                         "style": p.bowling_style.title() if "bowler" in gap_role else "",
                         "age": None if pd.isna(p.age) else int(p.age),
                         "games_2026": int(p.last_season_games), "ipl_caps": int(p.ipl_caps),
                         "crowded": bool(p.crowded), "pricey": bool(p.pricey), "depth": depth,
                         "flags": ", ".join(x for x in [flags_of(p),
                                                        (f"likely Rs {p.likely_cr:.2f} cr is above {team}'s max bid "
                                                         f"Rs {state['max_bid']:.2f} cr") if p.pricey else "",
                                                        (f"{team} already has {os_count[p.bowl_type]} overseas "
                                                         f"{'spinners' if p.bowl_type == 'spin' else 'pacers'}")
                                                        if p.crowded else "",
                                                        ("OTHER T20 ONLY, no IPL record" if p.ipl_caps == 0
                                                         else "OTHER T20 ONLY, too little IPL data")
                                                        if p.other_only
                                                        else ("small sample" if p.small else "")] if x)})
    no_data = int((pool.pp_balls_faced + pool.death_balls_faced + pool.balls_bowled
                   + pool.o_pp_faced + pool.o_death_faced + pool.o_balls == 0).sum())
    table = pd.DataFrame(rows)
    if not table.empty:                       # add the price model's view, if it has been saved
        table = table.merge(predictions_df(con), on="player", how="left")
    return state, gaps, table, no_data


def _player_line(team: str, p, has_price: bool) -> str:
    """One shortlist line that carries EVERYTHING about that player: who he is, his numbers (and
    where they come from), price, and his own warnings. Warnings sit on the player's own line so the
    model can't attach one player's warning to another."""
    who = ", ".join(t for t in [
        "overseas" if p.overseas else "Indian", p.style.lower() if p.style else "",
        f"age {p.age}" if p.age else "",
        (f"{p.games_2026} IPL game{'' if p.games_2026 == 1 else 's'} in 2026" if p.ipl_caps
         else "never played in the IPL")] if t)
    if p.other_only:
        numbers = (f"numbers from OUTSIDE THE IPL only (not comparable with IPL numbers): "
                   f"{p.measure} {p.value} from {p.sample}")
    else:
        numbers = f"IPL {p.measure} {p.value} from {p.sample}"
        if p.other_t20:
            numbers += f"; outside the IPL: {p.other_t20}"
    price = f"base Rs {p.base_cr:.2f} cr"
    if has_price and pd.notna(p.price_cr):
        price += (f", price model: {p.p_sold:.0%} chance to sell, likely Rs {p.price_cr:.2f} cr "
                  f"(range {p.band_low_cr:.2f}-{p.band_high_cr:.2f})")
    warnings = [w.strip() for w in p.flags.split(",") if w.strip()] if p.flags else []
    warnings = [w for w in warnings if not w.startswith(("OTHER T20 ONLY", f"{team} already has", "likely Rs"))]
    if p.unsold_earlier:
        warnings.append("went unsold earlier")
    verdict = ""
    if p.crowded:
        verdict = (f" NOT RECOMMENDED: {team} already has enough overseas bowlers of this type "
                   f"({[f for f in p.flags.split(', ') if f.startswith(team + ' already has')][0]}).")
    elif p.pricey:
        verdict = (f" PROBABLY TOO EXPENSIVE: likely Rs {p.price_cr:.2f} cr is above {team}'s max bid."
                   if has_price and pd.notna(p.price_cr) else f" PROBABLY TOO EXPENSIVE for {team}.")
    return (f"{p.rank}. {p.player} ({who}). {numbers}. {price}. "
            f"Warnings for {p.player}: {'; '.join(warnings).upper() if warnings else 'none'}.{verdict}")


def suggest_targets(con, team: str, role: str | None = None, bowling: str | None = None,
                    indian_only: bool = False, top_n: int = TOP_N, exclude=()) -> str:
    team = team.upper().strip()
    if team not in TEAMS:
        return f"Unknown team '{team}'. Use one of: {', '.join(TEAMS)}."
    if role and role not in TARGETS:
        return f"Unknown role '{role}'. Use one of: {', '.join(TARGETS)}."
    state, gaps, table, no_data = target_table(con, team, role, bowling, indian_only, top_n, exclude)

    head = (f"NEXT TARGETS for {team} | purse left Rs {state['purse_left']:.2f} cr | "
            f"max bid now Rs {state['max_bid']:.2f} cr | slots left {state['slots_left']} | "
            f"overseas slots left {state['overseas_left']}")
    if state["slots_left"] <= 0:
        return head + "\nThe squad is full: no more targets."
    available = con.execute("SELECT COUNT(*) FROM auction_available").fetchone()[0]
    if available == 0:
        return head + "\nNo auction pool loaded (or everyone is sold), so there is nobody to suggest."
    depth = not table.empty and bool(table.get("depth", pd.Series([False])).any())
    if (not gaps or all(n <= 0 for n in gaps.values())) and not depth:
        return head + "\nNo role gaps left" + (f" for {role}" if role else "") + \
               ". Any further buys are depth, not needs."

    lines = [head,
             f"Ranked from {available} players still available. Stats are IPL {RECENT_FROM} onward. "
             f"Numbers weight the last season double. Regulars in 2026 (5+ games) are ranked first, "
             f"then fringe players, then players who didn't play in 2026. "
             f"Base prices are the official minimums; 'likely' prices are the price model's estimates "
             f"from past auctions, not certainties."]
    lines.append(mix_text(squad_mix(con, team)))
    lines.append(f"Players already in {team}'s squad are NOT targets: never suggest them.")
    if depth:
        _, _, note = depth_plan(con, team)
        lines.append(f"NO ROLE GAPS: every role is already covered. These are DEPTH options (backups, "
                     f"not needs), thinnest area first. {note}")
        loop = {r: 0 for r in dict.fromkeys(table.role)}
    else:
        loop = {r: n for r, n in gaps.items() if n > 0}
    for gap_role, needed in loop.items():
        part = table[table.role == gap_role] if not table.empty else table
        what = "DEPTH" if depth else f"needs {needed}"
        lines.append(f"{gap_role.upper()} ({what}), ranked by {RANK_BY[gap_role][2]}:")
        if part.empty:
            lines.append("  nobody available who fits this role and the budget")
        for p in part.itertuples():
            lines.append("  " + _player_line(team, p, "price_cr" in part))
    lines.append(f"Not ranked: {no_data} available players with no IPL data since {RECENT_FROM} and no "
                 f"other T20 data loaded, so there is nothing to compare them on.")
    return "\n".join(lines)


SUGGEST_TARGETS = {
    "type": "function",
    "function": {
        "name": "suggest_targets",
        "description": (
            "Returns a shortlist of players STILL AVAILABLE in the 2027 auction pool for one team: "
            "for each role the team still needs, the top candidates it can afford right now, ranked by "
            "their recent IPL numbers (powerplay strike rate, death strike rate, death economy or economy), "
            "with base price and overseas status. Uses the live auction state, so it changes as players are sold. "
            "Use it for questions like who a team should target or bid for next, or the best available "
            "death bowler for a team. It does not predict sale prices and has no data on uncapped players."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "team": {"type": "string", "enum": TEAMS,
                         "description": "The team's short code, e.g. RCB for Royal Challengers Bengaluru."},
                "role": {"type": "string", "enum": list(TARGETS),
                         "description": "Only this role. Leave it out to cover every role the team still needs."},
            },
            "required": ["team"],
        },
    },
}


if __name__ == "__main__":
    from pathlib import Path
    db = Path(__file__).resolve().parents[2] / "data" / "auction_room.duckdb"
    con = duckdb.connect(str(db), read_only=True)
    print(suggest_targets(con, (sys.argv[1] if len(sys.argv) > 1 else "CSK").upper()))