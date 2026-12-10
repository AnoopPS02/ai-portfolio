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
from auction_room.team_needs import RECENT_FROM, SQUAD_SQL, TARGETS, roles_of

TOP_N = 3     # candidates per role

POOL_SQL = """
WITH recent AS (
    SELECT d.*
    FROM deliveries d JOIN matches m USING (match_id)
    WHERE m.season >= ? AND NOT d.is_super_over
),
bat AS (
    SELECT batter_id AS player_id,
           SUM(is_ball_faced::INT) FILTER (WHERE phase = 'powerplay') AS pp_balls_faced,
           SUM(runs_batter)        FILTER (WHERE phase = 'powerplay') AS pp_runs,
           SUM(is_ball_faced::INT) FILTER (WHERE phase = 'death')     AS death_balls_faced,
           SUM(runs_batter)        FILTER (WHERE phase = 'death')     AS death_runs
    FROM recent
    GROUP BY ALL
),
bowl AS (
    SELECT bowler_id AS player_id,
           SUM(is_legal_ball::INT)                                AS balls_bowled,
           SUM(runs_conceded)                                     AS runs_conceded,
           SUM(is_bowler_wicket::INT)                             AS wickets,
           SUM(is_legal_ball::INT) FILTER (WHERE phase = 'death') AS death_balls_bowled,
           SUM(runs_conceded)      FILTER (WHERE phase = 'death') AS death_runs_conceded
    FROM recent
    GROUP BY ALL
)
SELECT a.player, a.overseas, a.base_price_cr::DOUBLE AS base_price_cr, a.set_no, a.specialism,
       COALESCE(a.bowling_style, '') AS bowling_style,
       a.went_unsold,
       COALESCE(b.pp_balls_faced, 0)::INT      AS pp_balls_faced,
       COALESCE(b.pp_runs, 0)::INT             AS pp_runs,
       COALESCE(b.death_balls_faced, 0)::INT   AS death_balls_faced,
       COALESCE(b.death_runs, 0)::INT          AS death_runs,
       COALESCE(w.balls_bowled, 0)::INT        AS balls_bowled,
       COALESCE(w.runs_conceded, 0)::INT       AS runs_conceded,
       COALESCE(w.wickets, 0)::INT             AS wickets,
       COALESCE(w.death_balls_bowled, 0)::INT  AS death_balls_bowled,
       COALESCE(w.death_runs_conceded, 0)::INT AS death_runs_conceded
FROM auction_available a
LEFT JOIN bat  b USING (player_id)
LEFT JOIN bowl w USING (player_id)
"""

# role -> (column, True if higher is better, how to say it, the sample it's based on)
RANK_BY = {
    "powerplay batter": ("pp_sr", True, "powerplay strike rate", "pp_balls_faced", "powerplay balls faced"),
    "finisher": ("death_sr", True, "death-over strike rate", "death_balls_faced", "death balls faced"),
    "death bowler": ("death_econ", False, "death-over economy", "death_balls_bowled", "death balls bowled"),
    "frontline bowler": ("econ", False, "economy", "balls_bowled", "balls bowled"),
}


def bowl_type(style: str) -> str:
    """'RIGHT ARM Off Spin' -> 'spin', 'LEFT ARM Fast Medium' -> 'pace', from the official list."""
    s = (style or "").lower()
    if any(w in s for w in ("spin", "orthodox", "unorthodox")):
        return "spin"
    if any(w in s for w in ("fast", "medium")):
        return "pace"
    return ""


def _gaps(con, team: str) -> dict:
    squad = con.execute(SQUAD_SQL, [RECENT_FROM, team]).df()
    counts = {role: 0 for role in TARGETS}
    for p in squad.itertuples():
        for r in roles_of(p):
            counts[r] += 1
    return {role: want - counts[role] for role, want in TARGETS.items() if counts[role] < want}


def pool_with_roles(con) -> pd.DataFrame:
    df = con.execute(POOL_SQL, [RECENT_FROM]).df()
    if df.empty:
        return df
    # Rates in pandas: the divisions guard against 0 with .where (0 balls -> NaN, never ranked)
    df["pp_sr"] = (100 * df.pp_runs / df.pp_balls_faced.where(df.pp_balls_faced > 0)).round(1)
    df["death_sr"] = (100 * df.death_runs / df.death_balls_faced.where(df.death_balls_faced > 0)).round(1)
    df["econ"] = (6 * df.runs_conceded / df.balls_bowled.where(df.balls_bowled > 0)).round(2)
    df["death_econ"] = (6 * df.death_runs_conceded / df.death_balls_bowled.where(df.death_balls_bowled > 0)).round(2)
    df["roles"] = [roles_of(p) for p in df.itertuples()]
    df["bowl_type"] = df.bowling_style.map(bowl_type)
    return df


def target_table(con, team: str, role: str | None = None, bowling: str | None = None,
                 indian_only: bool = False, top_n: int = TOP_N):
    """(state, gaps, shortlist DataFrame, number of pool players with too little IPL data).

    bowling: 'pace' or 'spin' to keep only that kind of bowler (from the official list's styles);
    indian_only: leave out overseas players, e.g. to keep a team's last overseas slot free.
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

    rows = []
    for gap_role, needed in gaps.items():
        col, higher, label, sample_col, sample_label = RANK_BY[gap_role]
        if buyable.empty:            # squad full or no money left: nobody to rank (and pandas
            break                    # drops the columns when filtering an empty frame)
        fits = buyable[buyable.roles.map(lambda r: gap_role in r).astype(bool)]
        fits = fits.sort_values(col, ascending=not higher).head(top_n)
        for rank, p in enumerate(fits.itertuples(), 1):
            rows.append({"role": gap_role, "needs": needed, "rank": rank, "player": p.player,
                         "overseas": bool(p.overseas), "set": p.set_no, "base_cr": p.base_price_cr,
                         "measure": label, "value": getattr(p, col),
                         "sample": f"{getattr(p, sample_col)} {sample_label}",
                         "unsold_earlier": bool(p.went_unsold), "style": p.bowling_style.title()})
    no_data = int((pool.pp_balls_faced + pool.death_balls_faced + pool.balls_bowled == 0).sum())
    table = pd.DataFrame(rows)
    if not table.empty:                       # add the price model's view, if it has been saved
        table = table.merge(predictions_df(con), on="player", how="left")
    return state, gaps, table, no_data


def suggest_targets(con, team: str, role: str | None = None, bowling: str | None = None,
                    indian_only: bool = False, top_n: int = TOP_N) -> str:
    team = team.upper().strip()
    if team not in TEAMS:
        return f"Unknown team '{team}'. Use one of: {', '.join(TEAMS)}."
    if role and role not in TARGETS:
        return f"Unknown role '{role}'. Use one of: {', '.join(TARGETS)}."
    state, gaps, table, no_data = target_table(con, team, role, bowling, indian_only, top_n)

    head = (f"NEXT TARGETS for {team} | purse left Rs {state['purse_left']:.2f} cr | "
            f"max bid now Rs {state['max_bid']:.2f} cr | slots left {state['slots_left']} | "
            f"overseas slots left {state['overseas_left']}")
    if state["slots_left"] <= 0:
        return head + "\nThe squad is full: no more targets."
    available = con.execute("SELECT COUNT(*) FROM auction_available").fetchone()[0]
    if available == 0:
        return head + "\nNo auction pool loaded (or everyone is sold), so there is nobody to suggest."
    if not gaps or all(n <= 0 for n in gaps.values()):
        return head + "\nNo role gaps left" + (f" for {role}" if role else "") + \
               ". Any further buys are depth, not needs."

    lines = [head,
             f"Ranked from {available} players still available. Stats are IPL {RECENT_FROM} onward. "
             f"Base prices are the official minimums; 'likely' prices are the price model's estimates "
             f"from past auctions, not certainties."]
    for gap_role, needed in gaps.items():
        if needed <= 0:
            continue
        part = table[table.role == gap_role] if not table.empty else table
        lines.append(f"{gap_role.upper()} (needs {needed}), ranked by {RANK_BY[gap_role][2]}:")
        if part.empty:
            lines.append("  nobody available who fits this role and the budget")
        for p in part.itertuples():
            tags = ", ".join(t for t in [p.style if p.style else "", "overseas" if p.overseas else "Indian",
                                         "went unsold earlier" if p.unsold_earlier else ""] if t)
            price = ""
            if "price_cr" in part and pd.notna(p.price_cr):
                price = (f"; price model: {p.p_sold:.0%} chance to sell, likely Rs {p.price_cr:.2f} cr "
                         f"(range {p.band_low_cr:.2f}-{p.band_high_cr:.2f})")
            lines.append(f"  {p.rank}. {p.player} ({tags + ', ' if tags else ''}set {p.set}, base Rs {p.base_cr:.2f} cr): "
                         f"{p.measure} {p.value} from {p.sample}{price}")
    lines.append(f"Not ranked: {no_data} available players with no IPL data since {RECENT_FROM} "
                 f"(mostly uncapped), so there is nothing to compare them on.")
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