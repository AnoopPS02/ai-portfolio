"""Player comparison: 'Bumrah vs Arshdeep in the death overs', as a table AND a chart.

The model never draws anything and never does the maths. It only chooses WHAT to compare
(players, skill, phase). Code computes every number and draws the chart from the data,
so the chart can't disagree with the table.

Setup: uv add matplotlib
Try:   uv run python -m auction_room.compare
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                  # draw to files, no window (works in scripts and servers)
import matplotlib.pyplot as plt
import pandas as pd

from auction_room.tools import _find

ROOT = Path(__file__).resolve().parents[2]
CHARTS = ROOT / "data" / "charts"
FROM_SEASON = 2023                     # recent form only
SMALL_SAMPLE = 60                      # fewer balls than this (10 overs) = treat with caution
PHASES = ["powerplay", "middle", "death", "all"]

# Both queries: one row per season for ONE player. Parameters, in order:
#   player_id, FROM_SEASON, phase, phase     (phase = 'all' means every phase)
BOWLING_SQL = """
SELECT m.season,
       -- TODO 1: legal balls, runs conceded, bowler wickets, and economy (runs per 6 legal balls,
       --         ROUND to 2, NULLIF to avoid dividing by zero). Name them:
       --         balls, runs, wickets, economy
       --         Cast the SUMs with ::INT, or pandas shows 60.0 balls.
       SUM(is_legal_ball::INT)::INT as balls,
       SUM(runs_conceded)::INT as runs,
       sum(is_bowler_wicket::INT)::INT as wickets,
       ROUND(SUM(d.runs_conceded) * 6.0 / NULLIF(SUM(d.is_legal_ball::INT), 0), 2) as economy
FROM deliveries d JOIN matches m USING (match_id)
WHERE d.bowler_id = ? AND m.season >= ? AND NOT d.is_super_over
  AND (? = 'all' OR d.phase = ?)
GROUP BY m.season
ORDER BY m.season
"""

BATTING_SQL = """
SELECT m.season,
       -- TODO 2: balls faced, runs (batter's runs), boundaries (fours + sixes) and
       --         strike_rate (runs per 100 balls faced, ROUND to 1). Name them:
       --         balls, runs, boundaries, strike_rate
       --         Cast the SUMs with ::INT here too.
       SUM(d.is_ball_faced::INT)::INT AS balls,
       SUM(d.runs_batter)::INT AS runs,
       SUM(d.is_four::INT + d.is_six::INT)::INT AS boundaries,
       ROUND(100.0 * SUM(d.runs_batter) / NULLIF(SUM(d.is_ball_faced::INT), 0), 1) AS strike_rate
FROM deliveries d JOIN matches m USING (match_id)
WHERE d.batter_id = ? AND m.season >= ? AND NOT d.is_super_over
  AND (? = 'all' OR d.phase = ?)
GROUP BY m.season
ORDER BY m.season
"""


def _resolve(con, names):
    """Each name -> exactly one (player_id, cricsheet_name), or an error sentence."""
    found = []
    for n in names:
        m = _find(con, n)
        if not m:
            return None, f"No IPL player found matching '{n}'."
        if len(m) > 1:
            return None, (f"'{n}' matches several players: {', '.join(x[1] for x in m[:8])}. "
                          f"Ask the user which one.")
        found.append(m[0])
    return found, None


def compare_players(con, names: list[str], skill: str = "bowling", phase: str = "all") -> str:
    if not 2 <= len(names) <= 4:
        return "Compare between 2 and 4 players."
    if skill not in ("bowling", "batting") or phase not in PHASES:
        return f"skill must be bowling or batting; phase must be one of {', '.join(PHASES)}."
    players, error = _resolve(con, names)
    if error:
        return error

    sql, metric = (BOWLING_SQL, "economy") if skill == "bowling" else (BATTING_SQL, "strike_rate")
    tables = []
    for pid, pname in players:
        df = con.execute(sql, [pid, FROM_SEASON, phase, phase]).df()
        df.insert(0, "player", pname)
        tables.append(df)
    data = pd.concat(tables, ignore_index=True)

    # ---- the text the model reads: per season, plus totals computed HERE, not by the model ----
    lines = [f"{skill.upper()} COMPARISON, phase: {phase}, seasons {FROM_SEASON} onward."]

    summary = {}

    for (_, pname), g in zip(players, tables):          # every player, even one with no rows
        if g.empty or g["balls"].sum() == 0:
            lines.append(f"\n{pname}: no {skill} in this phase since {FROM_SEASON}.")
            continue
        balls, runs = int(g["balls"].sum()), int(g["runs"].sum())
        if skill == "bowling":
            w = int(g["wickets"].sum())
            per_wkt = f"{balls / w:.1f} balls per wicket" if w else "no wickets"
            total = f"TOTAL {balls} balls, {runs} runs, {w} wickets, economy {runs * 6 / balls:.2f}, {per_wkt}"
            summary[pname] = {"economy": runs * 6 / balls, "per_wkt": balls / w if w else None, "wickets": w}
        else:
            total = f"TOTAL {balls} balls, {runs} runs, {int(g['boundaries'].sum())} boundaries, strike rate {runs * 100 / balls:.1f}"
            summary[pname] = {"strike_rate": runs * 100 / balls, "runs": runs}
        flag = f"  (small sample: under {SMALL_SAMPLE} balls, treat with caution)" if balls < SMALL_SAMPLE else ""
        lines.append(f"\n{pname}: {total}{flag}\n" + g.drop(columns="player").to_string(index=False))

    if len(summary) >= 2:
        if skill == "bowling":
            econ = min(summary, key=lambda p: summary[p]["economy"])
            takers = {p: v["per_wkt"] for p, v in summary.items() if v["per_wkt"]}
            strike = min(takers, key=takers.get) if takers else "nobody"
            most = max(summary, key=lambda p: summary[p]["wickets"])
            # Whole sentences with EVERY player's number, so the model can't swap one measure for
            # another ("takes wickets more often" is balls per wicket, not the wicket count).
            def each(key, fmt):
                return "; ".join(f"{p} {fmt(v[key])}" for p, v in summary.items() if v[key] is not None)
            lines.append("\nVERDICT (computed):")
            lines.append(f"- More economical: {econ}. Economy: {each('economy', lambda x: f'{x:.2f}')}.")
            if takers:
                lines.append(f"- Takes wickets more often: {strike}, one every {takers[strike]:.1f} balls. "
                             f"Balls per wicket: {each('per_wkt', lambda x: f'{x:.1f}')}.")
            lines.append(f"- Most wickets in total: {most}. Wickets: {each('wickets', str)}.")
        else:
            sr = max(summary, key=lambda p: summary[p]["strike_rate"])
            most = max(summary, key=lambda p: summary[p]["runs"])
            lines.append("\nVERDICT (computed):")
            lines.append(f"- Scores faster: {sr}. Strike rate: "
                         + "; ".join(f"{p} {v['strike_rate']:.1f}" for p, v in summary.items()) + ".")
            lines.append(f"- Most runs: {most}. Runs: "
                         + "; ".join(f"{p} {v['runs']}" for p, v in summary.items()) + ".")

    # ---- the chart: drawn from exactly the same numbers ----
    path = draw_chart(data, metric, skill, phase)
    lines.append(f"\nCHART saved: {path.relative_to(ROOT)}")
    return "\n".join(lines)


CHART_MIN_BALLS = 18          # 3 overs: fewer balls than this in a season is too few to plot as a trend


def _ymax(solid: pd.DataFrame, metric: str) -> float:
    """Top of the useful range: the highest well-sampled value plus some headroom."""
    return float(solid[metric].max()) * 1.15 if not solid.empty else float("inf")


def draw_chart(data: pd.DataFrame, metric: str, skill: str, phase: str) -> Path:
    CHARTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    # Seasons with very few balls (e.g. 6 balls at the death) are noise: draw them faded and
    # unconnected, and leave them out of the axis range so one silly number can't squash the chart.
    solid = data[data["balls"] >= CHART_MIN_BALLS]
    for pname, g in data.groupby("player", sort=False):
        ok = g[g["balls"] >= CHART_MIN_BALLS]
        line, = ax.plot(ok["season"], ok[metric], marker="o", label=pname)
        tiny = g[g["balls"] < CHART_MIN_BALLS]
        ax.plot(tiny["season"], tiny[metric].clip(upper=_ymax(solid, metric)), marker="o", linestyle="none",
                color=line.get_color(), alpha=0.3)
        for _, r in g.iterrows():                       # show the sample size on every point
            small = r["balls"] < CHART_MIN_BALLS
            ax.annotate(f"{int(r['balls'])}b" + (" (too few)" if small else ""),
                        (r["season"], min(r[metric], _ymax(solid, metric))),
                        textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8,
                        alpha=0.5 if small else 1)
    label = "Economy (lower is better)" if metric == "economy" else "Strike rate (higher is better)"
    ax.set(title=f"{skill.title()} in {phase} overs: {' vs '.join(data['player'].unique())}",
           xlabel="Season", ylabel=label)
    ax.set_xticks(sorted(data["season"].unique()))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    slug = "_vs_".join(p.replace(" ", "") for p in data["player"].unique()).lower()
    path = CHARTS / f"{slug}_{skill}_{phase}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# TODO 3: the schema. Three arguments:
#   names -> NEW: a list. JSON schema for a list of strings is
#            {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4, "description": ...}
#   skill -> enum ["bowling", "batting"]
#   phase -> enum PHASES
#   Description: what it returns (per-season table + totals + a chart file), when to use it
#   ("X vs Y", "who is better at the death"), and that it only covers seasons from FROM_SEASON.
COMPARE_PLAYERS = {
    "type": "function",
    "function": {
        "name": "compare_players",
        "description": (
            "Compares 2 to 4 IPL players side by side, for batting or bowling, in one phase of the innings "
            f"(powerplay, middle, death) or all phases, for seasons {FROM_SEASON} onward. Returns a per-season "
            "table for each player, totals computed from the data, small-sample warnings, and a saved chart file. "
            "Use it for questions like 'Bumrah vs Arshdeep at the death' or 'who is the better powerplay batter'. "
            f"It has no seasons before {FROM_SEASON}; for a single player's full career use get_player_stats."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 4,
                    "description": "The players to compare, as the user said them, e.g. ['Bumrah', 'Arshdeep Singh'].",
                },
                "skill": {
                    "type": "string",
                    "enum": ["bowling", "batting"],
                    "description": "Compare their bowling or their batting.",
                },
                "phase": {
                    "type": "string",
                    "enum": PHASES,
                    "description": "Overs to compare: powerplay (1-6), middle (7-15), death (16-20), or all.",
                },
            },
            "required": ["names", "skill", "phase"],
        },
    },
}


if __name__ == "__main__":
    import duckdb
    con = duckdb.connect(str(ROOT / "data" / "auction_room.duckdb"), read_only=True)
    print(compare_players(con, ["Jasprit Bumrah", "Arshdeep Singh"], "bowling", "death"))