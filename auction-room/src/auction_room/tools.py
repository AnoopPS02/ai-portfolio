"""Tools the model can call.

A tool is two things:
  1. a normal Python function that does the work (runs SQL here), and
  2. a JSON schema that describes it to the model: name, what it does, its arguments.
The model never runs anything. It only replies "please call get_player_stats with
{name: ..., season: ...}". Your code runs the function and sends the result back.
"""

from auction_room.prices import auction_status


def _search(con, pattern: str):
    return con.execute(
        "SELECT player_id, name FROM players WHERE name ILIKE ? ORDER BY name",
        [pattern],
    ).fetchall()


def _find(con, name: str):
    """Try the name as typed, then looser patterns for full names like 'Virat Kohli'."""
    matches = _search(con, f"%{name}%")                 # 1. as typed: 'Dhoni', 'MS Dhoni'
    words = name.split()
    if matches or len(words) < 2:
        return matches

    first, surname = words[0], words[-1]
    matches = _search(con, f"{first[0]}% {surname}")    # 2. 'Virat Kohli' -> 'V% Kohli'
    if matches:
        return matches

    return _search(con, f"%{surname}%")                 # 3. surname only; may return several


def _games(con, player_id: str) -> int:
    return con.execute("""SELECT COUNT(DISTINCT match_id) FROM deliveries
                          WHERE ? IN (batter_id, bowler_id, non_striker_id)""", [player_id]).fetchone()[0]


def _obvious_one(con, name: str, matches):
    """'Kohli' matches V Kohli (276 games) and T Kohli (4). When one player has played far more
    (10x the next, and at least 50 games), he's obviously the one meant: pick him and say so.
    'Sharma' (Rohit 276, Sandeep 142...) stays ambiguous, and the model asks the user."""
    games = sorted(((_games(con, pid), pid, pname) for pid, pname in matches), reverse=True)
    (top_g, top_id, top_name), (second_g, _, _) = games[0], games[1]
    if top_g >= 50 and top_g >= 10 * max(second_g, 1):
        others = ", ".join(f"{n} ({g} games)" for g, _, n in games[1:4])
        return [(top_id, top_name)], (f" | NOTE: '{name}' also matches {others}; "
                                      f"showing {top_name} ({top_g} IPL games), the obvious one.")
    return matches, ""


def _season_rows(con, view: str, player_id: str, season):
    # `view` is always one of our own fixed names, never user text, so the f-string is safe.
    # Values that come from the model (player_id, season) still go in as ? parameters.
    sql = f"SELECT * EXCLUDE (player_id, player_name) FROM {view} WHERE player_id = ?"
    params = [player_id]
    if season is not None:
        sql += " AND season = ?"
        params.append(season)
    return con.execute(sql + " ORDER BY season", params).df()


def get_player_stats(con, name: str, season=None) -> str:
    """Season-level IPL batting and bowling for one player, as text for the model."""
    if season is not None:
        season = int(season)   # models sometimes send "2016" as a string; don't trust the type

    matches = _find(con, name)

    # TODO 2: handle the two cases where there isn't exactly one player.
    #   - 0 matches  -> return a short sentence the MODEL can act on
    #   - 2+ matches -> return the matching names so the model can ask the user which one
    #   There is no input() here: a tool can't talk to the user. It talks to the model,
    #   and the model decides what to say. Return text, don't print it.

    note = ""
    if len(matches) > 1:
        matches, note = _obvious_one(con, name, matches)

    if len(matches) == 0:
        return f"No IPL player found matching '{name}'."
    elif len(matches) > 1:
        names = ', '.join(name for _, name in matches[:10])  # build "RG Sharma, Ishant Sharma, MM Sharma" from the tuples
        return f"Several players match '{name}': {names}(and {len(matches) - 10} more). Ask the user which one they mean, or for a fuller name."

    player_id, player_name = matches[0]
    first, last = con.execute("SELECT MIN(season), MAX(season) FROM matches").fetchone()
    if season is not None and not first <= season <= last:
        # Still give the auction status: "Who bought Starc?" often arrives as season=2027
        return (f"PLAYER: {player_name}. No data for {season}: the IPL data covers {first} to {last} only, "
                f"so there is no record for that season.\n"
                + auction_status(con, player_id))
    batting = _season_rows(con, "batting_season", player_id, season)
    bowling = _season_rows(con, "bowling_season", player_id, season)

    header = f"PLAYER: {player_name} | " + (f"SEASON: {season}" if season else "ALL SEASONS")
    parts = [header + note,
             # Labels stop the model reading a season total as something else ('284' as a highest score)
             "NOTE: one row per SEASON (season totals). There is no match-by-match data, so no highest "
             "score, best figures or single-match numbers.",
             auction_status(con, player_id)]
    parts.append("BATTING\n" + batting.to_string(index=False) if not batting.empty
                 else "BATTING: no batting recorded for this filter.")
    parts.append("BOWLING\n" + bowling.to_string(index=False) if not bowling.empty
                 else "BOWLING: no bowling recorded for this filter.")
    return "\n\n".join(parts)


# ---------- the description the model reads ----------
# The model decides WHETHER to call a tool and WHAT to pass purely from this text,
# so the descriptions are prompt engineering, not documentation.
GET_PLAYER_STATS = {
    "type": "function",
    "function": {
        "name": "get_player_stats",
        "description": (
            "Returns season-by-season IPL batting and bowling stats for one player: "
            "runs, balls faced, strike rate, average, fours, sixes, powerplay balls per boundary, "
            "wickets, economy, and middle/death-over wickets and economy. "
            "Use it for any question about a player's IPL numbers or whether they played in a season. "
            "It has no match-level data (no highest score, no single-match figures) "
            "and nothing about teams, titles, venues, prices or personal details."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "Player name as the user said it. Partial names like 'Dhoni' or 'Kohli' are fine."
                        "Some players names are abbreviated like if the user asks for Virat Kohli stats then it is similar to V Kohli"
                    ),
                },
                "season": {
                    "type": "integer",
                    "description": (
                        "IPL season year, e.g. 2016. Leave it out when the user doesn't name a year; "
                        "the tool then returns every season the player has played."
                    ),
                },
            },
            "required": ["name"],
        },
    },
}

from auction_room.team_needs import GET_TEAM_NEEDS, get_team_needs
from auction_room.scout import GET_SCOUT_REPORT, get_scout_report
from auction_room.news import SEARCH_NEWS, search_news_tool
from auction_room.auction import GET_AUCTION_STATE, get_auction_state
from auction_room.plan import GET_AUCTION_PLAN, get_auction_plan
from auction_room.compare import COMPARE_PLAYERS, compare_players
from auction_room.targets import SUGGEST_TARGETS, suggest_targets

TOOLS = [GET_PLAYER_STATS, GET_TEAM_NEEDS, GET_SCOUT_REPORT, SEARCH_NEWS, GET_AUCTION_STATE, GET_AUCTION_PLAN, COMPARE_PLAYERS]
# suggest_targets stays in REGISTRY but is NOT offered to the model: an 8th tool cost 2 eval cases
# (Dec 8). The Live tab calls it directly, and the "explain" button passes its output in the question.                        # what the model is shown
REGISTRY = {
                "get_player_stats": get_player_stats,
                "get_team_needs": get_team_needs,
                "get_scout_report": get_scout_report,
                "search_news": search_news_tool,
                "get_auction_state": get_auction_state,
                "get_auction_plan": get_auction_plan,
                "compare_players": compare_players,
                "suggest_targets": suggest_targets,
            }  # name -> the function your code runs