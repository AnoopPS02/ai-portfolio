"""Purse simulator: the live state of every team as players are sold.

Design: an EVENT LOG. Each sale is one row in `auction_sales`; nothing else is ever updated.
A team's purse, squad size and overseas count are always COMPUTED from
  starting purse (purse table) + retained squad (retained table) + sales so far.
So a typo on auction day is fixed by deleting one event (undo), and the numbers are never
out of sync, because there's only one source of truth.

All of this is arithmetic and rules, so it's code. The model only reads the result.

Run the self-test:  uv run python -m auction_room.auction
(it works on an in-memory copy of your tables, so your real database is never touched)
"""
import duckdb

SQUAD_MIN, SQUAD_MAX, OVERSEAS_MAX = 18, 25, 8
MIN_BID_CR = 0.30
TEAMS = ["CSK", "DC", "GT", "KKR", "LSG", "MI", "PBKS", "RCB", "RR", "SRH"]


def setup(con):
    """Create the sales log once. Safe to call every time (IF NOT EXISTS)."""
    con.execute("CREATE SEQUENCE IF NOT EXISTS sale_seq")
    con.execute("""
        CREATE TABLE IF NOT EXISTS auction_sales (
            sale_id   INTEGER DEFAULT nextval('sale_seq') PRIMARY KEY,
            team      VARCHAR NOT NULL,
            player    VARCHAR NOT NULL,
            price_cr  DECIMAL(6, 2) NOT NULL,
            overseas  BOOLEAN NOT NULL,
            sold_at   TIMESTAMP DEFAULT current_timestamp
        )""")


# One row per team: the live numbers. ? = team filter (pass None for all teams).
STATE_SQL = """
WITH retained_counts AS (
    SELECT team,
           COUNT(*) AS retained_n,
           COUNT(*) FILTER (WHERE overseas) AS retained_overseas
    FROM retained
    GROUP BY team
),
sales AS (
    SELECT team,
           COUNT(*) AS players_bought,
           COUNT(*) FILTER (WHERE overseas) AS overseas_bought,
           SUM(price_cr) AS spent
    FROM auction_sales
    GROUP BY team
)
SELECT p.team,
       -- COALESCE: before a team's first sale, the LEFT JOIN gives NULL, and x + NULL = NULL
       p.purse_left_cr - COALESCE(s.spent, 0)               AS purse_left,
       r.retained_n + COALESCE(s.players_bought, 0)         AS squad,
       r.retained_overseas + COALESCE(s.overseas_bought, 0) AS overseas
FROM purse p
JOIN retained_counts r USING (team)
LEFT JOIN sales s USING (team)
WHERE ? IS NULL OR p.team = ?
ORDER BY p.team
"""


def team_state(con, team: str) -> dict:
    row = con.execute(STATE_SQL, [team, team]).df()
    if row.empty:
        raise ValueError(f"Unknown team '{team}'")
    s = row.iloc[0]
    state = {"team": team, "purse_left": round(float(s.purse_left), 2),
             "squad": int(s.squad), "overseas": int(s.overseas)}
    state["slots_left"] = SQUAD_MAX - state["squad"]
    state["overseas_left"] = OVERSEAS_MAX - state["overseas"]
    # The most a team can bid right now. Every team must finish with at least SQUAD_MIN
    # players, so after this purchase it must still afford MIN_BID_CR for each one it still needs.
    still_needed_after = max(SQUAD_MIN - (state["squad"] + 1), 0)
    state["max_bid"] = round(max(state["purse_left"] - still_needed_after * MIN_BID_CR, 0), 2)
    return state


def record_sale(con, team: str, player: str, price_cr: float, overseas: bool) -> str:
    """Validate, then log the sale. Returns a message; never writes an invalid sale."""
    team = team.upper().strip()
    if team not in TEAMS:
        return f"REJECTED: unknown team '{team}'."
    s = team_state(con, team)
    # Every rule returns early, so the INSERT below only runs when all of them pass.
    if price_cr < MIN_BID_CR:
        return f"REJECTED: Rs {price_cr:.2f} cr is below the minimum bid of Rs {MIN_BID_CR} cr."
    if price_cr > s["max_bid"]:
        return (f"REJECTED: {team} can bid at most Rs {s['max_bid']:.2f} cr "
                f"(purse Rs {s['purse_left']:.2f} cr, and it must keep Rs {MIN_BID_CR} cr "
                f"for each player still needed to reach {SQUAD_MIN}).")
    if s["slots_left"] <= 0:
        return f"REJECTED: {team}'s squad is full ({s['squad']}/{SQUAD_MAX})."
    if overseas and s["overseas_left"] <= 0:
        return f"REJECTED: {team} has no overseas slots left ({s['overseas']}/{OVERSEAS_MAX})."
    already = con.execute("SELECT team FROM auction_sales WHERE lower(player) = lower(?)",
                          [player.strip()]).fetchone()
    if already:
        return f"REJECTED: {player} was already sold to {already[0]}."
    con.execute("INSERT INTO auction_sales (team, player, price_cr, overseas) VALUES (?, ?, ?, ?)",
                [team, player.strip(), price_cr, overseas])
    after = team_state(con, team)
    return (f"SOLD: {player} to {team} for Rs {price_cr:.2f} cr. {team} now: purse Rs {after['purse_left']:.2f} cr, "
            f"squad {after['squad']}/{SQUAD_MAX}, overseas {after['overseas']}/{OVERSEAS_MAX}.")


def undo_last(con) -> str:
    last = con.execute("SELECT sale_id, team, player, price_cr FROM auction_sales "
                       "ORDER BY sale_id DESC LIMIT 1").fetchone()
    if not last:
        return "Nothing to undo."
    con.execute("DELETE FROM auction_sales WHERE sale_id = ?", [last[0]])
    return f"UNDONE: {last[2]} to {last[1]} for Rs {float(last[3]):.2f} cr."


# ---------- read-only tool for the agent ----------

def get_auction_state(con, team: str) -> str:
    team = team.upper().strip()
    if team not in TEAMS:
        return f"Unknown team '{team}'. Use one of: {', '.join(TEAMS)}."
    s = team_state(con, team)
    bought = con.execute("SELECT player, price_cr, overseas FROM auction_sales WHERE team = ? "
                         "ORDER BY sale_id", [team]).fetchall()
    lines = [f"{p} (Rs {float(c):.2f} cr{', overseas' if o else ''})" for p, c, o in bought]
    return (f"LIVE AUCTION STATE for {team}: purse left Rs {s['purse_left']:.2f} cr | "
            f"squad {s['squad']}/{SQUAD_MAX} (slots left {s['slots_left']}) | "
            f"overseas {s['overseas']}/{OVERSEAS_MAX} (left {s['overseas_left']}) | "
            f"max possible bid now Rs {s['max_bid']:.2f} cr (keeps Rs {MIN_BID_CR} cr for each player "
            f"still needed to reach {SQUAD_MIN})\n"
            f"Bought at this auction: {'; '.join(lines) or 'nobody yet'}")


GET_AUCTION_STATE = {
    "type": "function",
    "function": {
        "name": "get_auction_state",
        "description": (
            "Returns one IPL franchise's LIVE auction state, updated after every sale: purse left, "
            "squad size and slots left, overseas count and overseas slots left, the maximum it can bid "
            "right now, and the players it has bought at this auction. "
            "Use it for questions like how much a team can still spend or bid, how many slots it has, "
            "or who it has bought so far. "
            "It does not say which roles a team needs (use get_team_needs) and does not decide strategy."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "team": {
                    "type": "string",
                    "enum": TEAMS,
                    "description": "The team's short code, e.g. 'Chennai' or 'Chennai Super Kings' is CSK.",
                },
            },
            "required": ["team"],
        },
    },
}


if __name__ == "__main__":
    # Self-test on a COPY of the database in memory, so your real file is never touched.
    from pathlib import Path
    db = Path(__file__).resolve().parents[2] / "data" / "auction_room.duckdb"
    con = duckdb.connect()
    con.execute(f"ATTACH '{db}' AS real (READ_ONLY)")
    con.execute("CREATE TABLE purse AS SELECT * FROM real.purse")
    con.execute("CREATE TABLE retained AS SELECT * FROM real.retained")
    setup(con)

    for team, player, price, ovs in [
        ("CSK", "Test Pacer", 6.5, True),        # fine
        ("CSK", "Test Pacer", 2.0, False),       # same player twice
        ("GT", "Big Name", 9.0, False),          # GT only has 8.75 cr
        ("DC", "Cheap Kid", 0.2, False),         # below the minimum bid
        ("RCB", "Overseas One", 1.0, True),      # RCB has 1 overseas slot left...
        ("RCB", "Overseas Two", 1.0, True),      # ...so this must be rejected
    ]:
        print(record_sale(con, team, player, price, ovs))
    print(undo_last(con))
    print(get_auction_state(con, "RCB"))