"""Purse simulator + live auction mode: the live state of every team as players are sold.

Design: an EVENT LOG. Each sale is one row in `auction_sales`, each "unsold" one row in
`auction_unsold`; nothing else is ever updated. A team's purse, squad and overseas count are
always COMPUTED from
  starting purse (purse table) + retained squad (retained table) + sales so far.
So a typo on auction day is fixed by deleting one event (undo), and the numbers are never
out of sync, because there's only one source of truth.

Both event tables draw their ids from ONE sequence, so "the last thing that happened" is
simply the highest id across them. That's what undo removes.

Views built on top (so every other module sees the live squad without knowing about sales):
  current_squad      retained players + players bought at the auction, one row each
  auction_available  pool players not sold yet (unsold ones stay: they can come back later)

All of this is arithmetic and rules, so it's code. The model only reads the result.

Create the live tables + views once:  uv run python -m auction_room.auction --setup
Run the self-test:  uv run python -m auction_room.auction
(it works on an in-memory copy of your tables, so your real database is never touched)
Wipe a rehearsal:   uv run python -m auction_room.auction --reset
"""
import sys
from pathlib import Path

import duckdb

SQUAD_MIN, SQUAD_MAX, OVERSEAS_MAX = 18, 25, 8
MIN_BID_CR = 0.30
RETAINED_STYLES_CSV = "data/raw/auction/retained_styles_2027.csv"   # specialism + batting/bowling style
TEAMS = ["CSK", "DC", "GT", "KKR", "LSG", "MI", "PBKS", "RCB", "RR", "SRH"]


def setup(con):
    """Create the event log, the pool table and the views. Safe to call every time."""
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
    con.execute("""
        CREATE TABLE IF NOT EXISTS auction_unsold (
            event_id  INTEGER DEFAULT nextval('sale_seq') PRIMARY KEY,   -- same sequence as sales
            player    VARCHAR NOT NULL,
            unsold_at TIMESTAMP DEFAULT current_timestamp
        )""")
    # Filled by load_pool.py from the official list. Created empty here so the views below
    # always have something to point at, even before the pool is loaded.
    con.execute("""
        CREATE TABLE IF NOT EXISTS auction_pool (
            set_no        INTEGER,
            player        VARCHAR,
            country       VARCHAR,
            specialism    VARCHAR,
            capped        BOOLEAN,
            base_price_cr DECIMAL(5, 2),
            overseas      BOOLEAN,
            player_id     VARCHAR,
            bowling_style VARCHAR,
            age           DOUBLE,
            ipl_caps      INTEGER,
            last_team     VARCHAR,
            last_season_games INTEGER,
            state         VARCHAR
        )""")
    # Styles of the retained players (the auction pool has its own, from the official list).
    # Read from the CSV on every start, so an edit to the CSV only needs an app restart.
    con.execute("""
        CREATE TABLE IF NOT EXISTS retained_styles (
            team VARCHAR, player VARCHAR, specialism VARCHAR, batting VARCHAR, bowling VARCHAR, source VARCHAR
        )""")
    if Path(RETAINED_STYLES_CSV).exists():
        con.execute(f"""
            CREATE OR REPLACE TABLE retained_styles AS
            SELECT * FROM read_csv('{RETAINED_STYLES_CSV}', header = true, all_varchar = true)""")
    con.execute("""
        CREATE OR REPLACE VIEW current_squad AS
        SELECT r.team, r.player, r.overseas, r.player_id, 'retained' AS acquired, NULL::DECIMAL(6, 2) AS price_cr,
               COALESCE(st.specialism, '') AS specialism, COALESCE(st.bowling, '') AS bowling_style
        FROM retained r
        LEFT JOIN retained_styles st ON st.team = r.team AND lower(st.player) = lower(r.player)
        UNION ALL
        SELECT s.team, s.player, s.overseas, p.player_id, 'bought', s.price_cr,
               COALESCE(p.specialism, ''), COALESCE(p.bowling_style, '')
        FROM auction_sales s
        LEFT JOIN auction_pool p ON lower(p.player) = lower(s.player)
        """)
    con.execute("""
        CREATE OR REPLACE VIEW auction_available AS
        SELECT p.*,
               lower(p.player) IN (SELECT lower(player) FROM auction_unsold) AS went_unsold
        FROM auction_pool p
        WHERE lower(p.player) NOT IN (SELECT lower(player) FROM auction_sales)
        """)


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


def _with_limits(team: str, purse_left: float, squad: int, overseas: int) -> dict:
    state = {"team": team, "purse_left": round(float(purse_left), 2),
             "squad": int(squad), "overseas": int(overseas)}
    state["slots_left"] = SQUAD_MAX - state["squad"]
    state["overseas_left"] = OVERSEAS_MAX - state["overseas"]
    # The most a team can bid right now. Every team must finish with at least SQUAD_MIN
    # players, so after this purchase it must still afford MIN_BID_CR for each one it still needs.
    still_needed_after = max(SQUAD_MIN - (state["squad"] + 1), 0)
    state["max_bid"] = round(max(state["purse_left"] - still_needed_after * MIN_BID_CR, 0), 2)
    if state["slots_left"] <= 0:
        state["max_bid"] = 0.0
    return state


def team_state(con, team: str) -> dict:
    row = con.execute(STATE_SQL, [team, team]).df()
    if row.empty:
        raise ValueError(f"Unknown team '{team}'")
    s = row.iloc[0]
    return _with_limits(team, s.purse_left, s.squad, s.overseas)


def all_states(con) -> list[dict]:
    """Every team in one query: the Live board."""
    df = con.execute(STATE_SQL, [None, None]).df()
    return [_with_limits(r.team, r.purse_left, r.squad, r.overseas) for r in df.itertuples()]


def pool_entry(con, player: str):
    """(player, overseas, base_price_cr) from the official pool, or None if not in it."""
    row = con.execute("SELECT player, overseas, base_price_cr FROM auction_pool "
                      "WHERE lower(player) = lower(?)", [player.strip()]).fetchone()
    return (row[0], bool(row[1]), float(row[2])) if row else None


def pool_loaded(con) -> bool:
    return con.execute("SELECT COUNT(*) FROM auction_pool").fetchone()[0] > 0


def record_sale(con, team: str, player: str, price_cr: float, overseas: bool | None = None) -> str:
    """Validate, then log the sale. Returns a message; never writes an invalid sale.

    With the pool loaded, the player must be in it, and his overseas flag and base price
    come from the official list (overseas=None), so a mis-click can't change them.
    """
    team = team.upper().strip()
    if team not in TEAMS:
        return f"REJECTED: unknown team '{team}'."
    price_cr = round(float(price_cr), 2)

    base = MIN_BID_CR
    if pool_loaded(con):
        entry = pool_entry(con, player)
        if not entry:
            return f"REJECTED: '{player}' is not in the auction pool. Check the spelling."
        player, overseas, base = entry
    elif overseas is None:
        return "REJECTED: no auction pool loaded, so say whether the player is overseas."

    s = team_state(con, team)
    # Every rule returns early, so the INSERT below only runs when all of them pass.
    if price_cr < base:
        return f"REJECTED: Rs {price_cr:.2f} cr is below {player}'s base price of Rs {base:.2f} cr."
    if s["slots_left"] <= 0:
        return f"REJECTED: {team}'s squad is full ({s['squad']}/{SQUAD_MAX})."
    if price_cr > s["max_bid"]:
        return (f"REJECTED: {team} can bid at most Rs {s['max_bid']:.2f} cr "
                f"(purse Rs {s['purse_left']:.2f} cr, and it must keep Rs {MIN_BID_CR} cr "
                f"for each player still needed to reach {SQUAD_MIN}).")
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


def record_unsold(con, player: str) -> str:
    """Log that a player went unsold. He stays available: unsold players can return in later rounds."""
    if pool_loaded(con):
        entry = pool_entry(con, player)
        if not entry:
            return f"REJECTED: '{player}' is not in the auction pool. Check the spelling."
        player = entry[0]
    sold = con.execute("SELECT team FROM auction_sales WHERE lower(player) = lower(?)",
                       [player.strip()]).fetchone()
    if sold:
        return f"REJECTED: {player} was already sold to {sold[0]}."
    con.execute("INSERT INTO auction_unsold (player) VALUES (?)", [player.strip()])
    return f"UNSOLD: {player}."


def undo_last(con) -> str:
    """Remove the most recent event, sale or unsold (one shared id sequence)."""
    last = con.execute("""
        SELECT id, kind, team, player, price_cr FROM (
            SELECT sale_id AS id, 'sale' AS kind, team, player, price_cr FROM auction_sales
            UNION ALL
            SELECT event_id, 'unsold', NULL, player, NULL FROM auction_unsold
        ) ORDER BY id DESC LIMIT 1""").fetchone()
    if not last:
        return "Nothing to undo."
    event_id, kind, team, player, price = last
    if kind == "sale":
        con.execute("DELETE FROM auction_sales WHERE sale_id = ?", [event_id])
        return f"UNDONE: {player} to {team} for Rs {float(price):.2f} cr."
    con.execute("DELETE FROM auction_unsold WHERE event_id = ?", [event_id])
    return f"UNDONE: {player} unsold."


def recent_events(con, n: int = 10):
    """The last n events, newest first, as a DataFrame for the Live board."""
    return con.execute("""
        SELECT id AS "#", strftime(event_at, '%H:%M:%S') AS "time", player, result, team, price_cr AS "price (cr)" FROM (
            SELECT sale_id AS id, sold_at AS event_at, player, 'sold' AS result, team, price_cr FROM auction_sales
            UNION ALL
            SELECT event_id, unsold_at, player, 'unsold', NULL, NULL FROM auction_unsold
        ) ORDER BY id DESC LIMIT ?""", [n]).df()


def reset_auction(con) -> str:
    """Delete every sale and unsold event. For rehearsals only."""
    n = con.execute("SELECT (SELECT COUNT(*) FROM auction_sales) + (SELECT COUNT(*) FROM auction_unsold)").fetchone()[0]
    con.execute("DELETE FROM auction_sales")
    con.execute("DELETE FROM auction_unsold")
    return f"Reset: removed {n} events."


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
    from pathlib import Path
    db = Path(__file__).resolve().parents[2] / "data" / "auction_room.duckdb"

    if sys.argv[1:] == ["--setup"]:              # create the live tables + views in the real file
        con = duckdb.connect(str(db))
        setup(con)
        print("Live auction tables and views are ready.")
        sys.exit()

    if sys.argv[1:] == ["--reset"]:
        con = duckdb.connect(str(db))
        setup(con)
        if input("Delete ALL sales and unsold events? Type yes: ").strip().lower() == "yes":
            print(reset_auction(con))
        sys.exit()

    # Self-test on a COPY of the database in memory, so your real file is never touched.
    con = duckdb.connect()
    con.execute(f"ATTACH '{db}' AS real (READ_ONLY)")
    for t in ("purse", "retained", "players"):
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM real.{t}")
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
    print(record_unsold(con, "Slow Spinner"))
    print(undo_last(con))                        # undoes the unsold, not the last sale
    print(undo_last(con))                        # now the RCB sale
    print(get_auction_state(con, "RCB"))
    print(con.sql("SELECT team, acquired, COUNT(*) FROM current_squad WHERE team IN ('CSK','RCB') GROUP BY ALL ORDER BY ALL"))