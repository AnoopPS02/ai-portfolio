"""Load the official IPL 2027 auction pool (282 players, released 3 Dec) into DuckDB.

Input: data/raw/auction/pool_2027.csv, made from the official PDF (TATA IPL 2027 Auction List,
3 Dec). Needed columns (extra ones are kept in the CSV for the price model, ignored here):
    set_no,player,country,specialism,capped,base_price_lakh,...,ipl_caps,...
  - capped: Capped / Uncapped / Associate
  - base_price_lakh: 200 = Rs 2 cr, 30 = Rs 30 lakh
  - ipl_caps: IPL games played, from the official list. Blank = never played in the IPL.

Linking rule: the official IPL caps decide. A player with no IPL caps gets NO Cricsheet link even
if a name matches (that match is another person, e.g. 'Amit Kumar' -> 'Ashwani Kumar'), and a
player WITH caps must be linked (add him to POOL_MANUAL if the loader can't find him).

Table created (rebuilt on every run, so re-running is safe):
  auction_pool  set_no, player, country, specialism, capped, base_price_cr, overseas, player_id

Also (re)creates the live-auction tables and views, so run this once before the app.

Run:  uv run python load_pool.py
"""
import duckdb
import pandas as pd

from auction_room.auction import setup
from load_auction import MANUAL, resolve

DB = "data/auction_room.duckdb"
POOL_CSV = "data/raw/auction/pool_2027.csv"

# Official expectations from the 3 Dec list: the loader checks the CSV against these.
EXPECTED_PLAYERS, EXPECTED_OVERSEAS = 282, 74
EXPECTED_BY_PRICE = {200: 25, 150: 7, 125: 2, 100: 16, 75: 26, 50: 6, 40: 4, 30: 196}

# Same idea as MANUAL in load_auction.py: list spelling -> exact Cricsheet name.
# Fill it from the CAPPED, NOT LINKED list this script prints.
POOL_MANUAL = {
    "Wanindu Hasaranga": "PWH de Silva",      # Cricsheet uses his full surname
    "Kusal Mendis": "BKG Mendis",             # GT 2025, 1 game
    "Shahrukh Khan": "M Shahrukh Khan",
    "Satyanarayana Raju": "PVSN Raju",
    "Wiaan Mulder": "PWA Mulder",
    "Kuldip Yadav": "K Yadav",                # 3 games, matches his 3 IPL caps
    "Chris Green": "CJ Green",                # KKR 2020 (Cameron Green is "C Green")
    "Dushmantha Chameera": "PVD Chameera",
    "Aman Khan": "Aman Hakim Khan",
}


def main():
    con = duckdb.connect(DB)
    setup(con)                                    # live tables + views (safe to repeat)

    raw = pd.read_csv(POOL_CSV)
    raw.columns = [c.strip().lower() for c in raw.columns]
    raw["player"] = raw["player"].str.strip()
    raw["country"] = raw["country"].str.strip()
    raw["capped"] = raw["capped"].astype(str).str.strip().str.lower().isin(["capped", "true", "yes", "1"])
    raw["overseas"] = raw["country"].str.lower() != "india"
    raw["base_price_cr"] = (raw["base_price_lakh"].astype(float) / 100).round(2)

    raw["ipl_caps"] = pd.to_numeric(raw.get("ipl_caps"), errors="coerce").fillna(0).astype(int)

    MANUAL.update(POOL_MANUAL)                    # resolve() reads MANUAL
    ids, dropped, problems = [], [], {"played IPL, not linked": []}
    for row in raw.itertuples():
        player_id, status = resolve(con, row.player)
        if row.ipl_caps == 0:
            if player_id:                         # a name match for someone who never played: wrong person
                dropped.append(row.player)
            player_id = None
        elif player_id is None:
            problems["played IPL, not linked"].append(f"{row.player} ({row.ipl_caps} IPL caps, {status})")
        ids.append(player_id)
    raw["player_id"] = ids

    raw["bowling_style"] = raw.get("bowling", pd.Series(dtype=str)).fillna("")
    raw["age"] = pd.to_numeric(raw.get("age"), errors="coerce")
    raw["last_team"] = raw.get("team_2026", pd.Series(dtype=str)).fillna("")
    # IPL games in the last season, from the official list (blank = didn't play)
    raw["last_season_games"] = pd.to_numeric(raw.get("ipl_2026_games"), errors="coerce").fillna(0).astype(int)
    raw["state"] = raw.get("state", pd.Series(dtype=str)).fillna("")      # e.g. KCA = Kerala
    pool_df = raw[["set_no", "player", "country", "specialism", "capped", "base_price_cr", "overseas",
                   "player_id", "bowling_style", "age", "ipl_caps", "last_team", "last_season_games", "state"]]
    con.execute("CREATE OR REPLACE TABLE auction_pool AS SELECT * FROM pool_df")

    # ---- checks against the official numbers ----
    n, ovs = len(pool_df), int(pool_df.overseas.sum())
    print(f"Players: {n} (official {EXPECTED_PLAYERS}) | overseas: {ovs} (official {EXPECTED_OVERSEAS})")
    by_price = raw["base_price_lakh"].astype(int).value_counts().to_dict()
    for lakh, want in EXPECTED_BY_PRICE.items():
        got = by_price.get(lakh, 0)
        print(f"  base {lakh:>3} lakh: {got:>3} {'OK' if got == want else f'<- official {want}'}")
    dupes = pool_df[pool_df.player.str.lower().duplicated()].player.tolist()
    if dupes:
        print("DUPLICATE names:", dupes)
    overlap = con.execute("SELECT p.player, r.team FROM auction_pool p "
                          "JOIN retained r ON lower(r.player) = lower(p.player)").fetchall()
    if overlap:
        print("In the pool AND retained (one list is wrong):", overlap)

    linked = int(pool_df.player_id.notna().sum())
    played = int((raw.ipl_caps > 0).sum())
    print(f"\nLinked to Cricsheet: {linked} of the {played} who have played in the IPL "
          f"({n - played} have never played, so nothing to link)")
    print(f"Name matches dropped because the player has no IPL caps: {len(dropped)}"
          + (f" ({', '.join(dropped)})" if dropped else ""))
    for status, names in problems.items():
        print(f"\n{status.upper()} ({len(names)}):")
        for name in names:
            print("  ", name)

    # Eyeball the links: a wrong single match looks 'matched' but points at another player
    con.sql("SELECT a.player AS list_name, p.name AS cricsheet_name, a.country, a.base_price_cr "
            "FROM auction_pool a JOIN players p USING (player_id) "
            "ORDER BY a.base_price_cr DESC, a.player").show(max_rows=120)
    con.close()


if __name__ == "__main__":
    main()