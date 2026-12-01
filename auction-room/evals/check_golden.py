"""Check the golden set itself, before using it to test the agent.

A wrong expected answer is worse than no test: the agent would 'fail' for being right.
So for every case this script:
  - checks the fields are there and make sense
  - runs its SQL against your database and shows the value it expects
  - flags SQL that errors, returns no row, or returns NULL

Run:  uv run python evals/check_golden.py
"""
from collections import Counter
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "evals" / "golden.yaml"
DB = ROOT / "data" / "auction_room.duckdb"
KNOWN_TOOLS = {"get_player_stats", "get_team_needs", "get_scout_report", "search_news",
               "get_auction_state", "get_auction_plan", "compare_players"}


def main():
    cases = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    con = duckdb.connect(str(DB), read_only=True)
    problems, ids = [], Counter(c.get("id") for c in cases)

    for c in cases:
        cid, exp = c.get("id", "?"), c.get("expect") or {}
        if ids[cid] > 1:
            problems.append(f"{cid}: duplicate id")
        if not c.get("question"):
            problems.append(f"{cid}: no question")
        if not exp:
            problems.append(f"{cid}: no expect block, so nothing can be checked")
        for t in exp.get("tools", []):
            if t not in KNOWN_TOOLS:
                problems.append(f"{cid}: unknown tool '{t}'")

        shown = ""
        num = exp.get("number")
        if num and "sql" in num:
            try:
                row = con.execute(num["sql"]).fetchone()
                if row is None or row[0] is None:
                    problems.append(f"{cid}: SQL returned no value, check the names and season")
                    shown = "NO VALUE"
                else:
                    shown = f"expects {row[0]}"
            except Exception as e:
                problems.append(f"{cid}: SQL error: {str(e).splitlines()[0]}")
                shown = "SQL ERROR"
        elif num and "value" in num:
            shown = f"expects {num['value']} (fixed)"
        elif exp.get("all_of"):
            shown = "phrases: " + " AND ".join("/".join(map(str, g[:3])) for g in exp["all_of"])
        flag = " *" if c.get("from_failure") else ""
        print(f"{cid:4} {c.get('category', '?'):11} {shown:42} {c.get('question', '')[:60]}{flag}")

    by_cat = Counter(c.get("category") for c in cases)
    print(f"\n{len(cases)} cases: " + ", ".join(f"{k} {v}" for k, v in by_cat.items()))
    print(f"{sum(1 for c in cases if c.get('from_failure'))} come from real failures (marked *)")
    print("\nPROBLEMS:" if problems else "\nNo problems found.")
    for p in problems:
        print("  -", p)


if __name__ == "__main__":
    main()
