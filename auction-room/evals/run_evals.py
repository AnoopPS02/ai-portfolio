"""Run the golden set through the agent and score every answer.

Each case gets a FRESH conversation (just the system prompt + the question), so one answer can't
leak into the next. Then four kinds of checks, all deterministic:
  number   the SQL/fixed truth must appear among the numbers in the answer (within tolerance)
  all_of   each group needs at least one phrase, matched as whole words ("2 crore" not in "12 crore")
  none_of  none of these may appear
  tools    these tools must have been called (trajectory)
A case PASSES only if every check passes.

Separately, an LLM-as-judge reads the tool results and the answer and flags claims the tools
didn't support (faithfulness). The judge is a model too, so it's REPORTED, not used for pass/fail.

Run:  uv run python evals/run_evals.py                 all cases, with the judge
      uv run python evals/run_evals.py --no-judge      faster
      uv run python evals/run_evals.py --only s01,n03  just these cases
Results: evals/results/<date_time>.csv, plus what changed since the previous run.
"""
import csv
import io
import re
import sys
import time
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))           # so agent_cli.py (in the project root) can be imported

import duckdb                            # noqa: E402
import yaml                              # noqa: E402
from pydantic import BaseModel           # noqa: E402

from agent_cli import SYSTEM_PROMPT, add_sources, run_turn   # noqa: E402
from auction_room import news            # noqa: E402
from auction_room.auction import setup   # noqa: E402
from auction_room.llm import chat        # noqa: E402

GOLDEN = ROOT / "evals" / "golden.yaml"
RESULTS = ROOT / "evals" / "results"
DB = ROOT / "data" / "auction_room.duckdb"
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


# ---------------------------------------------------------------- the checks
def has_phrase(text: str, phrase: str) -> bool:
    """Whole-word, case-insensitive: 'MI' won't match inside 'minimum', '2 crore' not inside '12 crore'."""
    return re.search(r"(?<!\w)" + re.escape(str(phrase)) + r"(?!\w)", text, re.IGNORECASE) is not None


def numbers_in(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in NUMBER.findall(text) if n.replace(",", "").strip("-")]


def truth_value(con, spec: dict):
    if "value" in spec:
        return float(spec["value"])
    row = con.execute(spec["sql"]).fetchone()
    return None if row is None or row[0] is None else float(row[0])


def score(con, case: dict, answer: str, tools_called: list[str]) -> list[str]:
    """Return the list of failed checks (empty = pass)."""
    exp, failed = case.get("expect") or {}, []
    if "number" in exp:
        truth, tol = truth_value(con, exp["number"]), float(exp["number"].get("tolerance", 0))
        if truth is None:
            failed.append("number: the truth SQL returned nothing")
        elif not any(abs(n - truth) <= tol + 1e-9 for n in numbers_in(answer)):
            failed.append(f"number: expected {truth:g}")
    for group in exp.get("all_of", []):
        if not any(has_phrase(answer, p) for p in group):
            failed.append(f"missing one of {group[:4]}")
    for p in exp.get("none_of", []):
        if has_phrase(answer, p):
            failed.append(f"must not say '{p}'")
    for t in exp.get("tools", []):
        if t not in tools_called:
            failed.append(f"didn't call {t}")
    return failed


# ---------------------------------------------------------------- the judge
class Verdict(BaseModel):
    unsupported_claims: list[str]
    faithful: bool


JUDGE_PROMPT = """You check an AI analyst's answer against the tool results it was given.
List every claim in the ANSWER that the TOOL RESULTS do not support: numbers, names, teams,
dates, reasons. Wording differences are fine; facts that aren't in the tool results are not.
If the answer correctly says it doesn't know or can't answer, that is faithful.
faithful = true only if unsupported_claims is empty. Reply with JSON only."""


def judge(answer: str, tool_results: list[str]) -> Verdict:
    evidence = "\n\n---\n\n".join(tool_results) or "(no tools were called)"
    msgs = [{"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"TOOL RESULTS:\n{evidence}\n\nANSWER:\n{answer}"}]
    raw = chat(msgs, schema=Verdict.model_json_schema(), temperature=0).message.content
    return Verdict.model_validate_json(raw)


# ---------------------------------------------------------------- running one case
def role_of(m):
    return m["role"] if isinstance(m, dict) else m.role


def run_case(con, question: str):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    news.LAST_RESULTS.clear()
    start = time.time()
    with redirect_stdout(io.StringIO()):                      # keep the eval output readable
        try:
            answer = add_sources(run_turn(con, messages))
        except Exception as e:                                # a crash is a failed case, not a stopped run
            answer = f"CRASH: {e}"
    seconds = time.time() - start

    tools, results = [], []
    for m in messages:
        calls = (m.get("tool_calls") if isinstance(m, dict) else getattr(m, "tool_calls", None)) or []
        tools += [c.function.name for c in calls if hasattr(c, "function")]
        if role_of(m) == "tool":
            results.append(m["content"] if isinstance(m, dict) else m.content)
    return answer, tools, results, seconds


# ---------------------------------------------------------------- main
def previous_run():
    runs = sorted(RESULTS.glob("*.csv"))
    if not runs:
        return {}
    with runs[-1].open(encoding="utf-8") as f:
        return {r["id"]: r["passed"] == "True" for r in csv.DictReader(f)}


def main():
    args = sys.argv[1:]
    use_judge = "--no-judge" not in args
    only = set(args[args.index("--only") + 1].split(",")) if "--only" in args else None

    cases = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    if only:
        cases = [c for c in cases if c["id"] in only]
    with duckdb.connect(str(DB)) as rw:      # views up to date with the code, even if the app hasn't run since an update
        setup(rw)
    con = duckdb.connect(str(DB), read_only=True)
    before = previous_run()

    rows = []
    for i, c in enumerate(cases, start=1):
        answer, tools, results, secs = run_case(con, c["question"])
        failed = score(con, c, answer, tools)
        verdict = None
        if use_judge and not answer.startswith("CRASH"):
            try:
                verdict = judge(answer, results)
            except Exception as e:
                verdict = Verdict(unsupported_claims=[f"judge error: {e}"], faithful=False)
        mark = "PASS" if not failed else "FAIL"
        print(f"[{i:2}/{len(cases)}] {c['id']:4} {mark}  {secs:5.1f}s  {'; '.join(failed)}")
        rows.append({
            "id": c["id"], "category": c.get("category", ""), "passed": not failed,
            "failed_checks": " | ".join(failed), "tools_called": ",".join(tools),
            "seconds": round(secs, 1),
            "faithful": "" if verdict is None else verdict.faithful,
            "unsupported": "" if verdict is None else " | ".join(verdict.unsupported_claims),
            "question": c["question"], "answer": answer,
        })

    # ---- summary
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{time.strftime('%Y-%m-%d_%H%M%S')}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    total = sum(r["passed"] for r in rows)
    print(f"\nPASSED {total}/{len(rows)} ({100 * total / len(rows):.0f}%)")
    by_cat = defaultdict(lambda: [0, 0])
    for r in rows:
        by_cat[r["category"]][0] += r["passed"]
        by_cat[r["category"]][1] += 1
    for cat, (p, n) in by_cat.items():
        print(f"  {cat:12} {p}/{n}")
    if use_judge:
        judged = [r for r in rows if r["faithful"] != ""]
        print(f"Judge: {sum(r['faithful'] is True for r in judged)}/{len(judged)} answers fully supported by their tool results")
    print(f"Average {sum(r['seconds'] for r in rows) / len(rows):.1f}s per question")

    if before:
        fixed = [r["id"] for r in rows if r["passed"] and before.get(r["id"]) is False]
        broke = [r["id"] for r in rows if not r["passed"] and before.get(r["id"]) is True]
        print(f"Since last run: newly passing {fixed or 'none'}, newly failing {broke or 'none'}")
    print(f"Details: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()