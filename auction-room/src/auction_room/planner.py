"""Planning agent (Agentic AI, Module 5): plan first, then execute.

Your agent_cli.py decides ONE step at a time: call a tool, look at the result, decide again
(the "ReAct" style). A planner instead writes the WHOLE plan up front as JSON, shows it to you,
and then your code runs the steps in order. Trade-offs:
  + you can read and approve the plan before anything runs (good for big, multi-step goals)
  + fewer model calls: one to plan, one to write the answer
  - it can't change course halfway if a result surprises it

Run:  uv run python -m auction_room.planner "Build CSK's ideal auction strategy"
"""
import sys
import time
from pathlib import Path
from typing import Any, Literal

import duckdb
from pydantic import BaseModel, Field, ValidationError

from auction_room.llm import chat
from auction_room.tools import REGISTRY, TOOLS, _find

DB = Path(__file__).resolve().parents[2] / "data" / "auction_room.duckdb"
MAX_STEPS = 6

ToolName = Literal[tuple(REGISTRY)]          # the planner may only use tools that really exist


class Step(BaseModel):
    tool: ToolName
    args: dict[str, Any] = Field(description="arguments for the tool, e.g. {\"team\": \"CSK\"}")
    why: str = Field(description="one short sentence: what this step finds out")


class Plan(BaseModel):
    steps: list[Step] = Field(min_length=1, max_length=MAX_STEPS)


def tool_menu() -> str:
    """The tools, described for the planner: name, arguments, what it does."""
    lines = []
    for t in TOOLS:
        f = t["function"]
        args = ", ".join(f"{n}: one of {'/'.join(p['enum'])}" if "enum" in p else f"{n} ({p['type']})"
                    for n, p in f["parameters"]["properties"].items())
        lines.append(f"- {f['name']}({args}): {f['description']}")
    return "\n".join(lines)


PLANNER_PROMPT = """You plan research for an IPL 2027 auction analyst. Today is {today}.
The auction is on 16 December 2026 in Goa.

Write a short plan of tool calls (at most {max_steps}) that gathers everything needed for the goal.
Use only these tools, with exactly the argument names shown:

{menu}

Order the steps so each one is useful. Don't call the same tool with the same arguments twice.

Your memory of squads is out of date: squads changed at the 15 November 2026 retentions,
and some players have retired. Don't name any player unless the user named them in the goal.
To learn about a team's current squad and needs, use get_team_needs.
Only include steps whose arguments you know now. Never use placeholders like "player name".
If choosing players depends on earlier results, stop there: the final answer will use those results.
Reply with JSON matching the schema."""


ANSWER_PROMPT = """You are an IPL 2027 auction analyst. Today is {today}.
Answer the user's goal using ONLY the tool results below. Quote numbers exactly as they appear.
If a result is an error or doesn't cover something, say so instead of guessing.
Keep it to a short, structured answer a team analyst could act on.
Players listed under CURRENT SQUAD already belong to the team: never suggest buying them.
There is no list of auction players yet (the official list comes out around 14 December),
so describe targets by role, overseas or domestic, and budget, without naming players.
"""

def plan_problems(con, plan: Plan, goal: str) -> list[str]:
    """Check each step's arguments against the tool's schema before anything runs."""
    specs = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
    problems = []
    seen = set() 
    for i, s in enumerate(plan.steps, start=1):
        key = (s.tool, str(sorted(s.args.items())))
        if key in seen:
            problems.append(f"Step {i}: repeats an earlier step ({s.tool} with the same arguments). Remove it.")
        seen.add(key)
        props = specs[s.tool]["properties"]
        for arg, value in s.args.items():
            if arg not in props:
                problems.append(f"Step {i}: {s.tool} has no argument '{arg}'; its arguments are {', '.join(props)}.")
            elif "enum" in props[arg] and value not in props[arg]["enum"]:
                problems.append(f"Step {i}: '{value}' is not a valid {arg}; use one of {', '.join(props[arg]['enum'])}.")
        for req in specs[s.tool].get("required", []):
            if req not in s.args:
                problems.append(f"Step {i}: {s.tool} needs the argument '{req}'.")
        if "name" in s.args:
            name = str(s.args["name"])
            # a) the player must be one the USER asked about (stops names from the model's old memory)
            in_goal = any(len(w) > 2 and w.lower() in goal.lower() for w in name.split())
            if not in_goal:
                problems.append(f"Step {i}: '{name}' is not in the goal. Remove player steps the user "
                                f"didn't ask for; the final answer will work from the team's results.")
            # b) and a real IPL player (stops placeholders like 'Player name (based on needs)')
            elif not _find(con, name):
                problems.append(f"Step {i}: no IPL player matches '{name}'.")
    return problems


def make_plan(con, goal: str) -> Plan:
    today = time.strftime("%d %B %Y")
    messages = [
        {"role": "system", "content": PLANNER_PROMPT.format(today=today, max_steps=MAX_STEPS, menu=tool_menu())},
        {"role": "user", "content": goal},
    ]
    for attempt in range(3):
        raw = chat(messages, schema=Plan.model_json_schema()).message.content
        try:
            plan = Plan.model_validate_json(raw)
            problems = plan_problems(con, plan, goal)
            if not problems:
                return plan
            print(f"  (plan rejected: {' '.join(problems)})")
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": "Fix these problems: " + " ".join(problems)
                                                     + " Return the corrected plan as JSON."}]
        except ValidationError as e:
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"That plan is invalid: {e}. Return a corrected plan as JSON."}]
    raise RuntimeError("Could not make a valid plan.")


def run_plan(con, plan: Plan) -> list[dict]:
    """Execute every step in order. A failing step must not stop the others."""
    results = []
    for i, step in enumerate(plan.steps, start=1):
        start = time.time()
        fn = REGISTRY.get(step.tool)          # whichever tool this step names
        try:
            result = fn(con, **step.args)
        except Exception as e:
            result = f"Error in {step.tool}: {e}"

        print(f"  [step {i}] {step.tool}({step.args}) | {time.time() - start:.1f}s")
        results.append({"step": i, "tool": step.tool, "args": step.args, "result": result})

    return results


def write_answer(goal: str, results: list[dict]) -> str:
    # one block per step, so the model sees which tool each result came from
    blocks = "\n\n".join(
        f"Step {r['step']} - {r['tool']}({r['args']}):\n{r['result']}"
        for r in results
    )
    messages = [
        {"role": "system", "content": ANSWER_PROMPT.format(today=time.strftime("%d %B %Y"))},
        {"role": "user", "content": f"Goal: {goal}\n\nTool results:\n\n{blocks}"},
    ]
    return chat(messages).message.content


def main():
    goal = " ".join(sys.argv[1:]) or input("Goal › ").strip()
    con = duckdb.connect(str(DB), read_only=True)

    plan = make_plan(con, goal)
    print("\nPLAN")
    for i, s in enumerate(plan.steps, start=1):
        print(f"  {i}. {s.tool}({s.args}) - {s.why}")

    # A human checkpoint: nothing runs until you approve the plan.
    if input("\nRun this plan? [y/n] › ").strip().lower() != "y":
        print("Cancelled.")
        return

    results = run_plan(con, plan)
    print("\nANSWER\n" + write_answer(goal, results))


if __name__ == "__main__":
    main()