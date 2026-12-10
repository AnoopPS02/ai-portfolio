"""Auction plan with reflection: draft -> critique -> revise.

The critique uses EXTERNAL feedback (Module 2): the purse, open slots, overseas slots and
role gaps are facts in your database, so code checks them exactly. The model only has to
fix what the checks find.

Until the official auction list arrives (Dec 14), a plan is a list of SLOTS to fill
(role, overseas or not, budget), not player names. Names now would be guesses.

Run:  uv run python -m auction_room.plan CSK        (one team, shows every round)
      uv run python -m auction_room.plan --all      (all 10 teams: does reflection help?)
"""
import sys
from typing import Literal

import duckdb
from pydantic import BaseModel, Field, ValidationError

from auction_room.auction import team_state
from auction_room.llm import chat
from auction_room.team_needs import (OVERSEAS_MAX, RECENT_FROM, SQUAD_MAX, SQUAD_SQL,
                                     TARGETS, TEAMS, roles_of)

DB = "data/auction_room.duckdb"
MAX_ROUNDS = 3
MIN_BID_CR = 0.30            # lowest base price in the IPL auction (30 lakh)

Role = Literal["powerplay batter", "finisher", "death bowler", "frontline bowler",
               "wicketkeeper", "spinner", "allrounder", "backup"]


class Slot(BaseModel):
    role: Role
    overseas: bool = Field(description="true if this slot is for an overseas player")
    budget_cr: float = Field(description="most the team should pay for this slot, in crore")
    why: str = Field(description="one short sentence: which gap this fills")


class AuctionPlan(BaseModel):
    team: str
    slots: list[Slot] = Field(description="the players to buy, most important first")
    summary: str = Field(description="2 short sentences on the strategy")


def team_facts(con, team: str) -> dict:
    """The numbers the critic checks against. Same data and rules as get_team_needs."""
    squad = con.execute(SQUAD_SQL, [RECENT_FROM, team]).df()   # live squad: retained + bought
    purse = team_state(con, team)["purse_left"]                  # live purse: minus auction spend
    counts = {role: 0 for role in TARGETS}
    for p in squad.itertuples():
        for r in roles_of(p):
            counts[r] += 1
    overseas = int(squad["overseas"].sum())
    return {
        "team": team,
        "purse_cr": float(purse),
        "slots_left": SQUAD_MAX - len(squad),
        "overseas_left": OVERSEAS_MAX - overseas,
        "gaps": {role: want - counts[role] for role, want in TARGETS.items() if counts[role] < want},
    }


def check_plan(plan: AuctionPlan, facts: dict) -> list[str]:
    """The critic. Return one sentence per problem; an empty list means the plan passes."""
    problems = []
    # TODO 1: the checks. Each failing check appends a sentence the MODEL can act on
    #         (say what's wrong AND the limit, e.g. "Budgets add up to 31.5 cr but the purse is 28.05 cr.")
    #   a. total of all budget_cr must not exceed facts["purse_cr"]
    #   b. number of slots must not exceed facts["slots_left"]
    #   c. number of overseas slots must not exceed facts["overseas_left"]
    #   d. every budget_cr must be at least MIN_BID_CR
    #   e. every role gap must be covered: for each role, needed in facts["gaps"],
    #      the plan needs at least `needed` slots with that role
    #   f. plan.team must equal facts["team"]
    total = sum(s.budget_cr for s in plan.slots)
    min_spend = round(0.7 * facts["purse_cr"], 2)
    if total < min_spend:
        problems.append(f"Budgets add up to only {total:.2f} cr of the {facts['purse_cr']:.2f} cr purse. "
                        f"Budgets are maximum bids: allocate at least {min_spend:.2f} cr, "
                        f"most of it to the role-gap slots.")

    if len(plan.slots) > facts["slots_left"]:
        problems.append(f"Plan has {len(plan.slots)} slots but only {facts["slots_left"]} are open.")

    overseas = sum(1 for s in plan.slots if s.overseas)
    if overseas > facts["overseas_left"]:
        problems.append(f"Plan has {overseas} overseas slots but only {facts["overseas_left"]} are open.")

    for s in plan.slots:
        if s.budget_cr < MIN_BID_CR:
            problems.append(f"The {s.role} slot has a budget of {s.budget_cr} cr, "
                            f"below the minimum bid of {MIN_BID_CR} cr.")

    for role, needed in facts["gaps"].items():
        planned = sum(1 for s in plan.slots if s.role == role)
        if planned < needed:
            problems.append(f"Role gap: {facts['team']} needs {needed} {role}(s) "
                            f"but the plan has {planned}.")

    if plan.team != facts["team"]:
        problems.append(f"Plan has a team {plan.team} different from {facts['team']}")
    
    return problems


SYSTEM_PROMPT = """You are an IPL auction strategist for the 2027 mini auction on 16 December 2026.
Plan which SLOTS a team should fill: role, overseas or not, and a maximum budget for each.
- Use only the facts given: purse, open slots, overseas slots and role gaps.
- budgets should add up to at least 70% of the purse.
- Fill the role gaps first; then use leftover slots and purse sensibly.
- Don't name players. Reply with JSON matching the schema."""


def facts_text(facts: dict) -> str:
    gaps = ", ".join(f"{role}: needs {n}" for role, n in facts["gaps"].items()) or "none"
    return (f"Team: {facts['team']}\nPurse left: Rs {facts['purse_cr']:.2f} cr\n"
            f"Open slots: {facts['slots_left']}\nOverseas slots left: {facts['overseas_left']}\n"
            f"Role gaps: {gaps}\nLowest possible bid: Rs {MIN_BID_CR} cr")


def plan_with_reflection(con, team: str, verbose: bool = True):
    """Returns (plan or None, the round it passed in or None)."""
    facts = team_facts(con, team)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Draft the auction plan.\n\n" + facts_text(facts)}]
    schema = AuctionPlan.model_json_schema()

    for rnd in range(1, MAX_ROUNDS + 1):
        raw = chat(messages, schema=schema).message.content
        try:
            plan = AuctionPlan.model_validate_json(raw)
            problems = check_plan(plan, facts)
        except ValidationError as e:
            plan, problems = None, [f"The JSON didn't match the schema: {e}"]

        if verbose:
            print(f"\n--- round {rnd}: {'PASS' if not problems else f'{len(problems)} problem(s)'}")
            for p in problems:
                print("   -", p)

        if not problems:
            return plan, rnd

        # TODO 2: reflection. Add the model's draft (as "assistant") and a critique message
        #         (as "user") that lists the problems and asks for a revised plan as JSON.
        #         Tip: also say "keep what was fine", or small models rewrite the whole plan
        #         and break things that already passed.
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content":
            "The plan has these problems: " + " ".join(problems)
            + " Revise the plan to fix them. Keep the slots that were fine. Reply with JSON only."})

    return None, None

def get_auction_plan(con, team: str) -> str:
    team = team.upper().strip()
    if team not in TEAMS:
        return f"Unknown team '{team}'. Use one of: {', '.join(TEAMS)}."
    plan, rnd = plan_with_reflection(con, team, verbose=False)
    if not plan:
        return f"Could not make a valid auction plan for {team} in {MAX_ROUNDS} rounds."
    total = sum(s.budget_cr for s in plan.slots)
    purse = team_facts(con, team)["purse_cr"]
    return (f"Auction plan for {team} (passed all checks in round {rnd}): "
            f"total allocated Rs {total:.2f} cr of Rs {purse:.2f} cr, unallocated Rs {purse - total:.2f} cr.\n"
            + plan.model_dump_json(indent=1))


GET_AUCTION_PLAN = {
    "type": "function",
    "function": {
        "name": "get_auction_plan",
        "description": ("Returns a checked auction plan for one team: which slots to fill (role, overseas or not, "
                        "maximum budget), within its purse, open slots and overseas cap. Slow: it runs several "
                        "model calls. Use it when the user wants a team's auction plan or strategy."),
        "parameters": {"type": "object",
                       "properties": {"team": {"type": "string", "enum": TEAMS,
                                               "description": "The team's short code, e.g. CSK."}},
                       "required": ["team"]},
    },
}


def main():
    con = duckdb.connect(DB, read_only=True)
    if sys.argv[1:] == ["--all"]:
        # Module 2's question: how much does reflection actually help? Measure it.
        first_try, after_reflection = 0, 0
        for team in TEAMS:
            plan, rnd = plan_with_reflection(con, team, verbose=False)
            first_try += rnd == 1
            after_reflection += plan is not None
            print(f"{team:5} {'passed in round ' + str(rnd) if plan else 'FAILED after ' + str(MAX_ROUNDS) + ' rounds'}")
        print(f"\nPassed on the first draft: {first_try}/10 | after reflection: {after_reflection}/10")
        return

    team = (sys.argv[1] if len(sys.argv) > 1 else "CSK").upper()
    print(facts_text(team_facts(con, team)))
    plan, rnd = plan_with_reflection(con, team)
    print("\n" + (plan.model_dump_json(indent=2) if plan else "No valid plan."))


if __name__ == "__main__":
    main()