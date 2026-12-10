"""Auction Room agent v0: the model decides when to look up stats.

Difference from chat_cli.py: there you picked the player and pasted their stats in
up front. Here the model gets a tool and fetches whatever it needs, for any player.
"""
import duckdb
import time
import re


from datetime import date
from auction_room import news

from auction_room.llm import chat
from auction_room.tools import REGISTRY, TOOLS

DB = "data/auction_room.duckdb"
MAX_STEPS = 5   # safety net: stop if the model keeps calling tools without answering

# "The news you have doesn't cover it" said WITHOUT having searched = a shortcut, not a real answer
REFUSES_NEWS = re.compile(
    r"\bnews\b[^.]{0,40}\b(doesn't|does not|don't|do not)\s+(cover|mention|say|include)|\bno (relevant )?news\b",
    re.I)

# Citing [1], [2] without having searched = the sources can only come from memory
CITES = re.compile(r"\[\d+\]")

# Talking ABOUT tools instead of using them: "The function `get_player_stats` is needed... Let me look
# that up" (then nothing), or "The tools provided do not include..." Users should never see tool names.
TALKS_TOOLS = re.compile(
    r"\b(get_\w+|search_news|compare_players|suggest_targets)\b"
    r"|\b(function|tools?)\s+(is|are|provided|needed|available)\b"
    r"|\blet me (look|check|find|fetch)\b",
    re.I)

SYSTEM_PROMPT = f"""Today is {date.today():%d %B %Y}. The IPL 2027 auction is on 16 December 2026 in Goa. Before it starts nobody has been bought; once it starts, get_auction_state shows who each team has bought.
- You are an IPL analyst helping a franchise before the 2027 auction.
- For any question about a player's numbers, call get_player_stats. Never answer stats from memory.
- Answer only from what the tool returns, and quote the season and the number.
- When you pass on a tool's result, only quote numbers that appear in it.
- If the tool says several players match, ask the user which one they mean.
- If the data doesn't cover the question, say so plainly in one sentence.
- When you pass on a tool's result, only quote numbers that appear in it. Never add or calculate your own.
- Cite news only as [1], [2], matching the numbered excerpts from search_news for this question. Never write URLs or a Sources list; the app adds them.
- State something as fact only if the excerpts confirm it. If they only suggest or speculate, say it is not confirmed.
- the news search always returns something, so check whether the excerpts actually answer the question. If they don't, say the news you have doesn't cover it.
- Don't answer news questions from earlier results in the conversation; search again.
- Don't mention chart file names; the app shows charts automatically.
- Keep answers short."""
# Bring over your few-shot examples and the three refusal lines from chat_cli.py if you like.
#- For who a team should target, bid for or buy next, call suggest_targets and explain its shortlist. Only suggest players it lists, and say prices shown are base prices.

def add_sources(answer: str) -> str:
    """The model cites by number; code owns the URLs."""
    answer = re.split(r"\n?\s*Sources:", answer)[0].rstrip()      # drop any Sources list the model wrote
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    if not cited:
        return answer
    if not news.LAST_RESULTS:                                     # cited, but nothing was searched
        return re.sub(r"\s*\[\d+\]", "", answer) + "\n(Citations removed: no news was searched for this answer.)"
    lines = []
    for n in cited:
        if 1 <= n <= len(news.LAST_RESULTS):
            s = news.LAST_RESULTS[n - 1]
            lines.append(f"[{n}] {s['title']} ({s['site']}, {str(s['date'])[:10]}) {s['url']}")
        else:
            lines.append(f"[{n}] (not a real source: the model cited something it wasn't given)")
    return answer + "\n\nSources:\n" + "\n".join(lines)


def run_turn(con, messages) -> str:
    """One user question -> as many tool calls as needed -> the final answer."""
    searched = False                                   # did this question call search_news?
    nudges = {
        "search": {"role": "user", "content": "You haven't searched the news yet. "
                   "Call search_news first, then answer only from what it returns."},
        "tools": {"role": "user", "content": "Don't describe tools or functions to the user. "
                  "If one of them can answer the question, call it now. Otherwise answer in plain "
                  "words, without mentioning tools or functions."},
    }

    for step in range(1, MAX_STEPS + 1):
        start = time.time()
        r = chat(messages, tools=TOOLS)
        print(f"[step {step} | model {time.time() - start:.1f}s | "
              f"{r.prompt_eval_count} in, {r.eval_count} out]")
        messages.append(r.message)                     # the assistant's turn, tool calls included

        if not r.message.tool_calls:                   # no tool calls = a final answer...
            text = r.message.content or ""
            # ...unless it's "the news doesn't cover it" without ever searching: send it back once
            if not searched and nudges["search"] not in messages and (REFUSES_NEWS.search(text) or CITES.search(text)):
                print("   [guard] refused without searching: sending it back to search")
                messages.append(nudges["search"])
                continue
            # ...or it talks ABOUT a tool ("the function get_player_stats is needed") instead of calling it
            if nudges["tools"] not in messages and TALKS_TOOLS.search(text):
                print("   [guard] described a tool instead of using it: sending it back")
                messages.append(nudges["tools"])
                continue
            for n in nudges.values():                  # drop each note AND the reply it corrected,
                if n in messages:                      # so neither stays in the chat history
                    i = messages.index(n)
                    del messages[i - 1:i + 1]
            return text

        for call in r.message.tool_calls:
            name = call.function.name
            args = call.function.arguments
            if name == "search_news":
                searched = True

            tool_start = time.time()
            fn = REGISTRY.get(name)
            if not fn:
                result = f"Unknown tool: {name}"
            else:
                try:
                    result = fn(con, **args)
                except Exception as e:
                    result = f"Tool error in {name}: {e}"
            print(f"   [tool] {name}({args}) | {time.time() - tool_start:.1f}s")

            messages.append({"role": "tool", "tool_name": name, "content": result})

    return "Stopped: too many tool calls for one question."


def main():
    con = duckdb.connect(DB, read_only=True)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("Auction Room agent. Ask about any IPL player (or 'quit').\n")

    while True:
        question = input("You › ").strip()
        if question.lower() in {"quit", "exit", ""}:
            break
        messages.append({"role": "user", "content": question})

        news.LAST_RESULTS.clear()
        answer = add_sources(run_turn(con, messages))     # the ONLY run_turn call

        # store the checked answer (run_turn may end on a tool message if it hit MAX_STEPS)
        last = messages[-1]
        if (last["role"] if isinstance(last, dict) else last.role) == "assistant":
            messages[-1] = {"role": "assistant", "content": answer}
        else:
            messages.append({"role": "assistant", "content": answer})
        print("AI  › " + answer + "\n")

        # keep the conversation, drop old tool traffic
        messages[:] = [m for m in messages
                       if (m["role"] if isinstance(m, dict) else m.role) in ("system", "user")
                       or ((m["role"] if isinstance(m, dict) else m.role) == "assistant"
                           and not (m.get("tool_calls") if isinstance(m, dict) else m.tool_calls))]


if __name__ == "__main__":
    main()