"""Auction Room v1: a web UI over the agent you built in the terminal.

Run:   uv add streamlit
       uv run streamlit run app.py
Then open http://localhost:8501 (Streamlit opens it for you).

How Streamlit works, in one paragraph: the WHOLE script re-runs from top to bottom every time
you click or type anything. So anything that must survive between clicks (the chat history)
lives in st.session_state, and anything expensive to create (the database connection) is made
once with @st.cache_resource.
"""
import contextlib
import io
import re
from pathlib import Path

import duckdb
import streamlit as st

from agent_cli import SYSTEM_PROMPT, add_sources, run_turn
from auction_room import news
from auction_room.auction import OVERSEAS_MAX, SQUAD_MAX, TEAMS, team_state
from auction_room.plan import team_facts
from auction_room.team_needs import RECENT_FROM, SQUAD_SQL, roles_of
from auction_room.tools import _find

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "auction_room.duckdb"

st.set_page_config(page_title="Auction Room", page_icon="🏏", layout="wide")


@st.cache_resource
def connection():
    return duckdb.connect(str(DB), read_only=True)


con = connection().cursor()          # a cursor per run: Streamlit serves each browser tab on its own thread


def role_of(m) -> str:
    return m["role"] if isinstance(m, dict) else m.role


def keep_conversation(messages):
    """Same clean-up as agent_cli: keep questions and answers, drop old tool traffic."""
    return [m for m in messages
            if role_of(m) in ("system", "user")
            or (role_of(m) == "assistant"
                and not (m.get("tool_calls") if isinstance(m, dict) else m.tool_calls))]


# ---------------------------------------------------------------- sidebar: team card
with st.sidebar:
    st.title("🏏 Auction Room")
    st.caption("IPL 2027 mini auction · Goa · 16 Dec 2026")
    team = st.selectbox("Team", TEAMS, index=TEAMS.index("CSK"))

    try:
        s = team_state(con, team)                                     # live: includes auction sales
        purse, squad, overseas = s["purse_left"], s["squad"], s["overseas"]
        max_bid = s["max_bid"]
    except Exception:                                                 # no sales table yet: starting numbers
        f = team_facts(con, team)
        purse, squad, overseas = f["purse_cr"], SQUAD_MAX - f["slots_left"], OVERSEAS_MAX - f["overseas_left"]
        max_bid = None

    c1, c2 = st.columns(2)
    c1.metric("Purse left", f"₹{purse:.2f} cr")
    c2.metric("Max bid now", f"₹{max_bid:.2f} cr" if max_bid is not None else "–")
    c1.metric("Squad", f"{squad}/{SQUAD_MAX}")
    c2.metric("Overseas", f"{overseas}/{OVERSEAS_MAX}")

    gaps = team_facts(con, team)["gaps"]
    st.markdown("**Role gaps**")
    if gaps:
        for role, n in gaps.items():
            st.markdown(f"- {role}: needs **{n}** more")
    else:
        st.markdown("- none")

    with st.expander(f"Current squad ({squad})"):
        sq = con.execute(SQUAD_SQL, [RECENT_FROM, team]).df()
        sq["roles"] = [", ".join(roles_of(p)) or "–" for p in sq.itertuples()]
        st.dataframe(sq[["player", "overseas", "roles"]], hide_index=True, width="stretch")

# ---------------------------------------------------------------- main area: tabs
chat_tab, player_tab = st.tabs(["💬 Ask", "🧢 Player card"])

with chat_tab:
    if "messages" not in st.session_state:                            # first run of this browser tab
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.session_state.shown = []                                    # what the page displays

    for item in st.session_state.shown:                                # redraw the conversation
        with st.chat_message(item["role"]):
            st.markdown(item["text"].replace("\n", "  \n"))
            for img in item.get("charts", []):
                st.image(img)
            if item.get("log"):
                with st.expander("How I got this"):
                    st.code(item["log"], language=None)

    question = st.chat_input(f"Ask about {team}, a player, or the auction…")
    if question:
        st.session_state.shown.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.markdown(question)

        messages = st.session_state.messages
        messages.append({"role": "user", "content": question})
        start = len(messages)
        news.LAST_RESULTS.clear()

        with st.chat_message("assistant"), st.spinner("Thinking…"):
            log = io.StringIO()
            with contextlib.redirect_stdout(log):                     # capture the [step]/[tool] lines
                answer = add_sources(run_turn(con, messages))

            # charts made by tools during THIS question (compare_players prints "CHART saved: <path>")
            charts = []
            for m in messages[start:]:
                if role_of(m) == "tool":
                    content = m["content"] if isinstance(m, dict) else m.content
                    for p in re.findall(r"CHART saved: (\S+\.png)", content or ""):
                        charts.append(str(ROOT / Path(p.replace("\\", "/"))))

            if role_of(messages[-1]) == "assistant":
                messages[-1] = {"role": "assistant", "content": answer}
            else:
                messages.append({"role": "assistant", "content": answer})
            st.session_state.messages = keep_conversation(messages)

            st.markdown(answer.replace("\n", "  \n"))
            for img in charts:
                st.image(img)
            with st.expander("How I got this"):
                st.code(log.getvalue(), language=None)

        st.session_state.shown.append({"role": "assistant", "text": answer,
                                       "charts": charts, "log": log.getvalue()})

with player_tab:
    name = st.text_input("Player name", placeholder="e.g. Virat Kohli, Bumrah")
    if name:
        matches = _find(con, name)
        if not matches:
            st.warning(f"No IPL player found matching '{name}'.")
        else:
            if len(matches) > 1:
                pick = st.selectbox("Several players match. Which one?", [m[1] for m in matches])
                player_id = next(m[0] for m in matches if m[1] == pick)
            else:
                player_id, pick = matches[0]
            st.subheader(pick)
            for view, label in (("batting_season", "Batting"), ("bowling_season", "Bowling")):
                df = con.execute(f"SELECT * EXCLUDE (player_id, player_name) FROM {view} "
                                 f"WHERE player_id = ? ORDER BY season DESC", [player_id]).df()
                st.markdown(f"**{label} by season**")
                if df.empty:
                    st.caption(f"No {label.lower()} recorded in the IPL.")
                else:
                    st.dataframe(df, hide_index=True, width="stretch")