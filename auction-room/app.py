"""Auction Room v1.2: a web UI over the agent you built in the terminal, plus live auction mode.

Run:   uv run streamlit run app.py

How Streamlit works: the WHOLE script re-runs from top to bottom on every click or message.
  - anything that must survive between runs lives in st.session_state
  - anything expensive to create (the database connection) is made once with @st.cache_resource
  - a click while a long answer is being worked out starts a new run and STOPS the old one.
    So a question is stored as "pending" until its answer is saved, and the controls are
    disabled while it's being answered. If a run is still interrupted, the next run simply
    picks the pending question up again: nothing gets lost.

Live auction mode (🔨 tab): you enter each result as it happens; code validates it and logs it
as an event (auction.py). Purses, squads, role gaps and next targets all update from that log.
People write, models read: the agent can see the live state but can never record a sale.
"""
import contextlib
import io
import random
import re
import time
from pathlib import Path

import duckdb
import streamlit as st

from agent_cli import SYSTEM_PROMPT, add_sources, run_turn
from auction_room import news
from auction_room.auction import (MIN_BID_CR, OVERSEAS_MAX, SQUAD_MAX, TEAMS, all_states, pool_loaded,
                                  recent_events, record_sale, record_unsold, setup, team_state, undo_last)
from auction_room.plan import team_facts
from auction_room.prices import predictions_df, price_text
from auction_room.rehearsal import simulate_lot
from auction_room.targets import suggest_targets, target_table
from auction_room.team_needs import RECENT_FROM, SQUAD_SQL, roles_of
from auction_room.tools import _find

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "auction_room.duckdb"

st.set_page_config(page_title="Auction Room", page_icon="🏏", layout="wide")


@st.cache_resource
def connection():
    # Read-write now: live mode logs sales. While the app runs it holds the database file,
    # so close it before running agent_cli.py or the evals.
    con = duckdb.connect(str(DB))
    setup(con)                       # live tables + views exist (safe to repeat)
    return con


con = connection().cursor()          # a cursor per run: Streamlit serves each browser tab on its own thread

ss = st.session_state
if "messages" not in ss:                                   # first run in this browser tab
    ss.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    ss.shown = []                                          # what the page displays
    ss.pending = None                                      # a question still being answered


def role_of(m) -> str:
    return m["role"] if isinstance(m, dict) else m.role


def keep_conversation(messages):
    """Same clean-up as agent_cli: keep questions and answers, drop old tool traffic."""
    return [m for m in messages
            if role_of(m) in ("system", "user")
            or (role_of(m) == "assistant"
                and not (m.get("tool_calls") if isinstance(m, dict) else m.tool_calls))]


def md(text: str) -> str:
    return text.replace("\n", "  \n")                      # markdown: keep line breaks (Sources list)


# ---------------------------------------------------------------- read the chat box FIRST
# st.chat_input in the main page (not inside tabs/columns) is pinned to the bottom, like a chat app.
# Reading it before anything else lets this same run lock the controls while it answers.
question = None
if ss.get("view", "💬 Ask") == "💬 Ask":
    question = st.chat_input(f"Ask about {ss.get('team', 'CSK')}, a player, or the auction…",
                             disabled=ss.pending is not None)
if question and ss.pending is None:
    ss.pending = question
    ss.shown.append({"role": "user", "text": question})
busy = ss.pending is not None

# ---------------------------------------------------------------- sidebar: team card
with st.sidebar:
    st.title("🏏 Auction Room")
    st.caption("IPL 2027 mini auction · Goa · 16 Dec 2026")
    team = st.selectbox("Team", TEAMS, index=TEAMS.index("CSK"), key="team", disabled=busy,
                        help="Locked while a question is being answered")

    try:
        s = team_state(con, team)                                     # live: includes auction sales
        purse, squad, overseas = s["purse_left"], s["squad"], s["overseas"]
        max_bid = s["max_bid"]
    except Exception:                                                 # no sales table yet: starting numbers
        f = team_facts(con, team)
        purse, squad, overseas = f["purse_cr"], SQUAD_MAX - f["slots_left"], OVERSEAS_MAX - f["overseas_left"]
        max_bid = None

    c1, c2 = st.columns(2)
    c1.metric("Purse left (₹ cr)", f"{purse:.2f}")
    c2.metric("Max bid now (₹ cr)", f"{max_bid:.2f}" if max_bid is not None else "–")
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
        st.dataframe(sq[["player", "overseas", "acquired", "roles"]], hide_index=True, width="stretch")

# ---------------------------------------------------------------- main area
view = st.radio("View", ["💬 Ask", "🔨 Live auction", "🧢 Player card"], key="view", horizontal=True,
                label_visibility="collapsed", disabled=busy)


# ---- live auction: button callbacks ----
# Callbacks run BEFORE the next rerun, which is the one moment Streamlit lets code reset widgets
# (here: clear the player and team boxes after a result is recorded).
def flash(msg: str):
    ss.flash = ("success" if msg.startswith(("SOLD", "UNSOLD", "UNDONE")) else "error", msg)


def on_sold(player, buyer, price):
    msg = record_sale(connection().cursor(), buyer, player, price)
    flash(msg)
    if msg.startswith("SOLD"):
        ss.live_player, ss.live_team = None, None


def on_unsold(player):
    msg = record_unsold(connection().cursor(), player)
    flash(msg)
    if msg.startswith("UNSOLD"):
        ss.live_player = None


def on_undo():
    flash(undo_last(connection().cursor()))


def on_mock(n):
    """Dress rehearsal: let the mock auctioneer play n lots through the real record_sale code."""
    ss.setdefault("rng", random.Random(7))
    ss.setdefault("mock_log", [])
    ss.mock_done = False
    for _ in range(n):
        start = time.time()
        msg = simulate_lot(connection().cursor(), ss.rng)
        ss.mock_log.insert(0, f"{msg}  ({time.time() - start:.1f}s)")
        if msg.startswith("Every player"):
            # Not ss.auto = False: 'auto' belongs to the Auto-play toggle, and Streamlit won't let
            # code change a widget's value once it's drawn. A separate flag stops the timer instead.
            ss.mock_done = True
            break


def on_explain(team, bowling, indian_only):
    # suggest_targets isn't one of the model's tools (an 8th tool hurt the evals), so code runs it
    # and puts the shortlist IN the question. The model only has to explain it. It gets 6 per role,
    # so a follow-up like "not those two, who else?" can be answered from the same list.
    shortlist = suggest_targets(connection().cursor(), team, bowling=bowling,
                                indian_only=indian_only, top_n=6)
    q = (f"Here is {team}'s shortlist from the live auction data:\n{shortlist}\n\n"
         f"In a few sentences, explain who {team} should target next and why, starting with the top "
         f"2-3. Mention each one's bowling style. Use only these players and numbers. Base prices are "
         f"official; 'likely' prices are estimates. If I push back on a player, suggest others from "
         f"this same list instead of repeating him.")
    ss.pending = q
    ss.shown.append({"role": "user", "text": f"Who should {team} target next, and why?"})
    ss.view = "💬 Ask"

if view == "💬 Ask":
    for item in ss.shown:                                              # redraw the conversation
        with st.chat_message(item["role"]):
            st.markdown(md(item["text"]))
            for img in item.get("charts", []):
                st.image(img)
            if item.get("log"):
                with st.expander("How I got this"):
                    st.code(item["log"], language=None)

    if ss.pending:                                                     # answer the pending question
        messages = ss.messages
        if not (role_of(messages[-1]) == "user" and messages[-1].get("content") == ss.pending):
            messages.append({"role": "user", "content": ss.pending})  # (not again if we're resuming)
        start = len(messages)
        news.LAST_RESULTS.clear()

        with st.chat_message("assistant"), st.spinner("Thinking…"):
            log = io.StringIO()
            with contextlib.redirect_stdout(log):                     # capture the [step]/[tool] lines
                answer = add_sources(run_turn(con, messages))

        charts = []                                                    # charts made during THIS question
        for m in messages[start:]:
            if role_of(m) == "tool":
                content = m["content"] if isinstance(m, dict) else m.content
                for p in re.findall(r"CHART saved: (\S+\.png)", content or ""):
                    charts.append(str(ROOT / Path(p.replace("\\", "/"))))

        if role_of(messages[-1]) == "assistant":
            messages[-1] = {"role": "assistant", "content": answer}
        else:
            messages.append({"role": "assistant", "content": answer})
        ss.messages = keep_conversation(messages)
        ss.shown.append({"role": "assistant", "text": answer, "charts": charts, "log": log.getvalue()})
        ss.pending = None
        st.rerun()                                                     # redraw with the controls unlocked

elif view == "🔨 Live auction":
    if ss.get("flash"):
        kind, msg = ss.flash
        getattr(st, kind)(msg)
        ss.flash = None

    if not pool_loaded(con):
        st.warning("No auction pool loaded yet. Save the official list as data/raw/auction/pool_2027.csv, "
                   "then run:  uv run python load_pool.py")
    avail = con.execute("SELECT player, set_no, base_price_cr::DOUBLE AS base, overseas, went_unsold "
                        "FROM auction_available ORDER BY set_no, player").df()
    preds = predictions_df(con)
    if preds.empty:
        st.info("No price estimates yet: run  uv run python -m auction_room.price_model --save")

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("Record a result")
        options = {f"{r.player} · set {r.set_no} · base ₹{r.base:.2f} cr"
                   f"{' · overseas' if r.overseas else ''}{' · unsold earlier' if r.went_unsold else ''}": r
                   for r in avail.itertuples()}
        pick = st.selectbox(f"Player ({len(avail)} available)", list(options), index=None,
                            placeholder="Type a name…", key="live_player")
        p = options.get(pick)
        if p:                                            # the price model's view, while bidding
            pred = preds[preds.player == p.player]
            st.caption("Price model: " + (price_text(pred.iloc[0]) if not pred.empty
                                          else "no estimate for this player"))
        buyer = st.selectbox("Bought by", TEAMS, index=None, placeholder="Team", key="live_team")
        base = float(p.base) if p else MIN_BID_CR
        price = st.number_input("Price (₹ cr)", min_value=base, value=base, step=0.05, format="%.2f")
        b1, b2, b3 = st.columns(3)
        b1.button("✅ Sold", type="primary", width="stretch", disabled=not (p and buyer),
                  on_click=on_sold, args=(p.player if p else "", buyer, price))
        b2.button("❌ Unsold", width="stretch", disabled=not p,
                  on_click=on_unsold, args=(p.player if p else "",))
        b3.button("↩️ Undo last", width="stretch", on_click=on_undo)

        with st.expander("🎬 Rehearsal: mock auction", expanded=ss.get("auto", False)):
            st.caption("Plays a believable mock auction through the real sale rules. It writes MOCK "
                       "results into your database: afterwards run  uv run python -m auction_room.auction --reset")
            r1, r2 = st.columns(2)
            r1.button("Next lot", width="stretch", on_click=on_mock, args=(1,), disabled=busy)
            r2.button("Next 10 lots", width="stretch", on_click=on_mock, args=(10,), disabled=busy)
            st.toggle("Auto-play", key="auto", disabled=busy)
            st.slider("Seconds per lot", 2, 30, 8, key="auto_secs", disabled=not ss.get("auto"))
            if ss.get("mock_done"):
                st.success("Mock auction finished: every player has come up once. Turn Auto-play off.")
            for line in ss.get("mock_log", [])[:6]:
                st.caption(line)

        st.markdown("**Last results**")
        ev = recent_events(con, 8)
        if ev.empty:
            st.caption("Nothing recorded yet.")
        else:
            st.dataframe(ev, hide_index=True, width="stretch")

    with right:
        st.subheader("All teams, live")
        board = [{"team": s_["team"], "purse left (cr)": s_["purse_left"], "max bid (cr)": s_["max_bid"],
                  "squad": f"{s_['squad']}/{SQUAD_MAX}", "slots left": s_["slots_left"],
                  # money chasing slots: the team most likely to start a bidding war has the most per slot
                  "₹ per slot (cr)": round(s_["purse_left"] / s_["slots_left"], 2) if s_["slots_left"] else None,
                  "overseas left": s_["overseas_left"]} for s_ in all_states(con)]
        st.dataframe(board, hide_index=True, width="stretch")

        st.subheader(f"Next targets for {team}")
        f1, f2 = st.columns(2)
        bowling = f1.radio("Bowlers", ["any", "pace", "spin"], horizontal=True, key="f_bowling")
        indian_only = f2.toggle("Indian players only", key="f_indian",
                                help="Keep the last overseas slot free, or when you already have enough overseas players")
        state, gaps, table, no_data = target_table(con, team, bowling=None if bowling == "any" else bowling,
                                                   indian_only=indian_only)
        open_gaps = {r: n for r, n in gaps.items() if n > 0}
        st.caption("Role gaps: " + (", ".join(f"{r} ×{n}" for r, n in open_gaps.items()) or "none")
                   + " · ranked by recent IPL numbers (2025 onward) · 'likely' and 'range' are the price "
                     "model's estimates from past auctions")
        if table.empty:
            st.info("Nobody to suggest: no open role gaps, no pool loaded, or nobody fits the budget.")
        else:
            show = table.assign(stat=table["value"].astype(str) + " " + table["measure"]
                                + " (" + table["sample"].str.split().str[0] + " balls)")
            cols = ["role", "player", "style", "overseas", "base_cr", "stat"]
            if "price_cr" in show:                       # the price model's columns
                show["chance to sell"] = (show.p_sold * 100).round().astype("Int64").astype(str) + "%"
                show["likely (cr)"] = show.price_cr
                show["range (cr)"] = show.band_low_cr.map("{:.2f}".format) + "–" + show.band_high_cr.map("{:.2f}".format)
                cols += ["chance to sell", "likely (cr)", "range (cr)"]
            show = show[cols + ["unsold_earlier"]]
            show = show.rename(columns={"base_cr": "base (cr)", "unsold_earlier": "unsold earlier"})
            st.dataframe(show, hide_index=True, width="stretch")
        st.caption(f"Not ranked: {no_data} available players with no recent IPL data (mostly uncapped).")
        st.button(f"💬 Ask Auction Room to explain {team}'s next targets", on_click=on_explain,
                  args=(team, None if bowling == "any" else bowling, indian_only))

    @st.fragment(run_every=ss.get("auto_secs", 8)
                 if ss.get("auto") and not busy and not ss.get("mock_done") else None)
    def autoplay():
        # Runs on a timer only while Auto-play is on; each tick plays one lot, then redraws the page
        if ss.get("auto") and ss.pending is None and not ss.get("mock_done"):
            on_mock(1)
            st.rerun()
    autoplay()

else:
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
            for view_name, label in (("batting_season", "Batting"), ("bowling_season", "Bowling")):
                df = con.execute(f"SELECT * EXCLUDE (player_id, player_name) FROM {view_name} "
                                 f"WHERE player_id = ? ORDER BY season DESC", [player_id]).df()
                st.markdown(f"**{label} by season**")
                if df.empty:
                    st.caption(f"No {label.lower()} recorded in the IPL.")
                else:
                    st.dataframe(df, hide_index=True, width="stretch")