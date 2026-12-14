"""Dress rehearsal: a mock 2027 auction, played into the REAL live-auction code.

Why inside the app and not a separate script: DuckDB lets only one process write to the file,
and the Streamlit app already holds it. So the mock auctioneer runs in the app's own process and
records results through the same record_sale / record_unsold the Live tab buttons use. Every
purse, squad and overseas rule gets exercised exactly as on auction day.

How each lot is decided (a believable auction, not a prediction):
  - next player: the first one in set order who hasn't come up yet
  - sold?      : a coin flip weighted by the classifier's chance to sell (20% if no estimate)
  - bidders    : teams that can afford him and have a slot (and an overseas slot if needed);
                 teams with a role gap he fills are much more likely to join
  - price      : a bidding war. Each bidder values him at the price model's estimate, varied, and
                 scaled by its money per open slot. The highest bidder wins and pays about what
                 the runner-up would have paid; a lone bidder gets him at base price.
When every player has come up once, it says so: on the day, unsold players can return in
accelerated rounds, and you can bring them back by hand in the Live tab.

Afterwards: uv run python -m auction_room.auction --reset   (wipes every mock result)
"""
import random

import numpy as np

from auction_room.auction import MIN_BID_CR, TEAMS, all_states, record_sale, record_unsold
from auction_room.prices import predictions_df
from auction_room.targets import _gaps, pool_with_roles

DEFAULT_P_SOLD = 0.20
AUCTION_OVER = "Mock auction over"
MONEY_PRESSURE = 0.5      # a team richer per open slot than the others bids higher (0 = not at all)
MARKET_PRESSURE = 1.0     # spare money vs. what's left to buy pushes every bid up (0 = not at all)
MARKET_CAP = 3.0          # ...but never more than 3x the price model's estimate from the market alone
USE_IT_OR_LOSE_IT = (0.5, 1.1)   # a bidder goes to at least this share of its money per open slot
OVER_BAND = 2.0           # a bidder's limit: at most 2x the top of the price model's range for that player
PRICE_CEILING = 27.0      # nobody has ever gone for more (Rishabh Pant, 2025)
RICH_AT = 1.25            # "rich" = money per open slot at least 1.25x the average team's
RICH_JOIN = 0.35          # extra chance that a rich team joins the bidding (it has money to use up)


def _step(cr: float) -> float:
    """Auction increments: 5 lakh below Rs 1 cr, 10 lakh up to 2 cr, 20 lakh up to 5 cr, 25 lakh above."""
    return 0.05 if cr < 1 else 0.10 if cr < 2 else 0.20 if cr < 5 else 0.25


def _round_bid(cr: float) -> float:
    step = _step(cr)
    return round(round(cr / step) * step, 2)


def next_player(con):
    """(player, overseas, base, accelerated) for the next lot, or None when the auction is over.
    First pass: every pool player in set order. Then ACCELERATED rounds, like on the day: players
    who went unsold once come back (most wanted first) while any team still has an open slot.
    Unsold twice = done. Over, too, once no team can still buy anyone: every squad is full, or the
    teams with open slots can't afford the lowest base price (Rs 0.30 cr)."""
    if not any(s["slots_left"] > 0 and s["max_bid"] >= MIN_BID_CR for s in all_states(con)):
        return None
    fresh = con.execute("""
        SELECT player, overseas, base_price_cr::DOUBLE FROM auction_pool
        WHERE lower(player) NOT IN (SELECT lower(player) FROM auction_sales)
          AND lower(player) NOT IN (SELECT lower(player) FROM auction_unsold)
        ORDER BY set_no, player LIMIT 1""").fetchone()
    if fresh:
        return (*fresh, False)
    again = con.execute("""
        SELECT p.player, p.overseas, p.base_price_cr::DOUBLE
        FROM auction_pool p
        JOIN (SELECT lower(player) AS k, COUNT(*) AS n FROM auction_unsold GROUP BY 1) u ON u.k = lower(p.player)
        LEFT JOIN price_predictions pr ON pr.player = p.player
        WHERE u.n = 1 AND lower(p.player) NOT IN (SELECT lower(player) FROM auction_sales)
        ORDER BY COALESCE(pr.p_sold * pr.price_cr, 0) DESC, p.set_no, p.player
        LIMIT 1""").fetchone() if _has_table(con, "price_predictions") else None
    return (*again, True) if again else None


def _has_table(con, name: str) -> bool:
    return con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()[0] > 0


def simulate_lot(con, rng: random.Random) -> str:
    lot = next_player(con)
    if not lot:
        short = [f"{s['team']} ({s['slots_left']} slots, Rs {s['purse_left']:.2f} cr)" for s in all_states(con)
                 if s["slots_left"] > 0]
        return (f"{AUCTION_OVER}: no team can buy anyone else, or every player has had his chance "
                f"(unsold players come back once in accelerated rounds)."
                + (f" Open slots nobody can afford to fill: {', '.join(short)}." if short else " Every squad is full."))
    player, overseas, base, accelerated = lot
    label = "MOCK ACCELERATED " if accelerated else "MOCK "

    preds = predictions_df(con)
    row = preds[preds.player == player]
    p_sold = float(row.p_sold.iloc[0]) if not row.empty else DEFAULT_P_SOLD
    # First time up: the model's chance to sell decides. Accelerated rounds: only teams that still
    # have slots are left, and they come for a player only if they actually bid (below).
    if not accelerated and rng.random() > p_sold:
        return label + record_unsold(con, player)

    likely = float(row.price_cr.iloc[0]) if not row.empty else base
    # Nobody's limit goes past OVER_BAND x the top of the model's range for him: bidding wars
    # happen, but a 35-year-old with a Rs 4 cr estimate doesn't go for Rs 23 cr.
    ceiling = max(float(row.band_high_cr.iloc[0]) * OVER_BAND if not row.empty else base * 4, base)
    states = {s["team"]: s for s in all_states(con)}
    # Spare money: what a team can spend on one player while keeping Rs 0.30 cr for every other
    # open slot. The rules only force 18 players, but mock teams plan to fill all 25.
    spare = {t: max(states[t]["purse_left"] - MIN_BID_CR * (states[t]["slots_left"] - 1), 0.0) for t in TEAMS
             if states[t]["slots_left"] > 0}
    can_buy = [t for t in TEAMS
               if states[t]["slots_left"] > 0
               and min(states[t]["max_bid"], spare[t]) >= base
               and (not overseas or states[t]["overseas_left"] > 0)]
    if not can_buy:
        return label + record_unsold(con, player) + " (no team could afford him or had a slot)"

    # MARKET: how much spare money the teams still have, compared with what the players still to
    # come are expected to cost. Real auctions spend 80-90% of the purses because prices rise until
    # the money is used: a lot of money chasing few good players pushes EVERY bid up.
    still_to_come = preds.merge(con.execute("SELECT player FROM auction_available").df(), on="player")
    slots_open = sum(states[t]["slots_left"] for t in TEAMS)
    expected = still_to_come.assign(e=still_to_come.p_sold * still_to_come.price_cr) \
        .sort_values("e", ascending=False).head(slots_open).e.sum() if not still_to_come.empty else 0.0
    market = min(max(sum(spare.values()) / max(expected, 1.0), 1.0), MARKET_CAP)

    # Who joins the bidding: good players (high chance to sell) draw more bidders, a role gap makes a
    # team keener, and a team with lots of money per open slot chases more players
    pool = pool_with_roles(con)
    roles = pool[pool.player == player].roles
    roles = set(roles.iloc[0]) if not roles.empty else set()
    wants = {t: bool(roles & set(_gaps(con, t))) for t in can_buy}
    per_slot = {t: spare[t] / states[t]["slots_left"] for t in can_buy}
    avg_slot = sum(per_slot.values()) / len(per_slot)
    rich = {t: per_slot[t] > RICH_AT * avg_slot for t in can_buy}
    bidders = [t for t in can_buy
               if rng.random() < 0.10 + 0.40 * p_sold + (0.25 if wants[t] else 0) + (RICH_JOIN if rich[t] else 0)]
    if not bidders and accelerated:                   # nobody wants him a second time
        return label + record_unsold(con, player) + " (no bids in the accelerated round)"
    if not bidders:
        # He sells, so one team takes him at base: the team with the LEAST money per open slot.
        # Rich teams save their slots for players worth fighting over; tight budgets fill up cheaply.
        keen = [t for t in can_buy if wants[t]] or can_buy
        bidders = [min(keen, key=lambda t: per_slot[t] + rng.random() * 0.5)]

    # What each bidder would pay at most: the model's estimate, varied, times the market pressure,
    # and more for a team that is richer per open slot than the others (it has money to use up).
    # Money left over after the auction is wasted, so a team that bids at all goes up to a good share
    # of its money per open slot: a team with Rs 5 cr per slot won't let a player it wants go for 1 cr.
    # min(..., spare): mock teams keep Rs 0.30 cr for every other open slot, so they fill all 25
    # (the rules only force 18, but teams plan to fill their squads)
    value = {t: min(states[t]["max_bid"], spare[t], PRICE_CEILING, ceiling,
                    max(likely * float(np.exp(rng.gauss(0, 0.5))) * market ** MARKET_PRESSURE
                        * max(per_slot[t] / max(avg_slot, 0.3), 0.5) ** MONEY_PRESSURE,
                        per_slot[t] * rng.uniform(*USE_IT_OR_LOSE_IT)))
             for t in bidders}

    ranked = sorted(value, key=value.get, reverse=True)
    buyer = ranked[0]
    # English auction: bidding goes up one increment past the runner-up's limit, if the winner can.
    # One bidder = no competition = base price. That's why most real buys go at base.
    if len(ranked) > 1:
        runner_up = value[ranked[1]]
        price = min(runner_up + _step(runner_up), value[buyer])
    else:
        price = base
    price = min(_round_bid(min(max(price, base), states[buyer]["max_bid"], spare[buyer])), spare[buyer])
    tag = f" [{len(bidders)} bidder{'s' if len(bidders) > 1 else ''}]"
    return label + record_sale(con, buyer, player, max(price, base)) + tag