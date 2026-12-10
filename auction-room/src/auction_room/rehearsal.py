"""Dress rehearsal: a mock 2027 auction, played into the REAL live-auction code.

Why inside the app and not a separate script: DuckDB lets only one process write to the file,
and the Streamlit app already holds it. So the mock auctioneer runs in the app's own process and
records results through the same record_sale / record_unsold the Live tab buttons use. Every
purse, squad and overseas rule gets exercised exactly as on auction day.

How each lot is decided (a believable auction, not a prediction):
  - next player: the first one in set order who hasn't come up yet
  - sold?      : a coin flip weighted by the classifier's chance to sell (20% if no estimate)
  - price      : the price model's estimate with random noise, never below base
  - buyer      : a team that can afford it and has a slot (and an overseas slot if needed),
                 preferring teams with a role gap this player fills
When every player has come up once, it says so: on the day, unsold players can return in
accelerated rounds, and you can bring them back by hand in the Live tab.

Afterwards: uv run python -m auction_room.auction --reset   (wipes every mock result)
"""
import random

import numpy as np

from auction_room.auction import TEAMS, all_states, record_sale, record_unsold
from auction_room.prices import predictions_df
from auction_room.targets import _gaps, pool_with_roles

DEFAULT_P_SOLD = 0.20


def _round_bid(cr: float) -> float:
    """Auction increments: 5 lakh below Rs 1 cr, 10 lakh up to 2 cr, 20 lakh up to 5 cr, 25 lakh above."""
    step = 0.05 if cr < 1 else 0.10 if cr < 2 else 0.20 if cr < 5 else 0.25
    return round(round(cr / step) * step, 2)


def next_player(con):
    """First pool player, in set order, who hasn't been sold or called unsold yet."""
    return con.execute("""
        SELECT player, overseas, base_price_cr::DOUBLE FROM auction_pool
        WHERE lower(player) NOT IN (SELECT lower(player) FROM auction_sales)
          AND lower(player) NOT IN (SELECT lower(player) FROM auction_unsold)
        ORDER BY set_no, player LIMIT 1""").fetchone()


def simulate_lot(con, rng: random.Random) -> str:
    lot = next_player(con)
    if not lot:
        return "Every player has come up once. Bring unsold players back by hand to rehearse accelerated rounds."
    player, overseas, base = lot

    preds = predictions_df(con)
    row = preds[preds.player == player]
    p_sold = float(row.p_sold.iloc[0]) if not row.empty else DEFAULT_P_SOLD
    if rng.random() > p_sold:
        return "MOCK " + record_unsold(con, player)

    likely = float(row.price_cr.iloc[0]) if not row.empty else base
    price = max(base, _round_bid(likely * float(np.exp(rng.gauss(0, 0.5)))))

    states = {s["team"]: s for s in all_states(con)}
    can_buy = [t for t in TEAMS
               if states[t]["slots_left"] > 0
               and states[t]["max_bid"] >= base
               and (not overseas or states[t]["overseas_left"] > 0)]
    if not can_buy:
        return "MOCK " + record_unsold(con, player) + " (no team could afford him or had a slot)"

    # Prefer a team with a role gap this player fills
    pool = pool_with_roles(con)
    roles = pool[pool.player == player].roles
    roles = set(roles.iloc[0]) if not roles.empty else set()
    wanting = [t for t in can_buy if roles & set(_gaps(con, t))]
    buyer = rng.choice(wanting or can_buy)

    price = _round_bid(min(price, states[buyer]["max_bid"]))      # a bid war can't exceed his max
    return "MOCK " + record_sale(con, buyer, player, max(price, base))
