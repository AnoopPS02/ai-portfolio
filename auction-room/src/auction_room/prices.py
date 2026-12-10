"""Read the price model's predictions (written by `price_model --save`) for the app and the tools.

The models are trained offline; at auction time we only LOOK UP their answers. That keeps the app
fast (no xgboost import, no training) and means every price shown came from the same saved run.

  price_predictions  player, p_sold, price_cr, band_low_cr, band_high_cr   (one row per pool player)
"""


def have_predictions(con) -> bool:
    return con.execute("SELECT COUNT(*) FROM information_schema.tables "
                       "WHERE table_name = 'price_predictions'").fetchone()[0] > 0


def predictions_df(con):
    """All predictions as a DataFrame (empty if the model hasn't been saved yet)."""
    import pandas as pd
    if not have_predictions(con):
        return pd.DataFrame(columns=["player", "p_sold", "price_cr", "band_low_cr", "band_high_cr"])
    return con.execute("SELECT * FROM price_predictions").df()


def price_text(row) -> str:
    """One line a person (or the model) can read: chance to sell, likely price, range."""
    return (f"{row.p_sold:.0%} chance to sell; if sold, likely about Rs {row.price_cr:.2f} cr "
            f"(range Rs {row.band_low_cr:.2f}-{row.band_high_cr:.2f} cr)")


def auction_status(con, player_id: str) -> str:
    """Where a Cricsheet player stands for 2027: retained, in the auction pool (with the model's
    price), or neither. Used by get_player_stats and the scout report, so the model never guesses."""
    retained = con.execute("SELECT team FROM retained WHERE player_id = ?", [player_id]).fetchone()
    if retained:
        return f"2027 STATUS: retained by {retained[0]}, so NOT in the auction."
    pool = con.execute("SELECT player, base_price_cr FROM auction_pool WHERE player_id = ?",
                       [player_id]).fetchone()
    if not pool:
        return "2027 STATUS: not retained by any team and not in the 2027 auction list."
    sold = con.execute("SELECT team, price_cr FROM auction_sales WHERE lower(player) = lower(?)",
                       [pool[0]]).fetchone()
    if sold:
        return f"2027 STATUS: bought by {sold[0]} for Rs {float(sold[1]):.2f} cr at the auction."
    line = f"2027 STATUS: in the auction pool, base price Rs {float(pool[1]):.2f} cr, not sold yet."
    if have_predictions(con):
        pred = con.execute("SELECT * FROM price_predictions WHERE player = ?", [pool[0]]).df()
        if not pred.empty:
            line += " PRICE MODEL (trained on past auctions, an estimate): " + price_text(pred.iloc[0]) + "."
    return line
