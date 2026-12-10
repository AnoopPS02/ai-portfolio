"""Two models trained on past IPL mini auctions, used to price the 2027 pool.

  1. SOLD/UNSOLD classifier (XGBoost): of the players on the official auction list, who gets bought?
  2. PRICE regression: for a player who IS bought, how many times his base price does he go for?

Why "times the base price" and not rupees: the minimum base price moved from Rs 20 lakh to
Rs 30 lakh in 2026, and purses grow every year. A multiple (1x = sold at base, 3x = three times
base) means the same thing in 2023 and in 2027. The price is base x predicted multiple.

DATA (all known BEFORE each auction, so nothing leaks from the future):
  data/raw/auction/history/auction_lists.csv   official lists 2023, 2024, 2026 (+ the 2027 pool)
  data/raw/auction/history/sold_<year>.csv     who was bought: player, team, price_cr
  Cricsheet: each player's IPL numbers in the TWO seasons before that auction

SPLIT: train on 2023 + 2024, test on 2026. That is exactly the real situation: learn from the
past, predict the next auction. A random split would mix years and flatter the model.

BASELINES the models must beat (otherwise they're not worth using):
  classifier  -> "every capped player sells, nobody else does"
  price       -> "everyone sells at base price" (multiple = 1)

Run:  uv run python -m auction_room.price_model           train, test on 2026, report
      uv run python -m auction_room.price_model --save    also retrain on all years and write
                                                          price_predictions for the 2027 pool
"""
import re
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import (confusion_matrix, mean_absolute_error, precision_score,
                             recall_score, roc_auc_score)
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "auction_room.duckdb"
HIST = ROOT / "data" / "raw" / "auction" / "history"
TRAIN_YEARS, TEST_YEAR, PREDICT_YEAR = [2023, 2024], 2026, 2027

# List spelling -> Cricsheet name, for players the automatic matcher can't place.
# The rule from load_pool.py applies: no IPL caps = no link (a name match would be another person).
HIST_MANUAL = {
    "Mujeeb Rahman": "Mujeeb Ur Rahman",
    "Mandeep Singh": "Mandeep Singh",            # 'Ramandeep Singh' also matches '%Mandeep Singh%'
    "Rassie Van Der Dussen": "HE van der Dussen",
    "Dushmanta Chameera": "PVD Chameera",
    "Harpreet Bhatia": "Harpreet Singh",
    "Sanjay Yadav": "R Sanjay Yadav",
    "Prithviraj Yarra": "Y Prithvi Raj",
    "Prithvi Raj Yarra": "Y Prithvi Raj",
    "Fabian Allen": "FA Allen",
    "Hanuma Vihari": "GH Vihari",
    "P.A. Abdul": "Abdul Basith",
    "Abdul Bazith": "Abdul Basith",
    "Karn Sharma": "KV Sharma",
    "Mayank Agarawal": "MA Agarwal",
    "Kusal Perera": "MDKJ Perera",
    "William Orourke": "W O'Rourke",
    "Viyaskanth Vijayakanth": "V Viyaskanth",
    "Saurav Chuahan": "Saurav Chauhan",
    "Naveen Ul Haq": "Naveen-ul-Haq",
}

# IPL numbers in the two seasons before the auction (? = first season, second season)
RECENT_SQL = """
WITH recent AS (
    SELECT d.* FROM deliveries d JOIN matches m USING (match_id)
    WHERE m.season BETWEEN ? AND ? AND NOT d.is_super_over
),
games AS (
    SELECT pid AS player_id, COUNT(DISTINCT match_id) AS recent_games
    FROM (SELECT batter_id AS pid, match_id FROM recent
          UNION SELECT bowler_id, match_id FROM recent
          UNION SELECT non_striker_id, match_id FROM recent)
    GROUP BY ALL
),
bat AS (
    SELECT batter_id AS player_id,
           SUM(runs_batter)::INT AS bat_runs,
           SUM(is_ball_faced::INT)::INT AS bat_balls
    FROM recent GROUP BY ALL
),
bowl AS (
    SELECT bowler_id AS player_id,
           SUM(is_legal_ball::INT)::INT AS bowl_balls,
           SUM(runs_conceded)::INT AS bowl_runs,
           SUM(is_bowler_wicket::INT)::INT AS wickets,
           SUM(is_legal_ball::INT) FILTER (WHERE phase = 'death')::INT AS death_balls,
           SUM(runs_conceded) FILTER (WHERE phase = 'death')::INT AS death_runs
    FROM recent GROUP BY ALL
)
SELECT g.player_id, g.recent_games,
       COALESCE(b.bat_runs, 0) AS bat_runs, COALESCE(b.bat_balls, 0) AS bat_balls,
       COALESCE(w.bowl_balls, 0) AS bowl_balls, COALESCE(w.bowl_runs, 0) AS bowl_runs,
       COALESCE(w.wickets, 0) AS wickets,
       COALESCE(w.death_balls, 0) AS death_balls, COALESCE(w.death_runs, 0) AS death_runs
FROM games g
LEFT JOIN bat b USING (player_id)
LEFT JOIN bowl w USING (player_id)
"""

FEATURES = [
    "log_base", "at_min_base", "overseas", "is_capped", "is_associate", "age", "ipl_caps",
    "t20i_caps", "prev_season_games", "set_no",
    "spec_batter", "spec_allrounder", "spec_keeper", "spec_bowler",
    "recent_games", "bat_runs", "bat_sr", "wickets", "econ", "death_econ",
]


def norm(name: str) -> str:
    """'K.S. Bharat' and 'KS Bharat' compare equal: lower case, letters and spaces only."""
    return " ".join(re.sub(r"[^a-z ]", "", re.sub(r"[.\-']", " ", str(name).lower())).split())


# ---------------------------------------------------------------- data
def load_lists(con) -> pd.DataFrame:
    """Every listed player, linked to Cricsheet by the IPL-caps rule."""
    sys.path.insert(0, str(ROOT))
    from load_auction import MANUAL, resolve       # same matcher as the retained list and the pool
    from load_pool import POOL_MANUAL
    MANUAL.update(POOL_MANUAL)
    MANUAL.update(HIST_MANUAL)

    df = pd.read_csv(HIST / "auction_lists.csv")
    ids = []
    for r in df.itertuples():
        player_id, _ = resolve(con, r.player)
        ids.append(player_id if r.ipl_caps > 0 else None)
    df["player_id"] = ids
    missing = df[(df.ipl_caps > 0) & df.player_id.isna()]
    if len(missing):
        print(f"WARNING: {len(missing)} players with IPL caps not linked (stats will be 0):",
              ", ".join(f"{p} ({y})" for p, y in zip(missing.player, missing.auction_year)))
    return df


def attach_results(df: pd.DataFrame) -> pd.DataFrame:
    """sold (0/1) and price_cr from sold_<year>.csv. Listed but not in the sold file = unsold."""
    df = df.copy()
    df["key"] = df.player.map(norm)
    df["sold"], df["price_cr"], df["team"], df["ambiguous"] = 0, np.nan, None, False
    for year in sorted(df.auction_year.unique()):
        f = HIST / f"sold_{year}.csv"
        if not f.exists():
            continue
        sold = pd.read_csv(f)
        sold["key"] = sold.player.map(norm)
        in_year = df.auction_year == year
        # Two different players with the same name in one list (e.g. two 'Akash Singh's in 2023):
        # the sold list can't tell us which one was bought, so both are left out of training.
        dupes = df[in_year].key.value_counts()
        dupes = set(dupes[dupes > 1].index)
        if dupes:
            df.loc[in_year & df.key.isin(dupes), "ambiguous"] = True
            print(f"{year}: left out, same name listed twice: {', '.join(sorted(dupes))}")
        lookup = sold.drop_duplicates("key").set_index("key")
        hit = in_year & df.key.isin(lookup.index) & ~df.ambiguous
        df.loc[hit, "sold"] = 1
        df.loc[hit, "price_cr"] = df.loc[hit, "key"].map(lookup.price_cr)
        df.loc[hit, "team"] = df.loc[hit, "key"].map(lookup.team)
        unmatched = sorted(set(sold.key) - set(df.loc[in_year, "key"]))
        print(f"{year}: {int(hit.sum())} of {len(sold)} sold players matched to the list"
              + (f"; NOT matched: {', '.join(sold.set_index('key').loc[unmatched].player)}" if unmatched else ""))
    return df.drop(columns="key")


def add_features(con, df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for year in sorted(df.auction_year.unique()):
        stats = con.execute(RECENT_SQL, [int(year) - 2, int(year) - 1]).df()
        part = df[df.auction_year == year].merge(stats, on="player_id", how="left")
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    for c in ["recent_games", "bat_runs", "bat_balls", "bowl_balls", "bowl_runs", "wickets",
              "death_balls", "death_runs"]:
        df[c] = df[c].fillna(0)

    min_base = np.where(df.auction_year <= 2024, 20, 30)          # the minimum moved in 2026
    df["log_base"] = np.log(df.base_price_lakh / min_base)        # 0 = minimum base for that year
    df["at_min_base"] = (df.base_price_lakh == min_base).astype(int)
    df["overseas"] = df.overseas.astype(int)
    df["is_capped"] = (df.capped == "Capped").astype(int)
    df["is_associate"] = (df.capped == "Associate").astype(int)
    df["age"] = pd.to_numeric(df.age, errors="coerce")
    for col, spec in [("spec_batter", "BATTER"), ("spec_allrounder", "ALL-ROUNDER"),
                      ("spec_keeper", "WICKETKEEPER"), ("spec_bowler", "BOWLER")]:
        df[col] = (df.specialism == spec).astype(int)
    # Rates need a minimum sample, otherwise one lucky over decides them. NaN = "not enough data",
    # which XGBoost handles natively (it learns which way to send missing values).
    df["bat_sr"] = np.where(df.bat_balls >= 30, 100 * df.bat_runs / df.bat_balls.clip(lower=1), np.nan)
    df["econ"] = np.where(df.bowl_balls >= 60, 6 * df.bowl_runs / df.bowl_balls.clip(lower=1), np.nan)
    df["death_econ"] = np.where(df.death_balls >= 30, 6 * df.death_runs / df.death_balls.clip(lower=1), np.nan)
    df["multiple"] = df.price_cr * 100 / df.base_price_lakh      # target for the price model
    return df


def build(con) -> pd.DataFrame:
    df = add_features(con, attach_results(load_lists(con)))
    return df[~df.ambiguous]


# ---------------------------------------------------------------- models
def train_classifier(train: pd.DataFrame) -> XGBClassifier:
    clf = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9,
                        colsample_bytree=0.9, eval_metric="logloss", random_state=7)
    clf.fit(train[FEATURES], train.sold)
    return clf


def train_price(train: pd.DataFrame):
    """Two price models on SOLD players only, target = log(multiple). Ridge needs no NaNs.

    The XGBoost one predicts the MEDIAN (objective reg:absoluteerror), not the mean: about 60% of
    sold players go at exactly their base price and a few go for 20-47x, so the mean is dragged up
    by bidding wars and is wrong for most players. The median is the typical outcome.
    """
    sold = train[train.sold == 1]
    y = np.log(sold.multiple)
    ridge = Ridge(alpha=3.0).fit(sold[FEATURES].fillna(0), y)
    xgb = XGBRegressor(objective="reg:absoluteerror", n_estimators=300, max_depth=2,
                       learning_rate=0.05, subsample=0.9, random_state=7).fit(sold[FEATURES], y)
    return ridge, xgb


def price_band(train: pd.DataFrame, use_ridge: bool):
    """How wrong the model is on an auction it has NOT seen: the middle half of its log errors.

    Leave-one-year-out: train on the other years, predict the held-out year, keep the errors.
    (Errors on its own training data would be too small, so the band would be too narrow.)
    """
    errors = []
    for year in sorted(train.auction_year.unique()):
        fit_on, held = train[train.auction_year != year], train[train.auction_year == year]
        ridge, xgb = train_price(fit_on)
        held = held[held.sold == 1]
        pred = ridge.predict(held[FEATURES].fillna(0)) if use_ridge else xgb.predict(held[FEATURES])
        errors.extend(np.log(held.multiple) - pred)
    return np.quantile(errors, [0.25, 0.75])


def evaluate(df: pd.DataFrame):
    train = df[df.auction_year.isin(TRAIN_YEARS)]
    test = df[df.auction_year == TEST_YEAR]
    print(f"\nTRAIN {TRAIN_YEARS}: {len(train)} listed, {int(train.sold.sum())} sold | "
          f"TEST {TEST_YEAR}: {len(test)} listed, {int(test.sold.sum())} sold\n")

    # ---- classifier
    clf = train_classifier(train)
    p = clf.predict_proba(test[FEATURES])[:, 1]
    pred = (p >= 0.5).astype(int)
    base_pred = test.is_capped.values                                     # baseline: capped sells
    print("SOLD/UNSOLD on", TEST_YEAR)
    print(f"  model     precision {precision_score(test.sold, pred, zero_division=0):.2f}  "
          f"recall {recall_score(test.sold, pred):.2f}  ROC AUC {roc_auc_score(test.sold, p):.2f}")
    print(f"  baseline  precision {precision_score(test.sold, base_pred, zero_division=0):.2f}  "
          f"recall {recall_score(test.sold, base_pred):.2f}  (every capped player sells)")
    tn, fp, fn, tp = confusion_matrix(test.sold, pred).ravel()
    print(f"  model said sold: {tp} right, {fp} wrong | model said unsold: {tn} right, {fn} wrong")

    # ---- price, sold players only
    ridge, xgb = train_price(train)
    sold = test[test.sold == 1]
    actual = sold.price_cr
    base_cr = sold.base_price_lakh / 100
    preds = {
        "baseline (sells at base)": base_cr,
        "ridge regression": base_cr * np.exp(ridge.predict(sold[FEATURES].fillna(0))),
        "xgboost regression": base_cr * np.exp(xgb.predict(sold[FEATURES])),
    }
    at_base = (sold.multiple <= 1.001).mean()
    print(f"\nPRICE on {TEST_YEAR} ({len(sold)} sold players; {at_base:.0%} of them went at base price)")
    print("  mean abs error = average miss in Rs crore | rank corr = does it order players right (1 = perfect)")
    for name, pr in preds.items():
        print(f"  {name:26} error {mean_absolute_error(actual, pr):5.2f} cr   "
              f"rank corr {spearmanr(pr, actual).correlation:.2f}")

    best = min(["ridge regression", "xgboost regression"],
               key=lambda k: mean_absolute_error(actual, preds[k]))
    lo, hi = price_band(train, best.startswith("ridge"))
    inside = ((actual >= preds[best] * np.exp(lo)) & (actual <= preds[best] * np.exp(hi))).mean()
    print(f"  price band check: {inside:.0%} of {TEST_YEAR} prices fell inside the predicted band "
          f"(it's built to hold about half)")
    show = sold.assign(predicted=preds[best].round(2)).sort_values("price_cr", ascending=False)
    print(f"\nBiggest {TEST_YEAR} buys vs {best}:")
    print(show[["player", "base_price_lakh", "price_cr", "predicted"]].head(12).to_string(index=False))

    imp = pd.Series(clf.feature_importances_, FEATURES).sort_values(ascending=False)
    print("\nWhat the classifier leans on most:", ", ".join(imp.head(6).index))
    return best


def save_predictions(con, df: pd.DataFrame, best: str):
    """Retrain on every finished auction, then price the 2027 pool into a DuckDB table."""
    past = df[df.auction_year.isin(TRAIN_YEARS + [TEST_YEAR])]
    pool = df[df.auction_year == PREDICT_YEAR].copy()
    clf = train_classifier(past)
    ridge, xgb = train_price(past)

    use_ridge = best.startswith("ridge")
    model = ridge if use_ridge else xgb
    log_mult = model.predict(pool[FEATURES].fillna(0) if use_ridge else pool[FEATURES])
    lo, hi = price_band(past, use_ridge)

    base_cr = pool.base_price_lakh / 100
    pool["p_sold"] = clf.predict_proba(pool[FEATURES])[:, 1].round(2)
    pool["price_cr"] = (base_cr * np.exp(log_mult)).clip(lower=base_cr).round(2)
    pool["band_low_cr"] = (base_cr * np.exp(log_mult + lo)).clip(lower=base_cr).round(2)
    pool["band_high_cr"] = (base_cr * np.exp(log_mult + hi)).clip(lower=base_cr).round(2)
    out = pool[["player", "p_sold", "price_cr", "band_low_cr", "band_high_cr"]]
    con.execute("CREATE OR REPLACE TABLE price_predictions AS SELECT * FROM out")
    print(f"\nSaved price_predictions for {len(out)} pool players ({best}). Top 10 by predicted price:")
    print(out.sort_values("price_cr", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    con = duckdb.connect(str(DB), read_only="--save" not in sys.argv)
    data = build(con)
    best_model = evaluate(data)
    if "--save" in sys.argv:
        save_predictions(con, data, best_model)
