"""Walk-forward projections. Usage: python -m nbarag.model.train

Each calendar month is predicted by models trained only on games before that month:
  1. minutes model -> min_pred
  2. per market: Poisson model with offset log(min_pred * per-minute rate)
  3. negative binomial dispersion fitted on earlier out-of-sample predictions
Hyperparameters are fixed in advance, not tuned. Output: data/projections.parquet
"""

import logging
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..config import ROOT
from ..db import connect
from . import data, dist
from .features import COMMON, MARKETS, MINUTES_FEATURES, build, market_features

log = logging.getLogger("train")
OUT = ROOT / "data" / "projections.parquet"
MARKET_START = "2022-10"  # first predicted month; 2021-22 is training only
MIN_OOS = 5_000  # out-of-sample rows needed before dispersion is fitted
KEEP = ["game_id", "player_id", "season", "game_type", "tipoff", "minutes", "min_pred",
        "min_ewm10", "min_season", "rest", "season_games"]
PARAMS = {"learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 200,
          "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambda_l2": 5.0, "verbosity": -1, "seed": 7, "num_threads": 8,
          "deterministic": True, "force_row_wise": True}
ROUNDS = 300


def month_of(d: pd.DataFrame) -> pd.Series:
    return d["tipoff"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m")


def fit_minutes(train: pd.DataFrame) -> lgb.Booster:
    ds = lgb.Dataset(train[MINUTES_FEATURES], train["minutes"])
    return lgb.train(PARAMS | {"objective": "l2"}, ds, ROUNDS)


def minutes_fallback(d: pd.DataFrame) -> pd.Series:
    return d["min_ewm10"].fillna(12.0)


def predict_minutes(model: lgb.Booster | None, d: pd.DataFrame) -> np.ndarray:
    raw = minutes_fallback(d) if model is None else model.predict(d[MINUTES_FEATURES])
    return np.clip(raw, 1.0, 44.0)


def walk_minutes(d: pd.DataFrame) -> np.ndarray:
    """Honest minutes for every row, so later stages train on realistic inputs."""
    months, out = month_of(d), np.empty(len(d))
    for m in sorted(months.unique()):
        now, past = (months == m).to_numpy(), (months < m).to_numpy()
        model = fit_minutes(d[past]) if past.sum() > 3_000 else None
        out[now] = predict_minutes(model, d[now])
    return out


def offset(d: pd.DataFrame, market: str) -> np.ndarray:
    return np.log(np.clip(d["min_pred"] * d[f"{market}_slow"], 0.01, None)).to_numpy()


def fit_market(train: pd.DataFrame, market: str) -> lgb.Booster:
    ds = lgb.Dataset(train[market_features(market)], train[market],
                     init_score=offset(train, market))
    return lgb.train(PARAMS | {"objective": "poisson"}, ds, ROUNDS)


def predict_market(model: lgb.Booster, d: pd.DataFrame, market: str) -> np.ndarray:
    # LightGBM leaves init_score out of its predictions, so the offset is added back here.
    raw = model.predict(d[market_features(market)], raw_score=True)
    return np.exp(raw + offset(d, market))


def minutes_cv(d: pd.DataFrame) -> np.ndarray:
    return (d["min_std10"].fillna(6.0) / d["min_pred"]).clip(0.03, 1.5).to_numpy()


def walk_market(d: pd.DataFrame, market: str) -> pd.DataFrame:
    months = month_of(d)
    parts = []
    for m in sorted(x for x in months.unique() if x >= MARKET_START):
        now, past = d[(months == m).to_numpy()], d[(months < m).to_numpy()]
        p = now[KEEP].copy()
        p["mu"] = predict_market(fit_market(past, market), now, market)
        p["cv"], p["y"], p["alpha"] = minutes_cv(now), now[market], np.nan
        p["mu_rate"] = now["min_ewm10"] * now[f"{market}_slow"]
        if parts and sum(map(len, parts)) >= MIN_OOS:
            seen = pd.concat(parts)
            theta = dist.fit_dispersion(seen["y"], seen["mu"], seen["cv"])
            p["alpha"] = dist.alpha_of(theta, p["mu"].to_numpy(), p["cv"].to_numpy())
        parts.append(p)
    return pd.concat(parts).assign(market=market)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with connect() as conn:
        pg, tg = data.load_frames(conn)
    d = build(pg, tg)
    d["min_pred"] = walk_minutes(d)
    log.info("minutes done, %d features", len(COMMON))
    parts = []
    for market in MARKETS:
        t = time.time()
        parts.append(walk_market(d, market))
        log.info("%s done in %.0fs", market, time.time() - t)
    pd.concat(parts).to_parquet(OUT)
    log.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
