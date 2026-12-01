"""Project games starting in the next N days. Usage: python -m nbarag.model.predict [DAYS]

Needs data/projections.parquet (from train.py) to set the spread of outcomes.
"""

import logging
import sys

import pandas as pd

from ..db import connect, migrate, upsert
from . import data, dist
from .features import MARKETS, build
from .train import (
    OUT,
    fit_market,
    fit_minutes,
    minutes_cv,
    predict_market,
    predict_minutes,
    walk_minutes,
)

log = logging.getLogger("predict")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    oos = pd.read_parquet(OUT, columns=["market", "tipoff", "y", "mu", "cv"])
    with connect() as conn:
        migrate(conn)
        pg, tg = data.load_frames(conn)
        new_pg, new_tg = data.upcoming(conn, days)
        if new_pg.empty:
            log.info("no games in the next %d days", days)
            return
        # Only each team's next game: form after that is not known yet.
        first = new_tg.sort_values("tipoff").drop_duplicates("team_id")
        new_pg = new_pg.merge(first[["game_id", "team_id"]], on=["game_id", "team_id"])
        d = build(pd.concat([pg, new_pg]), pd.concat([tg, new_tg]))
        future = d["minutes"].isna()
        past, now = d[~future].copy(), d[future].copy()
        past["min_pred"] = walk_minutes(past)
        now["min_pred"] = predict_minutes(fit_minutes(past), now)
        rows = []
        for m in MARKETS:
            o = oos[oos["market"] == m].sort_values("tipoff")
            theta = dist.fit_dispersion(o["y"], o["mu"], o["cv"])
            mu = predict_market(fit_market(past, m), now, m)
            rows.append(now[["game_id", "player_id", "team_id"]].assign(
                market=m, minutes=now["min_pred"], mu=mu,
                alpha=dist.alpha_of(theta, mu, minutes_cv(now)), created_at=pd.Timestamp.now("UTC")))
        out = pd.concat(rows)
        upsert(conn, "projections", out, ["game_id", "player_id", "market"])
        conn.commit()
        log.info("projected %d players in %d games", now["player_id"].nunique(),
                 now["game_id"].nunique())


if __name__ == "__main__":
    main()
