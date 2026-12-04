"""Today's player props next to the model. Usage:
  python -m nbarag.model.slate [--date YYYY-MM-DD] [--min-edge 0.03] [--top 25] [--no-news]

Needs: today's schedule (nba_stats 2026-27) and projections (predict 1). Fetches the current
ESPN prop lines live, then for each prop:
  model_p  P(over) from the projection (negative binomial, pushes excluded)
  book_p   bookmaker's fair P(over), margin removed
  cal_p    book_p moved toward model_p by the weight learned on past closing lines, per market
  ev       expected profit per unit at the offered price, using cal_p
Writes data/slates/<date>.csv. Analysis only: the holdout showed no edge against closing lines.
"""

import argparse
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from ..config import ROOT
from ..db import connect
from ..ingest import espn_fetch as ef
from ..ingest.espn_load import parse_props
from . import dist
from .data import _read
from .evaluate import BOOKS, MIN_CAL, load_props, logit, newton, with_probs
from .train import OUT

log = logging.getLogger("slate")
ET = "America/New_York"


CAL_CACHE = ROOT / "data" / "calibration.json"


def calibration(conn) -> dict[str, tuple[float, float]]:
    """Per market (a, b): logit cal = logit book + a + b * (logit model - logit book), fitted on
    every past closing line with a result. Thin markets borrow the all-market fit.
    Cached in data/calibration.json until train.py rewrites the projections file."""
    stamp = OUT.stat().st_mtime
    if CAL_CACHE.exists():
        cached = json.loads(CAL_CACHE.read_text())
        if cached["stamp"] == stamp:
            return {k: tuple(v) for k, v in cached["cal"].items()}
    out = _fit_calibration(conn)
    CAL_CACHE.write_text(json.dumps({"stamp": stamp, "cal": out}))
    return out


def _fit_calibration(conn) -> dict[str, tuple[float, float]]:
    pr = pd.read_parquet(OUT, columns=["game_id", "player_id", "market", "mu", "alpha", "y"])
    d = with_probs(pr, load_props(conn))
    d = d[d["close_ok"] & (d["y"] != d["close_line"])]
    base = logit(d["close_q"].to_numpy())
    gap = logit(d["close_p"].to_numpy()) - base
    y = (d["y"] > d["close_line"]).to_numpy(float)

    def fit(m):
        return tuple(float(x) for x in newton(base[m], [np.ones(m.sum()), gap[m]], y[m]))

    out = {"ALL": fit(np.ones(len(d), bool))}
    for mk in d["market"].unique():
        m = (d["market"] == mk).to_numpy()
        out[mk] = fit(m) if m.sum() >= MIN_CAL else out["ALL"]
    return out


def todays_games(conn, day: str) -> pd.DataFrame:
    return _read(conn, """
        SELECT g.game_id, g.tipoff_utc AS tipoff, h.tricode AS home, a.tricode AS away
        FROM games g JOIN teams h ON h.team_id = g.home_team_id
        JOIN teams a ON a.team_id = g.away_team_id
        WHERE g.game_date = %s AND g.tipoff_utc > now()""", (day,))


def current_props(conn, games: pd.DataFrame, day: str) -> pd.DataFrame:
    events = ef.day_events(day)
    players = {str(a): int(p) for a, p in conn.execute(
        "SELECT athlete_id, player_id FROM espn_athletes WHERE player_id IS NOT NULL")}
    todo = [(g.game_id, g.tipoff, events.get((g.home, g.away))) for g in games.itertuples()]
    missing = [gid for gid, _, eid in todo if eid is None]
    if missing:
        log.warning("no ESPN event for %s", missing)
    todo = [t for t in todo if t[2]]
    with ThreadPoolExecutor(ef.WORKERS) as pool:
        raw = list(pool.map(lambda t: ef.fetch_event(t[2])["props"], todo))
    stats, rows = Counter(), []
    for (gid, tip, _), props in zip(todo, raw, strict=True):
        rows += parse_props(gid, props, tip.to_pydatetime(), players, stats)
    p = pd.DataFrame(rows)
    if p.empty:
        return p
    p = p[p["phase"] == "last"]
    rank = p["provider_id"].map({b: i for i, b in enumerate(BOOKS)}).fillna(len(BOOKS))
    return (p.assign(rank=rank).sort_values("rank")
            .drop_duplicates(["game_id", "player_id", "market"]).drop(columns="rank"))


def score(props: pd.DataFrame, proj: pd.DataFrame, cal: dict) -> pd.DataFrame:
    d = props.merge(proj, on=["game_id", "player_id", "market"])
    d["model_p"] = dist.prob_over(d["mu"], d["alpha"], d["line"])
    d["book_p"] = dist.devig(d["over_price"], d["under_price"])
    ab = np.array([cal.get(m, cal["ALL"]) for m in d["market"]])
    base = logit(d["book_p"].to_numpy())
    z = base + ab[:, 0] + ab[:, 1] * (logit(d["model_p"].to_numpy()) - base)
    d["cal_p"] = 1 / (1 + np.exp(-z))
    ev_over = d["cal_p"] * d["over_price"] - 1
    ev_under = (1 - d["cal_p"]) * d["under_price"] - 1
    d["pick"] = np.where(ev_over >= ev_under, "over", "under")
    d["ev"] = np.maximum(ev_over, ev_under)
    return d.sort_values("ev", ascending=False)


def news(conn, names: list[str], as_of: datetime) -> dict[str, list[str]]:
    """Latest injury headlines per player from the corpus (run news_fetch + corpus first)."""
    from ..rag import search as s

    ents, out = s.Entities(conn), {}
    for name in names:
        _, pids = ents.find(name)
        f = s.Filters(as_of, player_ids=pids or None, since=as_of - timedelta(days=4))
        hits = s.search(conn, f"{name} injury status", f, mode="keyword", k=20)
        out[name] = list(dict.fromkeys(h.context for h in hits))[:2]
    return out


class SlateError(RuntimeError):
    """A step the user has to run first, or lines that do not exist yet."""


def path_for(day: str):
    return ROOT / "data" / "slates" / f"{day}.csv"


def build(conn, day: str) -> pd.DataFrame:
    """Score every prop for `day`'s remaining games and save the CSV. Raises SlateError."""
    games = todays_games(conn, day)
    if games.empty:
        raise SlateError(f"no games left on {day} (refresh the schedule: nba_stats 2026-27)")
    proj = _read(conn, """
        SELECT DISTINCT ON (pr.game_id, pr.player_id, pr.market) pr.game_id, pr.player_id,
          pr.market, pr.mu, pr.alpha, pr.minutes, p.name, t.tricode AS team
        FROM projections pr JOIN players p USING (player_id) JOIN teams t USING (team_id)
        WHERE pr.game_id = ANY(%s) ORDER BY pr.game_id, pr.player_id, pr.market,
          pr.created_at DESC""", (list(games["game_id"]),))
    if proj.empty:
        raise SlateError(f"no projections for {day}: run python -m nbarag.model.predict 1")
    props = current_props(conn, games, day)
    if props.empty:
        raise SlateError(f"ESPN has no prop lines yet for {day}; try closer to tip-off")
    d = score(props, proj, calibration(conn))
    d["fetched_at"] = pd.Timestamp.now("UTC")
    out = path_for(day)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False, encoding="utf-8-sig")  # opens cleanly in Excel
    log.info("%d games, %d props matched to projections. Saved %s", len(games), len(d), out)
    return d


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=pd.Timestamp.now(ET).strftime("%Y-%m-%d"))
    ap.add_argument("--min-edge", type=float, default=0.03)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--no-news", action="store_true")
    a = ap.parse_args()
    with connect() as conn:
        try:
            d = build(conn, a.date)
        except SlateError as e:
            log.info("%s", e)
            return
        picks = d[d["ev"] >= a.min_edge].head(a.top)
        log.info("%d at EV >= %.0f%%", (d["ev"] >= a.min_edge).sum(), 100 * a.min_edge)
        show = picks.assign(
            odds=np.where(picks["pick"] == "over", picks["over_price"], picks["under_price"]),
            **{c: picks[c].round(2) for c in ("mu", "minutes")},
            **{c: (100 * picks[c]).round(1) for c in ("model_p", "book_p", "cal_p", "ev")})
        cols = ["name", "team", "market", "line", "pick", "odds", "mu", "minutes", "model_p",
                "book_p", "cal_p", "ev"]
        print(show[cols].to_string(index=False))
        if not a.no_news and not picks.empty:
            print("\nLatest injury headlines (last 4 days, check before betting):")
            for name, heads in news(conn, list(dict.fromkeys(picks["name"])),
                                    datetime.now(UTC)).items():
                print(f"  {name}: " + (" || ".join(heads) if heads else "none found"))


if __name__ == "__main__":
    main()
