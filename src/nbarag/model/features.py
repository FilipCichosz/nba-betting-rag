"""Features known before tip-off. Every rolling value is shifted one game, so a row never sees
its own result. Rows with minutes = NaN are upcoming games and get features the same way."""

import numpy as np
import pandas as pd

BASE = ["pts", "reb", "ast", "fg3m", "stl", "blk", "tov"]
COMBOS = {"pts_reb": ["pts", "reb"], "pts_ast": ["pts", "ast"], "reb_ast": ["reb", "ast"],
          "pts_reb_ast": ["pts", "reb", "ast"], "stl_blk": ["stl", "blk"]}
MARKETS = {m: [m] for m in BASE} | COMBOS
VOLUME = ["fga", "fta", "fg3a"]
FAST, SLOW = 8, 40  # half-lives in games
SHRINK_MIN = 60  # minutes of league-average play added to every rate
TEAM = ["pace", "off_rating", "def_rating"]

MINUTES_FEATURES = [
    "min_last", "min_ewm3", "min_ewm10", "min_season", "min_std10", "start_share", "season_games",
    "career_games", "rest", "games_7d", "home", "playoff", "new_team", "usg", "team_pace",
    "opp_pace", "rating_gap", "season_day",
]
COMMON = MINUTES_FEATURES + ["min_pred", "team_off_rating", "opp_def_rating"]


def market_features(market: str) -> list[str]:
    parts = MARKETS[market]
    cols = [f"{s}_{k}" for s in dict.fromkeys([market, *parts]) for k in ("fast", "slow")]
    cols += [f"opp_allow_{s}" for s in parts]
    if {"pts", "fg3m"} & set(parts):
        cols += [f"{v}_slow" for v in VOLUME]
    return COMMON + cols


def _ewm(g, halflife: float) -> pd.Series:
    """Per-group exponentially weighted mean of the previous rows only."""
    return g.transform(lambda s: s.shift().ewm(halflife=halflife, ignore_na=True).mean())


def team_features(tg: pd.DataFrame) -> pd.DataFrame:
    """tg: one row per team-game with own stats, opp_id, tipoff. Stats are NaN for future games."""
    t = tg.sort_values(["tipoff", "game_id"]).reset_index(drop=True)
    other = t[["game_id", "team_id", *BASE]].rename(
        columns={"team_id": "opp_id"} | {s: f"allow_{s}" for s in BASE})
    t = t.merge(other, on=["game_id", "opp_id"], how="left", validate="1:1")
    g = t.groupby("team_id", sort=False)
    out = t[["game_id", "team_id"]].copy()
    for c in TEAM + [f"allow_{s}" for s in BASE]:
        out[c] = _ewm(g[c], 12)
    return out


def build(pg: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """pg: one row per player-game (game_id, player_id, team_id, opp_id, season, game_type, tipoff,
    home, minutes, usg_pct, stats). Returns pg plus feature columns."""
    d = pg.sort_values(["tipoff", "game_id", "player_id"]).reset_index(drop=True)
    for m, parts in COMBOS.items():
        d[m] = d[parts].sum(axis=1, skipna=False)
    g = d.groupby("player_id", sort=False)
    gs = d.groupby(["player_id", "season"], sort=False)

    d["min_last"] = g["minutes"].shift()
    d["min_ewm3"] = _ewm(g["minutes"], 3)
    d["min_ewm10"] = _ewm(g["minutes"], 10)
    d["min_season"] = gs["minutes"].transform(lambda s: s.shift().expanding().mean())
    d["min_std10"] = g["minutes"].transform(lambda s: s.shift().rolling(10, min_periods=3).std())
    d["_heavy"] = (d["minutes"] >= 24).astype(float).where(d["minutes"].notna())
    d["start_share"] = _ewm(d.groupby("player_id", sort=False)["_heavy"], 5)
    d["season_games"] = gs.cumcount()
    d["career_games"] = g.cumcount()
    d["usg"] = _ewm(g["usg_pct"], 15)
    prev = g["tipoff"].shift()
    d["rest"] = ((d["tipoff"] - prev).dt.total_seconds() / 86400).clip(upper=15)
    hours = d["tipoff"].dt.tz_convert("UTC").dt.tz_localize(None)
    d["_h"] = hours.to_numpy().astype("datetime64[s]").astype("int64")
    d["games_7d"] = d.groupby("player_id", sort=False)["_h"].transform(
        lambda s: np.arange(len(s)) - np.searchsorted(s.to_numpy(), s.to_numpy() - 7 * 86400))
    d["playoff"] = d["game_type"].isin(["playoffs", "playin"]).astype(int)
    d["new_team"] = (g["team_id"].shift().notna() & (g["team_id"].shift() != d["team_id"])
                     ).astype(int)
    # Days into the season from the calendar, not from the data, so it needs no lookahead.
    start = pd.to_datetime(d["season"].str[:4] + "-10-15", utc=True)
    d["season_day"] = (d["tipoff"] - start).dt.days
    d["home"] = d["home"].astype(int)

    # League per-minute rates from earlier days only.
    day = d["tipoff"].dt.tz_convert("America/New_York").dt.normalize()
    stats = [*MARKETS, *VOLUME]
    daily = d.groupby(day)[[*stats, "minutes"]].sum().shift().ewm(halflife=60).mean()
    for s in stats:
        league = day.map(daily[s] / daily["minutes"])
        for name, hl in (("fast", FAST), ("slow", SLOW)):
            # Sums with the same decay, so short stints do not get the weight of full games.
            w = g[s].transform(lambda x, hl=hl: x.shift().fillna(0).ewm(
                halflife=hl, adjust=False, min_periods=1).mean())
            m = g["minutes"].transform(lambda x, hl=hl: x.shift().fillna(0).ewm(
                halflife=hl, adjust=False, min_periods=1).mean())
            # adjust=False means are decayed sums times (1 - decay); undo it to get minutes.
            k = 1 - 0.5 ** (1 / hl)
            d[f"{s}_{name}"] = (w / k + SHRINK_MIN * league) / (m / k + SHRINK_MIN)

    tf = team_features(tg)
    own = tf.rename(columns={c: f"team_{c}" for c in TEAM})[
        ["game_id", "team_id", *[f"team_{c}" for c in TEAM]]]
    opp = tf.rename(columns={"team_id": "opp_id"} | {c: f"opp_{c}" for c in TEAM}
                    | {f"allow_{s}": f"opp_allow_{s}" for s in BASE})
    d = d.merge(own, on=["game_id", "team_id"], how="left", validate="m:1")
    d = d.merge(opp, on=["game_id", "opp_id"], how="left", validate="m:1")
    d["rating_gap"] = (d["team_off_rating"] - d["team_def_rating"]
                       - d["opp_off_rating"] + d["opp_def_rating"])
    return d.drop(columns=["_heavy", "_h"])
