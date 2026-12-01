"""Load NBA stats into Postgres. Usage: python -m nbarag.ingest.nba_stats [SEASON ...]

Finished seasons are fetched once and cached as parquet; the current season is refetched.
"""

import logging
import sys
import time
from collections.abc import Callable

import pandas as pd
from nba_api.stats.endpoints import playergamelogs, scheduleleaguev2, teamgamelogs

from ..config import CURRENT_SEASON, RAW, SEASONS
from ..db import connect, migrate, upsert

log = logging.getLogger("nba_stats")
PAUSE_S = 1.0
# gameId prefix -> type. Preseason (001) and All-Star (003) are deliberately dropped.
GAME_TYPES = {"002": "regular", "004": "playoffs", "005": "playin", "006": "cup_final"}
SEASON_TYPES = ["Regular Season", "Playoffs", "PlayIn", "IST"]
KEYS = ["GAME_ID", "TEAM_ID"]

BOX = ["PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "AST", "TOV", "STL",
       "BLK", "PF"]
TEAM_ADV = {"OFF_RATING": "off_rating", "DEF_RATING": "def_rating", "PACE": "pace", "POSS": "poss",
            "EFG_PCT": "efg_pct", "TS_PCT": "ts_pct", "OREB_PCT": "oreb_pct",
            "DREB_PCT": "dreb_pct", "TM_TOV_PCT": "tov_pct"}
PLAYER_ADV = {"USG_PCT": "usg_pct", "TS_PCT": "ts_pct", "EFG_PCT": "efg_pct", "AST_PCT": "ast_pct",
              "REB_PCT": "reb_pct", "OFF_RATING": "off_rating", "DEF_RATING": "def_rating",
              "PACE": "pace", "POSS": "poss", "PIE": "pie"}


def fetch(name: str, season: str, call: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    path = RAW / "nba" / season / f"{name}.parquet"
    if season != CURRENT_SEASON and path.exists():
        return pd.read_parquet(path)
    for attempt in range(4):
        try:
            df = call()
            break
        except Exception as e:  # nba_api leaks requests, JSON and KeyError failures alike
            if attempt == 3:
                raise
            log.warning("%s %s failed (%s), retrying", season, name, e)
            time.sleep(5 * 2**attempt)
    time.sleep(PAUSE_S)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def fetch_logs(kind: str, season: str, measure: str) -> pd.DataFrame:
    cls = playergamelogs.PlayerGameLogs if kind == "player" else teamgamelogs.TeamGameLogs
    parts = []
    for st in SEASON_TYPES:
        def call(st=st):
            return cls(
                season_nullable=season, season_type_nullable=st,
                measure_type_player_game_logs_nullable=measure, timeout=60,
            ).get_data_frames()[0]
        part = fetch(f"{kind}_{measure}_{st}".replace(" ", "").lower(), season, call)
        if st == "IST" and len(part):
            # The Cup feed repeats regular-season games; only the final (006) is unique to it.
            part = part[part["GAME_ID"].str.startswith("006")]
        if len(part):
            parts.append(part)
    if not parts:
        raise RuntimeError(f"no {kind} {measure} rows for {season}")
    return pd.concat(parts, ignore_index=True)


def to_int(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.assign(**{c: pd.to_numeric(df[c]).astype("Int64") for c in cols})


def build_games(sched: pd.DataFrame, season: str) -> pd.DataFrame:
    s = sched[sched["gameId"].str[:3].isin(GAME_TYPES)]
    # Playoff placeholders and Cup TBDs have team id 0 until teams are known.
    s = s[(s["homeTeam_teamId"] > 0) & (s["awayTeam_teamId"] > 0)]
    tip = pd.to_datetime(s["gameDateTimeUTC"], utc=True, errors="coerce")
    tbd = s["gameStatusText"].str.upper().str.contains("TBD", na=False)
    g = pd.DataFrame({
        "game_id": s["gameId"],
        "season": season,
        "game_type": s["gameId"].str[:3].map(GAME_TYPES),
        "game_date": pd.to_datetime(s["gameDateEst"]).dt.date,
        "tipoff_utc": tip.mask(tbd | (tip.dt.year < 2000)),
        "status": s["gameStatus"].astype(int),
        "home_team_id": s["homeTeam_teamId"], "away_team_id": s["awayTeam_teamId"],
        "home_score": s["homeTeam_score"], "away_score": s["awayTeam_score"],
        "neutral": s["isNeutral"].fillna(False).astype(bool),
    })
    g = to_int(g, ["home_score", "away_score"])
    g.loc[g["status"] != 3, ["home_score", "away_score"]] = pd.NA
    return g.drop_duplicates("game_id")


def build_team_game(base: pd.DataFrame, adv: pd.DataFrame) -> pd.DataFrame:
    m = base.merge(adv[KEYS + list(TEAM_ADV)], on=KEYS, how="left", validate="1:1")
    out = m[KEYS + BOX + list(TEAM_ADV)].rename(columns=TEAM_ADV).rename(columns=str.lower)
    out.insert(2, "won", m["WL"].map({"W": True, "L": False}))
    return to_int(out, [c.lower() for c in BOX])


def build_player_game(base: pd.DataFrame, adv: pd.DataFrame) -> pd.DataFrame:
    k = ["GAME_ID", "PLAYER_ID"]
    m = base.merge(adv[k + list(PLAYER_ADV)], on=k, how="left", validate="1:1")
    ints = BOX + ["REB", "PLUS_MINUS"]
    cols = k + ["TEAM_ID", "MIN"] + ints + list(PLAYER_ADV)
    out = m[cols].rename(columns=PLAYER_ADV | {"MIN": "minutes"}).rename(columns=str.lower)
    return to_int(out, [c.lower() for c in ints])


def only_known(df: pd.DataFrame, games: pd.DataFrame, what: str) -> pd.DataFrame:
    """Keep rows whose game is loaded and final, so no partial live lines are stored."""
    final = set(games.loc[games["status"] == 3, "game_id"])
    keep = df["game_id"].isin(final)
    if (~keep).any():
        log.warning("%s: dropped %d rows without a final game", what, (~keep).sum())
    return df[keep]


def load_season(conn, season: str) -> None:
    sched = fetch("schedule", season, lambda: scheduleleaguev2.ScheduleLeagueV2(
        season=season, timeout=60).get_data_frames()[0])
    tb, ta = fetch_logs("team", season, "Base"), fetch_logs("team", season, "Advanced")
    pb, pa = fetch_logs("player", season, "Base"), fetch_logs("player", season, "Advanced")

    games = build_games(sched, season)
    teams = (tb[["TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME"]].drop_duplicates("TEAM_ID")
             .set_axis(["team_id", "tricode", "name"], axis=1))
    players = (pb.sort_values("GAME_DATE")[["PLAYER_ID", "PLAYER_NAME"]]
               .drop_duplicates("PLAYER_ID", keep="last").set_axis(["player_id", "name"], axis=1))
    unknown = ~(games["home_team_id"].isin(teams["team_id"])
                & games["away_team_id"].isin(teams["team_id"]))
    if unknown.any():
        log.warning("%s: dropped %d games with non-NBA teams", season, unknown.sum())
        games = games[~unknown]

    tg = only_known(build_team_game(tb, ta), games, f"{season} team_game")
    pg = only_known(build_player_game(pb, pa), games, f"{season} player_game")
    with conn.transaction():
        upsert(conn, "teams", teams, ["team_id"])
        upsert(conn, "players", players, ["player_id"])
        upsert(conn, "games", games, ["game_id"])
        upsert(conn, "team_game", tg, ["game_id", "team_id"])
        upsert(conn, "player_game", pg, ["game_id", "player_id"])
    log.info("%s: %d games, %d team rows, %d player rows", season, len(games), len(tg), len(pg))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with connect() as conn:
        migrate(conn)
        for season in sys.argv[1:] or SEASONS:
            load_season(conn, season)


if __name__ == "__main__":
    main()
