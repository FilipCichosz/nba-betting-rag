"""Load modelling frames from Postgres."""

import pandas as pd

PLAYER_STATS = ["pts", "reb", "ast", "fg3m", "stl", "blk", "tov", "fga", "fta", "fg3a"]


def _read(conn, query: str, params=()) -> pd.DataFrame:
    cur = conn.execute(query, params)
    return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def load_frames(conn) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(player-games, team-games). Garbage rows with zero minutes are dropped."""
    stats = ", ".join(f"p.{s}" for s in PLAYER_STATS)
    pg = _read(conn, f"""
        SELECT p.game_id, p.player_id, p.team_id, g.season, g.game_type, g.tipoff_utc AS tipoff,
          (p.team_id = g.home_team_id) AS home,
          CASE WHEN p.team_id = g.home_team_id THEN g.away_team_id ELSE g.home_team_id END AS opp_id,
          p.minutes, p.usg_pct, {stats}
        FROM player_game p JOIN games g USING (game_id) WHERE p.minutes > 0""")
    tg = _read(conn, """
        SELECT t.game_id, t.team_id, g.tipoff_utc AS tipoff,
          CASE WHEN t.team_id = g.home_team_id THEN g.away_team_id ELSE g.home_team_id END AS opp_id,
          t.pace, t.off_rating, t.def_rating, t.pts, t.oreb + t.dreb AS reb, t.ast, t.fg3m, t.stl,
          t.blk, t.tov
        FROM team_game t JOIN games g USING (game_id)""")
    return _clean(pg), _clean(tg)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df["tipoff"] = pd.to_datetime(df["tipoff"], utc=True)
    num = [c for c in df if c not in ("game_id", "season", "game_type", "tipoff", "home")
           and not c.endswith("_id")]
    df[num] = df[num].astype(float)
    return df


def upcoming(conn, days: int = 2, recent_games: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Placeholder rows for unplayed games. Candidates: anyone who played in the team's last few
    games and whose latest appearance was for that team. Injuries are not considered here."""
    games = _read(conn, """
        SELECT game_id, season, game_type, tipoff_utc AS tipoff, home_team_id, away_team_id
        FROM games WHERE status = 1 AND tipoff_utc > now()
          AND tipoff_utc < now() + make_interval(days => %s)""", (days,))
    if games.empty:
        return games, games
    roster = _read(conn, """
        WITH last_team AS (
          SELECT DISTINCT ON (player_id) player_id, team_id, game_id
          FROM player_game JOIN games USING (game_id) ORDER BY player_id, tipoff_utc DESC),
        recent AS (
          SELECT team_id, game_id, row_number() OVER (PARTITION BY team_id ORDER BY tipoff_utc DESC) n
          FROM team_game JOIN games USING (game_id))
        SELECT l.player_id, l.team_id FROM last_team l
        JOIN recent r ON r.team_id = l.team_id AND r.game_id = l.game_id AND r.n <= %s""",
                   (recent_games,))
    sides = pd.concat([
        games.assign(team_id=games["home_team_id"], opp_id=games["away_team_id"], home=True),
        games.assign(team_id=games["away_team_id"], opp_id=games["home_team_id"], home=False),
    ]).drop(columns=["home_team_id", "away_team_id"])
    sides["tipoff"] = pd.to_datetime(sides["tipoff"], utc=True)
    return sides.merge(roster, on="team_id"), sides[["game_id", "team_id", "opp_id", "tipoff"]]
