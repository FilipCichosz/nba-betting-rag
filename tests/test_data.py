"""Invariants of the loaded data. Run with: pytest -m db"""

import pytest

from nbarag.db import connect

pytestmark = pytest.mark.db
CHECKS = {
    "final game without exactly two team rows": """
        SELECT count(*) FROM games g WHERE status=3 AND 2 <>
          (SELECT count(*) FROM team_game t WHERE t.game_id=g.game_id)""",
    "schedule score differs from box score": """
        SELECT count(*) FROM games g JOIN team_game h ON h.game_id=g.game_id
          AND h.team_id=g.home_team_id JOIN team_game a ON a.game_id=g.game_id
          AND a.team_id=g.away_team_id WHERE h.pts<>g.home_score OR a.pts<>g.away_score""",
    "player points do not sum to team points": """
        SELECT count(*) FROM (SELECT 1 FROM team_game t JOIN player_game p USING (game_id, team_id)
          GROUP BY game_id, team_id, t.pts HAVING sum(p.pts)<>t.pts) x""",
    "tip-off on a different Eastern date": """
        SELECT count(*) FROM games
          WHERE (tipoff_utc AT TIME ZONE 'America/New_York')::date <> game_date""",
    "placeholder-looking midnight tip-off": """
        SELECT count(*) FROM games
          WHERE extract(hour FROM tipoff_utc AT TIME ZONE 'America/New_York') < 9""",
    "past season without 1230 regular games": """
        SELECT count(*) FROM (SELECT season FROM games WHERE game_type='regular'
          AND season < '2026-27' GROUP BY season HAVING count(*)<>1230) x""",
}


@pytest.fixture(scope="module")
def conn():
    with connect() as c:
        yield c


@pytest.mark.parametrize("name", CHECKS)
def test_no_violations(conn, name):
    assert conn.execute(CHECKS[name]).fetchone()[0] == 0, name


def test_tables_are_not_empty(conn):
    assert conn.execute("SELECT count(*) FROM player_game").fetchone()[0] > 140_000
