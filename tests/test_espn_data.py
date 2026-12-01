"""Invariants of the loaded ESPN data. Run with: pytest -m db"""

import pytest

from nbarag.db import connect

pytestmark = pytest.mark.db

POINTS = """
    SELECT g.season, l.provider_id, l.line, pg.pts AS y, l.side_source,
      (1/l.over_price)/(1/l.over_price+1/l.under_price) AS q
    FROM player_props l JOIN player_game pg USING (game_id, player_id) JOIN games g USING (game_id)
    WHERE l.phase='last' AND l.market='pts'"""


@pytest.fixture(scope="module")
def conn():
    with connect() as c:
        yield c


def test_every_final_game_has_an_espn_event(conn):
    assert conn.execute("""SELECT count(*) FROM games g WHERE status=3 AND season>='2023-24'
        AND NOT EXISTS (SELECT 1 FROM espn_events e WHERE e.game_id=g.game_id)
        AND g.game_date < (SELECT max(game_date) FROM games JOIN espn_events USING (game_id))
        """).fetchone()[0] == 0


def test_closing_spread_coverage(conn):
    share = conn.execute("""SELECT avg((EXISTS (SELECT 1 FROM game_odds o WHERE o.game_id=e.game_id
        AND phase='close' AND home_spread IS NOT NULL))::int) FROM espn_events e""").fetchone()[0]
    assert share > 0.99


def test_spread_sign_means_home_handicap(conn):
    r = conn.execute("""SELECT corr(home_spread, away_score-home_score) FROM game_odds
        JOIN games USING (game_id) WHERE phase='close'""").fetchone()[0]
    assert r > 0.35


def test_last_lines_do_not_know_the_result(conn):
    """In-play lines converge on the final score; pre-game ones land within 0.5 ~14% of the time."""
    rows = conn.execute(f"""SELECT season, provider_id, avg((abs(y-line)<=0.5)::int), corr(line, y)
        FROM ({POINTS}) x GROUP BY 1, 2 HAVING count(*) > 500""").fetchall()
    assert rows
    for season, book, within, corr in rows:
        assert within < 0.18, (season, book)
        assert corr < 0.80, (season, book)


def test_unlabelled_sides_are_the_right_way_round(conn):
    r = conn.execute(f"""SELECT corr(q, (y>line)::int) FROM ({POINTS}) x
        WHERE side_source='order'""").fetchone()[0]
    assert r > 0.03


def test_absent_players_have_no_box_score(conn):
    assert conn.execute("""SELECT count(*) FROM player_absences
        JOIN player_game USING (game_id, player_id)""").fetchone()[0] == 0
