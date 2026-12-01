import pandas as pd
import pytest

from nbarag.ingest import nba_stats as n


def row(**kw):
    base = dict(  # noqa: C408
                gameId="0022500001", gameDateTimeUTC="2025-10-22T00:30:00Z",
                gameDateEst="2025-10-21T00:00:00Z", gameStatus=3, gameStatusText="Final",
                homeTeam_teamId=1, awayTeam_teamId=2, homeTeam_score=110, awayTeam_score=100,
                isNeutral=False)
    return base | kw


def test_drops_preseason_allstar_and_tbd_teams():
    df = pd.DataFrame([row(), row(gameId="0012500001"), row(gameId="0032500001"),
                       row(gameId="0022500002", homeTeam_teamId=0)])
    assert list(n.build_games(df, "2025-26")["game_id"]) == ["0022500001"]


def test_eastern_date_and_utc_tipoff_are_kept_apart():
    g = n.build_games(pd.DataFrame([row()]), "2025-26").iloc[0]
    assert str(g["game_date"]) == "2025-10-21"
    assert g["tipoff_utc"] == pd.Timestamp("2025-10-22T00:30Z")


def test_unfinished_game_has_no_score_and_tbd_has_no_tipoff():
    df = pd.DataFrame([row(gameStatus=1, gameStatusText="TBD")])
    g = n.build_games(df, "2026-27").iloc[0]
    assert pd.isna(g["home_score"]) and pd.isna(g["tipoff_utc"])


def test_live_game_rows_are_dropped():
    games = pd.DataFrame({"game_id": ["a", "b"], "status": [3, 2]})
    kept = n.only_known(pd.DataFrame({"game_id": ["a", "b", "c"]}), games, "t")
    assert list(kept["game_id"]) == ["a"]


def test_cup_feed_adds_only_the_final(monkeypatch):
    feeds = {"regularseason": ["0022300001"], "ist": ["0022300001", "0062300001"]}

    def fake_fetch(name, season, call):
        return pd.DataFrame({"GAME_ID": feeds.get(name.split("_")[-1], [])})

    monkeypatch.setattr(n, "fetch", fake_fetch)
    out = n.fetch_logs("team", "2023-24", "Base")
    assert list(out["GAME_ID"]) == ["0022300001", "0062300001"]


def test_duplicate_rows_fail_loudly():
    base = pd.DataFrame({"GAME_ID": ["a", "a"], "TEAM_ID": [1, 1]})
    adv = pd.DataFrame({"GAME_ID": ["a"], "TEAM_ID": [1]} | {c: [0.0] for c in n.TEAM_ADV})
    with pytest.raises(pd.errors.MergeError):
        n.build_team_game(base, adv)
