from datetime import datetime

import pandas as pd
import pytest

from nbarag.model import slate
from nbarag.rag import evaluate as ev
from nbarag.rag import search as s


def test_metrics_on_a_known_ranking():
    m = ev.metrics(["a", "x", "b", "y"], {"a", "b"})
    assert m["hit@5"] == 1 and m["mrr"] == 1 and m["recall@10"] == 1
    assert m["ndcg"] == pytest.approx((1 + 1 / 2) / (1 + 1 / 1.5849625007))
    assert ev.metrics(["x"] * 3, {"a"})["mrr"] == 0


def test_doc_ranking_keeps_each_documents_best_chunk():
    hits = [s.Hit("d1#2", 0), s.Hit("d2#0", 0), s.Hit("d1#0", 0)]
    assert ev.doc_ranking(hits) == ["d1", "d2"]


def test_decay_halves_each_half_life_and_is_off_by_default():
    assert s.decay(4, 2) == pytest.approx(0.25)
    assert s.decay(400, None) == 1.0 and s.decay(-1, 2) == 1.0


def test_slate_ev_uses_the_calibrated_probability():
    props = pd.DataFrame({"game_id": ["g"], "player_id": [1], "market": ["pts"], "line": [20.5],
                          "over_price": [1.91], "under_price": [1.91]})
    proj = pd.DataFrame({"game_id": ["g"], "player_id": [1], "market": ["pts"], "mu": [24.0],
                         "alpha": [0.05]})
    none = slate.score(props, proj, {"ALL": (0.0, 0.0)}).iloc[0]
    assert none["cal_p"] == pytest.approx(0.5) and none["ev"] < 0  # weight 0: the book's price
    full = slate.score(props, proj, {"ALL": (0.0, 1.0)}).iloc[0]
    assert full["cal_p"] == pytest.approx(full["model_p"]) and full["pick"] == "over"


@pytest.mark.db
def test_entities_find_teams_and_players():
    from nbarag.db import connect

    with connect() as conn:
        e = s.Entities(conn)
        teams, players = e.find("Trail Blazers at New York tonight")
        tri = dict(conn.execute("SELECT team_id, tricode FROM teams").fetchall())
        assert {tri[t] for t in teams} == {"POR", "NYK"} and players == []
        assert e.find("Nikola Jokic injury")[1] == [203999]
        assert e.find("Los Angeles tonight") == ([], [])  # two LA teams: ambiguous


@pytest.mark.db
def test_eval_labels_were_available_at_question_time():
    from nbarag.db import connect
    from nbarag.rag.evalset import load

    qs = load()
    with connect() as conn:
        when = dict(conn.execute("SELECT doc_id, available_at FROM documents").fetchall())
    assert len(qs) >= 150
    assert all(when[d] <= datetime.fromisoformat(q["as_of"]) for q in qs for d in q["relevant"])
