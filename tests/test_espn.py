from collections import Counter

import pandas as pd
import pytest

from nbarag.ingest import espn_load as e

TIP = pd.Timestamp("2026-01-15T19:00Z")


def item(amer, line="20.5", side=None, upd="2026-01-15T18:00Z", aid="7", market="Total Points"):
    return {
        "athlete": {"$ref": f"http://x/athletes/{aid}?lang=en"},
        "type": {"name": market},
        "odds": {"american": {"open": amer, "value": amer},
                 "total": {"open": line, "value": line}},
        "current": {side: {}} if side else {},
        "lastUpdated": upd,
    }


def parse(items, pid="58"):
    return e.parse_props("g", {pid: items}, TIP, {"7": 1}, Counter())


@pytest.mark.parametrize(("text", "dec"), [
    ("-110", 1.9091), ("+150", 2.5), ("Even", 2.0), ("EVEN", 2.0), ("OFF", None),
    (None, None), ("50", None)])
def test_price(text, dec):
    assert e.price(text) == dec


@pytest.mark.parametrize(("a", "b"), [
    ("Luka Dončić", "Luka Doncic"), ("Jimmy Butler III", "Jimmy Butler"),
    ("P.J. Washington", "PJ Washington"), ("Shai Gilgeous-Alexander", "Shai Gilgeous Alexander")])
def test_names_match(a, b):
    assert e.norm_name(a) == e.norm_name(b)


def test_labels_beat_item_order():
    rows = parse([item("-105", side="under"), item("-125", side="over")])
    assert rows[0]["over_price"] == 1.8
    assert rows[0]["side_source"] == "label"


def test_unlabelled_pair_uses_order_only_for_the_verified_book():
    pair = [item("-125"), item("-105")]
    assert parse(pair, pid="58") == []
    rows = parse(pair, pid="100")
    assert rows[0]["over_price"] == 1.8
    assert rows[0]["side_source"] == "order"


def test_pregame_flag_uses_the_later_of_both_sides():
    late = item("-110", side="under", upd="2026-01-15T19:30Z")
    rows = {r["phase"]: r for r in parse([item("-110", side="over"), late])}
    assert rows["last"]["pregame"] is False
    assert rows["open"]["pregame"] is None


def test_alternate_lines_keep_the_most_even_market():
    rows = parse([item("-300", "15.5", "over"), item("+220", "15.5", "under"),
                  item("-110", "20.5", "over"), item("-110", "20.5", "under")])
    assert {r["line"] for r in rows} == {20.5}


def test_impossible_prices_are_dropped():
    assert parse([item("+200", side="over"), item("+200", side="under")]) == []


def odds(name="DraftKings", over="-110"):
    side = {"pointSpread": {"american": "-5.5"}, "spread": {"american": "-110"},
            "moneyLine": {"american": "-200"}}
    away = side | {"moneyLine": {"american": "+170"}}
    return {"provider": {"id": "1", "name": name},
            "close": {"total": {"american": "220.5"}, "over": {"american": over},
                      "under": {"american": "-110"}},
            "homeTeamOdds": {"close": side}, "awayTeamOdds": {"close": away}}


def test_game_odds_skip_live_and_model_feeds():
    rows = e.parse_game_odds("g", [odds(), odds("ESPN Bet - Live Odds"), odds("accuscore")])
    assert [r["provider"] for r in rows] == ["DraftKings"]
    assert rows[0]["home_spread"] == -5.5


def test_broken_total_is_blanked_but_spread_is_kept():
    row = e.parse_game_odds("g", [odds(over="OFF")])[0]
    assert row["total"] is None
    assert row["home_spread"] == -5.5


def test_ambiguous_name_in_one_game_is_not_mapped():
    files = {"g": {"summary": {"players": [{"statistics": [{"athletes": [
        {"athlete": {"id": "7", "displayName": "John Smith"}}]}]}]}}}
    assert e.map_athletes(files, {"g": {"john smith": {1, 2}}})["player_id"].isna().all()
    assert e.map_athletes(files, {"g": {"john smith": {1}}})["player_id"].tolist() == [1]
