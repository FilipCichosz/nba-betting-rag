from datetime import UTC, datetime

import pytest

from nbarag.agent import llm
from nbarag.agent.agent import Agent


class FakeLLM:
    """Plays back scripted model turns and records what it was sent."""

    last_model = "fake"

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    def turn(self, contents, system, tools):
        self.seen.append(list(contents))
        return self.turns.pop(0)


def call(tool, **args):
    return {"role": "model", "parts": [{"functionCall": {"name": tool, "args": args}}]}


def say(text):
    return {"role": "model", "parts": [{"text": text}]}


def test_parts_helpers_skip_thoughts():
    c = {"parts": [{"text": "hidden", "thought": True}, {"text": "shown"},
                   {"functionCall": {"name": "games", "args": {}}}]}
    assert llm.text(c) == "shown" and llm.calls(c) == [{"name": "games", "args": {}}]


@pytest.mark.db
def test_agent_runs_tools_and_keeps_only_cited_sources():
    from nbarag.db import connect

    fake = FakeLLM([call("games", date="2025-01-15"), call("team", name="Knicks"),
                    say("Two tools ran; schedule [S1].")])
    with connect() as conn:
        a = Agent(conn, llm=fake).ask("games?", as_of=datetime(2025, 1, 15, 12, tzinfo=UTC))
    assert [s["tool"] for s in a.steps] == ["games", "team"] and all(s["ok"] for s in a.steps)
    assert [s["ref"] for s in a.sources] == ["S1"]
    sent = fake.seen[-1][-1]["parts"][0]["functionResponse"]
    assert sent["name"] == "team" and sent["response"]["record"]


@pytest.mark.db
def test_tool_errors_reach_the_model_instead_of_crashing():
    from nbarag.db import connect

    fake = FakeLLM([call("player", name="Nobody Atall"), call("nope"), say("not enough data")])
    with connect() as conn:
        a = Agent(conn, llm=fake).ask("?")
    assert [s["ok"] for s in a.steps] == [False, False] and a.answer == "not enough data"


@pytest.mark.db
def test_tools_never_see_past_as_of():
    from nbarag.agent import tools as T
    from nbarag.db import connect

    as_of = datetime(2025, 1, 15, 12, tzinfo=UTC)
    with connect() as conn:
        ctx = T.Context(conn, as_of)
        p = T.player(ctx, "Jalen Brunson")
        assert all(g["game_date"][:10] < "2025-01-15" for g in p["last_games"])
        n = T.news(ctx, "Knicks injury", days=30)
        assert n["results"] and all(r["date_et"] <= "2025-01-15" for r in n["results"])
        assert T.games(ctx, "2025-01-15")["games"][0]["home_score"] is None  # not played yet
        assert "error" in T.slate(ctx, "2025-01-15")  # no live lines for the past
        assert T.find_player(ctx, "steph curry")[1] == "Stephen Curry"
        assert T.find_team(ctx, "Sixers") == T.find_team(ctx, "PHI")
