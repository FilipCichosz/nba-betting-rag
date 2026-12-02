from datetime import UTC, datetime

import pytest

from nbarag.rag import search as s


def test_rrf_rewards_agreement_between_retrievers():
    a = [s.Hit("x", 0), s.Hit("y", 0), s.Hit("z", 0)]
    b = [s.Hit("y", 0), s.Hit("w", 0)]
    fused = s.fuse(("keyword", a), ("dense", b))
    assert fused[0].chunk_id == "y"
    assert fused[0].ranks == {"keyword": 2, "dense": 1}
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_filters_always_include_as_of():
    where, params = s.Filters(datetime(2026, 1, 1, tzinfo=UTC), doc_types=["recap"]).sql()
    assert where.startswith("c.available_at <= %s")
    assert params[0] == datetime(2026, 1, 1, tzinfo=UTC) and params[1] == ["recap"]


@pytest.mark.db
def test_search_never_returns_text_from_after_as_of():
    from nbarag.db import connect

    as_of = datetime(2025, 1, 15, 12, tzinfo=UTC)
    with connect() as conn:
        hits = s.search(conn, "ankle injury ruled out", s.Filters(as_of), mode="keyword", k=50)
        assert len(hits) == 50
        assert all(h.available_at <= as_of for h in hits)


@pytest.mark.db
def test_no_preview_is_available_after_its_tipoff_and_no_recap_before():
    from nbarag.db import connect

    with connect() as conn:
        bad = conn.execute("""SELECT count(*) FILTER (WHERE doc_type = 'preview'
                                  AND d.available_at >= g.tipoff_utc),
                                count(*) FILTER (WHERE doc_type = 'recap'
                                  AND d.available_at < g.tipoff_utc)
                              FROM documents d JOIN games g USING (game_id)""").fetchone()
    assert bad == (0, 0)
