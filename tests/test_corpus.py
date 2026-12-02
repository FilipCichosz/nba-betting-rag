import pandas as pd

from nbarag.rag import corpus as c


def test_html_becomes_clean_paragraphs():
    html = ('DALLAS &mdash; <a href="/player/_/id/1/x">Klay Thompson</a> scored 26.\n\n\r\n'
            '      <photo1>The Mavericks won.<p>Second &amp; third</p><video2>')
    assert c.to_text(html) == "DALLAS — Klay Thompson scored 26.\n\nThe Mavericks won.\n\n" \
                              "Second & third"


def test_chunks_keep_paragraphs_whole_and_respect_the_limit():
    paras = [f"Paragraph {i}" + " word" * 40 for i in range(12)]
    out = c.chunk("\n\n".join(paras), limit=500)
    assert all(len(x) <= 500 for x in out)
    assert "\n\n".join(out).split("\n\n") == [p.strip() for p in paras]


def test_long_paragraph_splits_at_sentences():
    para = " ".join(f"Sentence number {i} is here." for i in range(100))
    out = c.chunk(para, limit=300)
    assert all(len(x) <= 300 and x.endswith(".") for x in out)
    assert " ".join(out) == para


def test_context_line_uses_eastern_date_and_tricodes():
    doc = {"title": "Jazz at Mavs", "doc_type": "preview", "team_ids": [6, 26],
           "published_at": pd.Timestamp("2026-01-16T03:00Z")}
    assert c.context_line(doc, {6: "DAL", 26: "UTA"}) == "Jazz at Mavs | preview | 2026-01-15 | DAL, UTA"


def test_chunk_rows_inherit_availability():
    doc = {"doc_id": "espn:1", "title": "t", "doc_type": "news", "team_ids": [], "player_ids": [7],
           "game_id": None, "body": "a\n\nb", "published_at": pd.Timestamp("2026-01-01T00:00Z"),
           "available_at": pd.Timestamp("2026-01-02T00:00Z")}
    rows = c.chunk_rows(doc, {})
    assert [r["chunk_id"] for r in rows] == ["espn:1#0"]
    assert rows[0]["available_at"] == doc["available_at"] and rows[0]["player_ids"] == [7]
