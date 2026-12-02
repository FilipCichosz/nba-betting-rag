"""Retrieval over the chunk table. Every query takes an as_of time: nothing written later is seen.

Modes: keyword (Postgres full text), dense (BGE-M3 vectors), hybrid (reciprocal rank fusion).
CLI: python -m nbarag.rag.search "query" [--as-of 2026-01-15T23:00Z] [--mode hybrid] [-k 5]
"""

import argparse
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pandas as pd

from ..db import connect

RRF_K = 60  # standard constant: damps the influence of exact rank positions
POOL = 50  # candidates taken from each retriever before fusion


@dataclass
class Filters:
    as_of: datetime
    doc_types: list[str] | None = None
    team_ids: list[int] | None = None
    player_ids: list[int] | None = None
    game_id: str | None = None
    since: datetime | None = None  # optional recency window

    def sql(self) -> tuple[str, list]:
        where, params = ["c.available_at <= %s"], [self.as_of]
        for col, val in (("c.doc_type = ANY(%s)", self.doc_types),
                         ("c.team_ids && %s::bigint[]", self.team_ids),
                         ("c.player_ids && %s::bigint[]", self.player_ids),
                         ("c.game_id = %s", self.game_id),
                         ("c.available_at >= %s", self.since)):
            if val:
                where.append(col)
                params.append(val)
        return " AND ".join(where), params


@dataclass
class Hit:
    chunk_id: str
    score: float
    text: str = ""
    context: str = ""
    available_at: datetime | None = None
    ranks: dict = field(default_factory=dict)


def keyword(conn, query: str, f: Filters, k: int = POOL) -> list[Hit]:
    where, params = f.sql()
    rows = conn.execute(f"""
        SELECT c.chunk_id, ts_rank_cd(c.tsv, q, 32) AS s
        FROM chunks c, websearch_to_tsquery('english', %s) q
        WHERE c.tsv @@ q AND {where} ORDER BY s DESC, c.chunk_id LIMIT %s""",
                        [query, *params, k]).fetchall()
    if rows:
        return [Hit(cid, float(s)) for cid, s in rows]
    # websearch syntax ANDs every word; fall back to OR so long questions still match something.
    rows = conn.execute(f"""
        SELECT c.chunk_id, ts_rank_cd(c.tsv, q, 32) AS s
        FROM chunks c, to_tsquery('english', array_to_string(
          tsvector_to_array(to_tsvector('english', %s)), ' | ')) q
        WHERE c.tsv @@ q AND {where} ORDER BY s DESC, c.chunk_id LIMIT %s""",
                        [query, *params, k]).fetchall()
    return [Hit(cid, float(s)) for cid, s in rows]


def dense(conn, vector: list[float], f: Filters, k: int = POOL) -> list[Hit]:
    where, params = f.sql()
    rows = conn.execute(f"""
        SELECT c.chunk_id, 1 - (c.embedding <=> %s::vector) AS s FROM chunks c
        WHERE c.embedding IS NOT NULL AND {where}
        ORDER BY c.embedding <=> %s::vector, c.chunk_id LIMIT %s""",
                        [str(vector), *params, str(vector), k]).fetchall()
    return [Hit(cid, float(s)) for cid, s in rows]


def fuse(*ranked: tuple[str, list[Hit]], k: int = POOL) -> list[Hit]:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (RRF_K + rank)."""
    out: dict[str, Hit] = {}
    for name, hits in ranked:
        for rank, h in enumerate(hits, 1):
            hit = out.setdefault(h.chunk_id, Hit(h.chunk_id, 0.0))
            hit.score += 1 / (RRF_K + rank)
            hit.ranks[name] = rank
    return sorted(out.values(), key=lambda h: (-h.score, h.chunk_id))[:k]


def attach(conn, hits: list[Hit]) -> list[Hit]:
    if not hits:
        return hits
    rows = {r[0]: r[1:] for r in conn.execute(
        "SELECT chunk_id, text, context, available_at FROM chunks WHERE chunk_id = ANY(%s)",
        [[h.chunk_id for h in hits]])}
    for h in hits:
        h.text, h.context, h.available_at = rows[h.chunk_id]
    return hits


def search(conn, query: str, f: Filters, mode: str = "hybrid", k: int = 10,
           embed=None) -> list[Hit]:
    """embed: callable str -> vector, required for dense and hybrid."""
    if mode == "keyword":
        hits = keyword(conn, query, f)
    elif mode == "dense":
        hits = dense(conn, embed(query), f)
    elif mode == "hybrid":
        hits = fuse(("keyword", keyword(conn, query, f)), ("dense", dense(conn, embed(query), f)))
    else:
        raise ValueError(mode)
    return attach(conn, hits[:k])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--as-of", type=pd.Timestamp, default=pd.Timestamp(datetime.now(UTC)))
    ap.add_argument("--mode", default="keyword", choices=["keyword", "dense", "hybrid"])
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    embed = None
    if a.mode != "keyword":
        from .embed import Embedder
        embed = Embedder().query
    with connect() as conn:
        for h in search(conn, a.query, Filters(a.as_of.to_pydatetime()), a.mode, a.k, embed):
            print(f"{h.score:.4f} {h.context}\n    {h.text[:300]}\n")


if __name__ == "__main__":
    main()
