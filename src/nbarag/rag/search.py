"""Retrieval over the chunk table. Every query takes an as_of time: nothing written later is seen.

Modes: keyword (Postgres full text), dense (BGE-M3 vectors), hybrid (reciprocal rank fusion).
Options on top of hybrid, each measured in docs/retrieval_eval.md:
  half_life  favour recent text: extra retrievers limited to the last RECENT_DAYS, then every
             score is multiplied by 0.5 ** (age in days / half_life)
  entities   teams and players named in the question add retrievers filtered to them
  rerank     a cross-encoder (bge-reranker-v2-m3) re-scores the top RERANK_N chunks
CLI: python -m nbarag.rag.search "query" [--as-of 2026-01-15T23:00Z] [--mode hybrid] [-k 5]
     [--half-life 2] [--entities] [--rerank]
"""

import argparse
import math
import re
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

import pandas as pd

from ..db import connect

RRF_K = 60  # standard constant: damps the influence of exact rank positions
POOL = 50  # candidates taken from each retriever before fusion
RECENT_DAYS = 14
RERANK_N = 30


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


ALIASES = {"Timberwolves": ["Wolves", "T-Wolves"], "76ers": ["Sixers"], "Trail Blazers":
           ["Blazers"], "Cavaliers": ["Cavs"], "Mavericks": ["Mavs"], "Grizzlies": ["Grizz"],
           "Pelicans": ["Pels"], "Warriors": ["Dubs"], "Thunder": ["OKC"]}


def _fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


class Entities:
    """Find teams and players named in a question (full player names; team nickname or city)."""

    def __init__(self, conn) -> None:
        self.teams: list[tuple[re.Pattern, int]] = []
        names = conn.execute("SELECT team_id, name FROM teams").fetchall()
        cities = [n.rsplit(" ", 2 if n.endswith("Trail Blazers") else 1)[0] for _, n in names]
        same = [{"LA": "Los Angeles"}.get(c, c) for c in cities]  # "LA Clippers" vs Lakers
        for (tid, name), city, key in zip(names, cities, same, strict=True):
            nick = name[len(city):].strip()
            alts = [name, nick, *ALIASES.get(nick, [])] + ([city] if same.count(key) == 1 else [])
            self.teams.append((re.compile(r"\b(" + "|".join(map(re.escape, map(_fold, alts)))
                                          + r")\b"), tid))
        self.players = {_fold(n): pid for pid, n in conn.execute(
            "SELECT player_id, name FROM players")}
        self.player_re = re.compile(r"\b(" + "|".join(
            map(re.escape, sorted(self.players, key=len, reverse=True))) + r")\b")

    def find(self, query: str) -> tuple[list[int], list[int]]:
        q = _fold(query)
        return ([tid for pat, tid in self.teams if pat.search(q)],
                [self.players[m] for m in dict.fromkeys(self.player_re.findall(q))])


class Reranker:
    MODEL = "BAAI/bge-reranker-v2-m3"

    def __init__(self) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        from .. import config  # noqa: F401 - model files go to data/hf on drive F:

        cuda = torch.cuda.is_available()
        self.model = CrossEncoder(self.MODEL, max_length=512, device="cuda" if cuda else "cpu",
                                  model_kwargs={"torch_dtype": torch.float16} if cuda else {})

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        raw = self.model.predict([(query, t) for t in texts], batch_size=16,
                                 show_progress_bar=False)
        return [1 / (1 + math.exp(-float(x))) if not 0 <= x <= 1 else float(x) for x in raw]


@dataclass
class Options:
    half_life: float | None = None  # days
    entities: Entities | None = None
    rerank: Reranker | None = None


def decay(age_days: float, half_life: float | None) -> float:
    return 1.0 if not half_life else 0.5 ** (max(age_days, 0.0) / half_life)


def search(conn, query: str, f: Filters, mode: str = "hybrid", k: int = 10,
           embed=None, opt: Options | None = None, vector=None) -> list[Hit]:
    """embed: callable str -> vector, required for dense and hybrid (or pass vector)."""
    opt = opt or Options()
    if mode == "keyword":
        return attach(conn, keyword(conn, query, f)[:k])
    vec = vector if vector is not None else embed(query)
    if mode == "dense":
        return attach(conn, dense(conn, vec, f)[:k])
    if mode != "hybrid":
        raise ValueError(mode)
    filters = {"": f}
    if opt.half_life:
        filters["_recent"] = replace(f, since=f.as_of - timedelta(days=RECENT_DAYS))
    if opt.entities:
        teams, players = opt.entities.find(query)
        if players:
            filters["_player"] = replace(f, player_ids=players)
        if teams:
            filters["_team"] = replace(f, team_ids=teams)
    lists = []
    for tag, g in filters.items():
        lists += [("keyword" + tag, keyword(conn, query, g)), ("dense" + tag, dense(conn, vec, g))]
    hits = attach(conn, fuse(*lists, k=POOL * len(lists)))
    for h in hits:
        h.score *= decay((f.as_of - h.available_at).total_seconds() / 86400, opt.half_life)
    hits.sort(key=lambda h: (-h.score, h.chunk_id))
    if opt.rerank:
        top = hits[:RERANK_N]
        rel = opt.rerank(query, [f"{h.context}\n{h.text}" for h in top])
        for h, r in zip(top, rel, strict=True):
            h.ranks["rerank"] = r
            h.score = r * decay((f.as_of - h.available_at).total_seconds() / 86400,
                                opt.half_life)
        hits = sorted(top, key=lambda h: (-h.score, h.chunk_id))
    return hits[:k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--as-of", type=pd.Timestamp, default=pd.Timestamp(datetime.now(UTC)))
    ap.add_argument("--mode", default="hybrid", choices=["keyword", "dense", "hybrid"])
    ap.add_argument("-k", type=int, default=5)
    # Defaults = best on the dev questions (docs/retrieval_eval_dev.md). Use --half-life 0 for
    # historical questions, where favouring recent text is wrong.
    ap.add_argument("--half-life", type=float, default=2.0, help="days; 0 turns recency off")
    ap.add_argument("--no-entities", action="store_true")
    ap.add_argument("--rerank", action="store_true")
    a = ap.parse_args()
    embed = None
    if a.mode != "keyword":
        from .embed import Embedder
        embed = Embedder().query
    with connect() as conn:
        opt = Options(a.half_life or None, None if a.no_entities else Entities(conn),
                      Reranker() if a.rerank else None)
        for h in search(conn, a.query, Filters(a.as_of.to_pydatetime()), a.mode, a.k, embed,
                        opt):
            print(f"{h.score:.4f} {h.context}\n    {h.text[:300]}\n")


if __name__ == "__main__":
    main()
