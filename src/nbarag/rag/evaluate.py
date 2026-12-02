"""Retrieval evaluation on eval/questions.jsonl. Usage: python -m nbarag.rag.evaluate [dev|test|all]

Metrics are at document level (a document's best chunk gives its rank), cut at 10:
  hit@k    any relevant document in the top k
  recall@k share of relevant documents in the top k (out of min(relevant, k))
  MRR      1 / rank of the first relevant document
  nDCG     binary-relevance nDCG@10
Writes docs/retrieval_eval_<split>.md.
"""

import math
import sys
import time
from datetime import datetime

import pandas as pd

from ..config import ROOT
from ..db import connect
from ..model.evaluate import md
from . import search as s
from .evalset import load

K = 10
HALF_LIVES = [0.5, 1, 2, 4, 8, 30]


def doc_ranking(hits: list[s.Hit]) -> list[str]:
    return list(dict.fromkeys(h.chunk_id.split("#")[0] for h in hits))


def metrics(ranked: list[str], relevant: set[str]) -> dict:
    top = ranked[:K]
    pos = [i for i, d in enumerate(top, 1) if d in relevant]
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), K) + 1))
    return {"hit@5": float(any(p <= 5 for p in pos)), "hit@10": float(bool(pos)),
            "recall@5": sum(p <= 5 for p in pos) / min(len(relevant), 5),
            "recall@10": len(pos) / min(len(relevant), K),
            "mrr": 1 / pos[0] if pos else 0.0,
            "ndcg": sum(1 / math.log2(p + 1) for p in pos) / ideal}


def run(conn, qs, vecs, name, mode, opt) -> pd.DataFrame:
    rows, t = [], time.time()
    for q in qs:
        if not q["relevant"]:
            continue
        f = s.Filters(datetime.fromisoformat(q["as_of"]))
        hits = s.search(conn, q["question"], f, mode, k=50, opt=opt, vector=vecs[q["id"]])
        rows.append({"variant": name, "type": q["type"], "id": q["id"],
                     **metrics(doc_ranking(hits), set(q["relevant"]))})
    out = pd.DataFrame(rows)
    out["sec_per_q"] = (time.time() - t) / len(out)
    return out


def table(res: pd.DataFrame) -> pd.DataFrame:
    cols = ["hit@5", "hit@10", "recall@5", "recall@10", "mrr", "ndcg"]
    allq = res.groupby("variant", sort=False)[cols + ["sec_per_q"]].mean()
    by = res.pivot_table(index="variant", columns="type", values="ndcg", sort=False)
    return allq.join(by.add_prefix("ndcg_")).round(3)


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    qs = load(None if split == "all" else split)
    from .embed import Embedder

    emb = Embedder()
    vecs = {q["id"]: emb.query(q["question"]) for q in qs}
    with connect() as conn:
        ents = s.Entities(conn)
        res = [run(conn, qs, vecs, "keyword", "keyword", None),
               run(conn, qs, vecs, "dense", "dense", None),
               run(conn, qs, vecs, "hybrid", "hybrid", None),
               run(conn, qs, vecs, "hybrid+entities", "hybrid", s.Options(entities=ents))]
        for hl in HALF_LIVES:
            res.append(run(conn, qs, vecs, f"hybrid+recency(h={hl}d)", "hybrid",
                           s.Options(half_life=hl)))
            res.append(run(conn, qs, vecs, f"hybrid+recency(h={hl}d)+entities", "hybrid",
                           s.Options(half_life=hl, entities=ents)))
        del emb
        rr = s.Reranker()
        res.append(run(conn, qs, vecs, "hybrid+rerank", "hybrid", s.Options(rerank=rr)))
        for hl in HALF_LIVES:
            res.append(run(conn, qs, vecs, f"hybrid+recency(h={hl}d)+entities+rerank", "hybrid",
                           s.Options(half_life=hl, entities=ents, rerank=rr)))
    res = pd.concat(res)
    res.to_parquet(ROOT / "data" / f"retrieval_eval_{split}.parquet")
    t = table(res)
    n = res.groupby("type")["id"].nunique().to_dict()
    text = (f"# Retrieval eval ({split}): {res['id'].nunique()} questions {n}\n\n"
            "Document-level metrics at 10; ndcg_<type> is nDCG by question type.\n\n"
            + md(t.reset_index()))
    (ROOT / "docs" / f"retrieval_eval_{split}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
