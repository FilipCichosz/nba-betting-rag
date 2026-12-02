# Retrieval results (2026-12-02)

156 labelled questions (`eval/questions.jsonl`, built by `python -m nbarag.rag.evalset`), split
78 dev / 78 test. Every question has an as_of time, and its labels are exact (from game IDs and
player tags, no hand judging):

| type | n | question shape | relevant documents |
|---|---|---|---|
| recap | 50 | "How did the Knicks do against the Celtics last night?" | that game's recap |
| preview | 50 | "Who is out for Pacers vs Clippers tonight?" | that game's preview |
| injury | 50 | "What's the latest on Stephen Curry's injury?" | his injury headlines in the 4 days before as_of |
| method | 6 | "Does the model beat the closing line?" | docs/results.md |

Settings were chosen on dev (`docs/retrieval_eval_dev.md`), then test was run once
(`docs/retrieval_eval_test.md`). Test, document level, cut at 10:

| variant | hit@5 | MRR | nDCG@10 | sec/question |
|---|---|---|---|---|
| keyword (Postgres full text) | 0.12 | 0.07 | 0.09 | 0.07 |
| dense (BGE-M3) | 0.51 | 0.31 | 0.38 | 0.05 |
| hybrid (RRF of both) | 0.37 | 0.22 | 0.29 | 0.08 |
| hybrid + entities | 0.42 | 0.24 | 0.32 | 0.19 |
| hybrid + rerank (bge-reranker-v2-m3, top 30) | 0.53 | 0.31 | 0.40 | 0.34 |
| hybrid + recency (half-life 2 days) | 1.00 | 0.94 | 0.94 | 0.11 |
| **hybrid + recency + entities (default)** | **1.00** | **0.96** | **0.95** | 0.25 |
| hybrid + recency + entities + rerank | 1.00 | 0.93 | 0.94 | 0.51 |

## What this says
- Questions about "last night" or "tonight" are about time. Without recency every retriever finds
  the right teams but the wrong meeting of them; a 2-day half-life fixes nearly all of it.
- Keyword search alone is weak here. The templates use nicknames and few rare words, and full
  text ranking has no sense of time. In hybrid it drags dense down.
- Entities (teams and players found in the question get their own filtered retrievers) help a
  little, mostly on previews.
- The reranker helps when recency is off (0.29 to 0.40) and adds nothing once it is on, at twice
  the latency. It stays available as `--rerank` but is off by default.

## Limits
- Templated questions favour recency by construction: the relevant document is always recent.
  For historical questions use `--half-life 0`. A second set of free-form, historical questions
  would make this fairer.
- Labels list only the obvious document. Other relevant articles count as misses, so absolute
  scores are lower bounds; the comparison between variants is the useful part.
- 78 test questions: differences under ~0.05 nDCG are noise.
