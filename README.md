# NBA Betting RAG

![ci](https://github.com/FilipCichosz/nba-betting-rag/actions/workflows/ci.yml/badge.svg)

A research assistant for NBA player props. It combines a statistical projection model, live
bookmaker lines and a retrieval system over 19,000+ NBA articles, and answers questions in plain
language with every number traced to a tool and every claim to a source. Built on free data and
models. **Analysis only: it places no bets, and it does not claim to beat the market.**

| Ask: projections and form | Ask: injury news, cited | Props |
|---|---|---|
| ![Ask tab](docs/img/ask.jpg) | ![Ask tab, news](docs/img/ask_news.jpg) | ![Props tab](docs/img/props.jpg) |

## What is inside
- **Projections**: minutes model (LightGBM) times per-minute rates (Poisson GLMs) gives a mean
  per stat; a negative binomial with modelled dispersion gives the full distribution and
  P(over) for any line. Walk-forward by month, no future data in any feature.
- **Market comparison**: bookmaker margin removed, model probabilities calibrated against the
  book on earlier months only, expected value per prop.
- **Retrieval**: ESPN news, previews, recaps and injury notes chunked and embedded with BGE-M3
  (pgvector HNSW) plus Postgres full text, fused with reciprocal rank fusion, recency weighting
  and team/player detection. Every query has an `as_of` time: nothing written later is visible.
- **Assistant**: Gemini (free tier) with function calling over the project's tools. It may not
  produce numbers of its own and cites `[S]` stats and `[N]` news sources.

```mermaid
flowchart LR
  subgraph Sources
    A[nba_api<br/>box scores, schedule]
    B[ESPN<br/>odds, props, news]
  end
  A --> DB[(Postgres + pgvector)]
  B --> DB
  DB --> M[Projection model<br/>minutes x rate -> NB]
  DB --> R[Hybrid retrieval<br/>BM25 + BGE-M3 + recency]
  M --> S[Slate: P over, EV]
  B -. live lines .-> S
  S --> T{{Tools}}
  R --> T
  DB --> T
  T <--> G[Gemini<br/>function calling]
  T --> API[FastAPI] --> UI[Streamlit app]
  G --> API
```

## Results
**Projections** (holdout 2025-26 and 2026-27, design frozen before scoring; details and caveats
in [docs/results.md](docs/results.md)):

| Brier score, closing lines | Book | Raw model | Calibrated model |
|---|---|---|---|
| lower is better | 0.2486 | 0.2578 | 0.2483 |

The raw model is worse than the bookmaker; anchored to the book and calibrated, it is a hair
better at close and clearly better at opening lines. Simulated bets at opening prices returned
+10.2% [5.4, 15.3], but opening lines carry no timestamp and the edge is unproven at close, so
this is **not** presented as a profitable strategy.

**Retrieval** (156 labelled questions, settings chosen on dev, test scored once;
[docs/retrieval.md](docs/retrieval.md)):

| Test set, document level | hit@5 | MRR | nDCG@10 |
|---|---|---|---|
| keyword | 0.12 | 0.07 | 0.09 |
| dense (BGE-M3) | 0.51 | 0.31 | 0.38 |
| hybrid (RRF) | 0.37 | 0.22 | 0.29 |
| hybrid + rerank (bge-reranker-v2-m3) | 0.53 | 0.31 | 0.40 |
| **hybrid + recency + entities (default)** | **1.00** | **0.96** | **0.95** |

Questions like "how did they do last night" are about time: recency weighting is worth far more
than a cross-encoder here, and the reranker adds nothing once it is on.

## Design rules
- **No leakage.** Games use tip-off time as the cutoff, documents carry the time they became
  available, features use only earlier games, backtests are walk-forward. Tests check that no
  preview is available after its tip-off and no recap before it.
- **Numbers from tools, text from retrieval.** The language model never estimates a statistic.
- **Honest evaluation.** Dev and holdout/test splits, game-level bootstrap intervals, and a
  written list of reasons not to believe the profit.

## Run it
Needs Python 3.12, Docker, and an NVIDIA GPU for embeddings (CPU works, slowly). Copy
`.env.example` to `.env`, set the database password, and add a free `GEMINI_API_KEY` from
[Google AI Studio](https://aistudio.google.com/app/apikey).

```powershell
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -e ".[dev,embed,app]"
docker compose up -d --wait
```

First load (a few hours, mostly throttled downloads; everything is cached under `data/`):

```powershell
.venv\Scripts\python -m nbarag.ingest.nba_stats       # all seasons
.venv\Scripts\python -m nbarag.ingest.espn_fetch      # odds, props, summaries (~55 min)
.venv\Scripts\python -m nbarag.ingest.espn_load
.venv\Scripts\python -m nbarag.ingest.news_fetch      # news archive since 2023-10
.venv\Scripts\python -m nbarag.rag.corpus
.venv\Scripts\python -m nbarag.rag.embed              # ~80k chunks, ~1 h on an RTX 2080
.venv\Scripts\python -m nbarag.model.train            # walk-forward projections (~15 min)
```

Game day (about 5 minutes, a few hours before tip-off), then open the app:

```powershell
.venv\Scripts\python -m nbarag.ingest.nba_stats 2026-27
.venv\Scripts\python -m nbarag.ingest.news_fetch
.venv\Scripts\python -m nbarag.rag.corpus
.venv\Scripts\python -m nbarag.rag.embed
.venv\Scripts\python -m nbarag.model.predict 1
powershell -File scripts/app.ps1                      # http://127.0.0.1:8501
```

Other entry points:

| Command | What it does |
|---|---|
| `python -m nbarag.model.slate` | today's props with P(over), EV and injury headlines; CSV in `data/slates/` |
| `python -m nbarag.agent.agent "question"` | one assistant answer in the terminal |
| `python -m nbarag.rag.search "query" --as-of 2026-01-16T00:00Z` | search as of any moment |
| `python -m nbarag.model.evaluate dev\|holdout` | projection metrics, calibration, simulated bets |
| `python -m nbarag.rag.evaluate dev\|test` | retrieval metrics for every variant |
| `pytest` | 73 tests; `-m "not db"` runs the 53 that need no database (as CI does) |

## Layout
```
sql/                 schema, applied in order
src/nbarag/ingest/   nba_api and ESPN fetchers and parsers (raw JSON cached, throttled)
src/nbarag/model/    features, training, distributions, evaluation, predict, slate
src/nbarag/rag/      corpus and chunking, embeddings, search, eval set, retrieval eval
src/nbarag/agent/    Gemini client, tools, assistant loop
src/nbarag/api.py    FastAPI          ui/app.py   Streamlit
docs/                results, retrieval evaluation, metric tables
```

## Limitations
- Injuries are not modelled: projections assume the player plays and do not know when a
  teammate is out. The assistant is told to check news first; the user should check the
  official report.
- Historic pre-game injury reports are not available for free, so they are not in the backtest.
- Prop history has gaps (ESPN 404s in parts of 2025-26), and most lines come from one book.
- nba_api and ESPN endpoints are unofficial and may change. Data and article text are cached
  locally for personal analysis and are not redistributed; `data/` is never committed.
- On the free Gemini tier answers take 25-40 s and the smaller fallback model can slip; numbers
  should be checked against the Props tab.
