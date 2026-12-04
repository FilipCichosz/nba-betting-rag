# NBA Betting RAG

NBA projections and betting analysis with retrieval-augmented, cited answers. Analysis only.

## Setup
Needs Python 3.12 and Docker. Copy `.env.example` to `.env` and replace both `change-me` values.

    python -m venv .venv
    .venv/Scripts/python -m pip install -e ".[dev,app]"   # torch + embed extra: see pyproject
    docker compose up -d --wait
    .venv/Scripts/python -m nbarag.ingest.nba_stats      # all seasons; pass 2026-27 to refresh
    .venv/Scripts/python -m nbarag.ingest.espn_fetch     # odds, props, recaps; ~55 min first time
    .venv/Scripts/python -m nbarag.ingest.espn_load
    .venv/Scripts/python -m nbarag.ingest.news_fetch     # news archive + injury notes; run daily
    .venv/Scripts/python -m nbarag.rag.corpus            # documents and chunks
    .venv/Scripts/python -m nbarag.rag.embed             # needs torch (CUDA) + sentence-transformers
    .venv/Scripts/python -m nbarag.rag.search "Flagg ankle" --as-of 2026-01-16T00:00Z
    .venv/Scripts/python -m nbarag.rag.evalset           # 156 labelled questions -> eval/
    .venv/Scripts/python -m nbarag.rag.evaluate dev      # retrieval metrics; or test
    .venv/Scripts/python -m nbarag.model.train           # walk-forward projections, ~15 min
    .venv/Scripts/python -m nbarag.model.evaluate dev    # or holdout
    .venv/Scripts/python -m nbarag.model.predict 2       # games in the next 2 days

Game day (about 15 min; run a few hours before tip-off, when ESPN has the prop lines):

    docker compose up -d --wait
    .venv/Scripts/python -m nbarag.ingest.nba_stats 2026-27   # last night's results
    .venv/Scripts/python -m nbarag.ingest.news_fetch
    .venv/Scripts/python -m nbarag.rag.corpus
    .venv/Scripts/python -m nbarag.rag.embed
    .venv/Scripts/python -m nbarag.model.predict 1
    .venv/Scripts/python -m nbarag.model.slate                # props, edges, injury headlines
    .venv/Scripts/python -m pytest                       # `-m "not db"` skips database checks

## Research app (phase 6)
Add `GEMINI_API_KEY` (free, from aistudio.google.com/app/apikey) to `.env`, then:

    powershell -File scripts/app.ps1     # API on 127.0.0.1:8000, app on http://127.0.0.1:8501

- **Ask**: questions in plain language. Gemini calls the project's tools (schedule, prop slate,
  player and team logs, news search) and answers with [S]tats and [N]ews citations. It may not
  produce numbers of its own; free-tier models are tried in order (`GEMINI_MODELS`).
- **Props**: today's lines with projection, probabilities and expected value; filter by team or market.
- **Player**: averages, recent games, next-game projection and the latest news.
- One question from the command line: `.venv/Scripts/python -m nbarag.agent.agent "..."`

Results and limitations: [docs/results.md](docs/results.md) (projections), [docs/retrieval.md](docs/retrieval.md) (search).
