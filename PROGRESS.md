# PROGRESS (updated 2026-12-02)
Rules: current state only. Replace stale lines. Max 60 lines. Details go in `docs/`, linked here.

## Goal
Portfolio project: NBA stats + betting analysis + RAG (embeddings, vector DB, rerank, retrieval evals) + statistical projections. Free or very cheap. Analysis only, places no bets.

## Now
Remote: github.com/FilipCichosz/nba-betting-rag (private, main). Phases 1-6 pushed. Phase 7 done, NOT committed (commit only when user says).
Phase 5: 156 labelled Qs (eval/questions.jsonl), test nDCG@10: hybrid 0.29 -> +recency(2d)+entities 0.95 (default); reranker adds nothing once recency is on. See docs/retrieval.md. Slate: `model.slate` = today's ESPN props + projections + calibrated P + EV + injury headlines -> data/slates/. 12-02: 954 props, 0 at EV>=3% (closing-line weights small, as holdout said).
Open issue: Postgres data sits in Docker's disk on C: (docker_data.vhdx, 9.4 GB; C: ~5 GB free). Fix = Docker Desktop > Settings > Resources > Advanced > disk image location -> F: (user's call). pip cache on C: 1.4 GB (from 12-01).
Phase 6: `agent/` (llm.py Gemini REST + fallback/cooldown, tools.py games|slate|player|team|news, agent.py loop), `api.py` FastAPI, `ui/app.py` Streamlit, `scripts/app.ps1`. Free tier: flash often 503 -> flash-lite answers (~25-40 s/question). Phase 7: .github/workflows/ci.yml (ruff + 53 non-db tests; verified from a clean clone), README rewrite (mermaid diagram, results, screenshots docs/img/*.jpg), slate falls back to saved/archived CSV, failed ESPN refreshes cached 10 min.
NEXT (ideas): faithfulness eval of answers vs tool outputs; log slate picks to track CLV; free-form historical eval Qs; check first CI run after push.
Holdout already scored (and rescored after a bug fix): do not tune on 2025-26+ any more.

## Decisions
- Everything on F: (user rule): HF_HOME/CUDA cache set in config.py; for pip set PIP_CACHE_DIR, TMP, TEMP to data/ dirs
- Data: nba_api + ESPN ($0). Stack B: Postgres/pgvector, FastAPI, Streamlit, local BGE-M3 + BGE reranker
- LLM: Gemini free tier (key in .env, format "AQ." not "AIza": secret-scan both; check limits/models in phase 6). Keep LLM behind one small interface
- Seasons 2021-22..2026-27. DB port 5434, container nbarag-db

## Code map
- `sql/*.sql` schema, re-run in order, must be idempotent | `src/nbarag/db.py` connect/migrate/upsert
- `src/nbarag/ingest/nba_stats.py` stats; `espn_fetch.py` -> `data/raw/espn/`, `espn_load.py` parses; raw parquet cache `data/raw/nba/` | `tests/test_data.py` DB checks
- Tables: teams, players, games (tipoff_utc = as_of cutoff), team_game, player_game (147,730), espn_events, espn_athletes, game_odds (31,707), player_props (1.29M), player_absences (20,709)
- `src/nbarag/ingest/news_fetch.py` (daily archive + injury snapshot) `src/nbarag/rag/`: `corpus.py` (docs+chunks) `embed.py` `search.py` (hybrid RRF + Options: half_life, Entities, Reranker; Filters.as_of) `evalset.py` `evaluate.py dev|test`
- `src/nbarag/model/`: `features.py` (leak-free) `train.py` (walk-forward, ~15 min, -> data/projections.parquet) `dist.py` (neg. binomial) `evaluate.py dev|holdout` `predict.py [days]` -> projections table `slate.py` (game day, see README)
- Run: `docker compose up -d --wait`; `.venv/Scripts/python -m nbarag.ingest.nba_stats 2026-27`; then `espn_fetch 2026-27`, `espn_load 2026-27`; `.venv/Scripts/python -m pytest`

## Design rules
- Numbers come from SQL/model tools; RAG is for text (news, injuries, recaps, method docs).
- No leakage: every row/doc has a timestamp; filter `<= as_of` (before tip-off). Walk-forward backtests only.
- Cite sources; say "not enough data" rather than guess.

## Phases
- [x] 0 choose stack/data
- [x] 1 repo scaffold, DB, stats ingest
- [x] 2 ESPN odds/props ingest + ID mapping
- [x] 3 projections: minutes x rate -> distribution -> de-vig -> edge; Brier/log loss/calibration/CLV
- [x] 4 RAG corpus, chunking, embeddings, BM25 + dense hybrid
- [x] 5 retrieval evals + recency/entities/rerank ablations + daily slate (faithfulness -> phase 6)
- [x] 6 LLM tool-use layer + API + UI (corpus rebuild now incremental: 10 min -> 30 s)
- [x] 7 CI, README, demo (screenshots)
## Endpoints
- News archive: now.core.api.espn.com/v1/sports/news?sport=basketball&dates=YYYYMMDD&limit=50&offset=N, keep leagueId 46. Previews always before tip. Injury notes: current snapshot only
- ESPN odds: `sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{id}/competitions/{id}/odds`; props via `propBets.$ref` (paginated)

## Gotchas
- Raw model overconfident: use calibrated prob anchored on the book. Edge at open, not close; never claim profit. Projections assume the player plays (team minutes sum >240); injuries not modelled
- player_game has only players who played (no DNP/inactive rows)
- ESPN odds are mixed books by year; some "Live Odds" providers -> exclude
- nba_api/ESPN are unofficial: cache raw, throttle, don't redistribute data
- Props missing: 2025-12 0/198 games, 2026-01 11/233, 2026-02 0, 2026-03 2/239, 2026-04 43/144 (ESPN 404). Otherwise ~99%. Closing game odds ~100%
- DraftKings (id 100) props unlabelled: first item = over (corr +0.114 with outcomes, n=1963)
- Prop `last` = closing proxy: stamped after tip but tested, no in-game info (all books ~14% within 0.5 pt, corr 0.64-0.73). No proof of exact time
- 2024-25 ESPN BET `open` has skewed alternate lines: require near-even price
- player_absences is known only after the game; historic pre-game injury reports not available
- All article text (AP, ESPN, Data Skrive) is copyrighted: local only, never commit or publish. GPU: other apps hold ~4 GB; embed batch 16 + empty_cache

## Env
Win10, i9-9900K, 32GB, RTX 2080 8GB, F: 95GB free. Python 3.12.3, node, git OK. Docker Desktop must be started first. Git repo initialised (main).
