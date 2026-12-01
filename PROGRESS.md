# PROGRESS (updated 2026-12-01)
Rules: current state only. Replace stale lines. Max 60 lines. Details go in `docs/`, linked here.

## Goal
Portfolio project: NBA stats + betting analysis + RAG (embeddings, vector DB, rerank, retrieval evals) + statistical projections. Free or very cheap. Analysis only, places no bets.

## Now
Remote: github.com/FilipCichosz/nba-betting-rag (private, main).
Phases 1-3 done, committed and pushed. Results and caveats: `docs/results.md` (full tables: `docs/eval_*.md`).
NEXT phase 4: RAG corpus. Sources: ESPN recaps in raw `summary.article`, sit-out reasons, injuries/news feeds, own method docs. Chunk, embed with BGE-M3 (GPU), pgvector + Postgres full-text hybrid. Every chunk needs published_at for the as_of filter.
Holdout already scored (and rescored after a bug fix): do not tune on 2025-26+ any more.

## Decisions
- Data: nba_api + ESPN ($0). Stack B: Postgres/pgvector, FastAPI, Streamlit, local BGE-M3 + BGE reranker
- LLM: Gemini free tier (key in .env, only needed phase 6; check limits/models then). Keep LLM behind one small interface
- Seasons 2021-22..2026-27. DB port 5434, container nbarag-db

## Code map
- `sql/*.sql` schema, re-run in order, must be idempotent | `src/nbarag/db.py` connect/migrate/upsert
- `src/nbarag/ingest/nba_stats.py` stats; `espn_fetch.py` -> `data/raw/espn/`, `espn_load.py` parses; raw parquet cache `data/raw/nba/` | `tests/test_data.py` DB checks
- Tables: teams, players, games (tipoff_utc = as_of cutoff), team_game, player_game (147,730), espn_events, espn_athletes, game_odds (31,707), player_props (1.29M), player_absences (20,709)
- `src/nbarag/model/`: `features.py` (leak-free) `train.py` (walk-forward, ~15 min, -> data/projections.parquet) `dist.py` (neg. binomial) `evaluate.py dev|holdout` `predict.py [days]` -> projections table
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
- [ ] 4 RAG corpus, chunking, embeddings, BM25 + dense hybrid
- [ ] 5 rerank + evals: ~150 labelled Qs, Recall@k/MRR/nDCG, ablations, faithfulness
- [ ] 6 LLM tool-use layer + API + UI
- [ ] 7 CI, README, demo

## Verified 2026-12-01 (from user's PC)
- nba_api 1.12.0: PlayerGameLogs/TeamGameLogs return a whole season per call
- ESPN site API OK (no key): scoreboard, injuries, news (only 6 articles, no archive seen)
- ESPN odds: `sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{id}/competitions/{id}/odds`; props via `propBets.$ref` (paginated)

## Gotchas
- Raw model is overconfident: always use calibrated prob anchored on the book. Edge seen at open, not at close; never claim profit
- Projections assume the player plays (team minutes sum >240); injuries not modelled
- player_game has only players who played (no DNP/inactive rows)
- tipoff_utc is the scheduled time; overseas games can be ~10:30 ET
- ESPN odds are mixed books by year; some "Live Odds" providers -> exclude
- nba_api/ESPN are unofficial: cache raw, throttle, don't redistribute data
- Props missing: 2025-12 0/198 games, 2026-01 11/233, 2026-02 0, 2026-03 2/239, 2026-04 43/144 (ESPN 404). Otherwise ~99%. Closing game odds ~100%
- DraftKings (id 100) props unlabelled: first item = over (corr +0.114 with outcomes, n=1963)
- Prop `last` = closing proxy: stamped after tip but tested, no in-game info (all books ~14% within 0.5 pt, corr 0.64-0.73). No proof of exact time
- 2024-25 ESPN BET `open` has skewed alternate lines: require near-even price
- player_absences is known only after the game; historic pre-game injury reports not available
- Recaps (AP copyright) + sit-out reasons are in raw `summary`; recap text local use only, never publish

## Env
Win10, i9-9900K, 32GB, RTX 2080 8GB, F: 95GB free. Python 3.12.3, node, git OK. Docker Desktop must be started first. Git repo initialised (main).
