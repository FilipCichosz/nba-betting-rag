# PROGRESS (updated 2026-12-01)
Rules: current state only. Replace stale lines. Max 60 lines. Details go in `docs/`, linked here.

## Goal
Portfolio project: NBA stats + betting analysis + RAG (embeddings, vector DB, rerank, retrieval evals) + statistical projections. Free or very cheap. Analysis only, places no bets.

## Now
Phase 1 done, tests pass. Remote: github.com/FilipCichosz/nba-betting-rag (private, main).
NEXT phase 2: ESPN odds/props ingest. First map ESPN event/athlete IDs to NBA game/player IDs (date+teams; normalised names), then check prop completeness over a full season.

## Decisions
- Data: nba_api + ESPN ($0). Stack B: Postgres/pgvector, FastAPI, Streamlit, local BGE-M3 + BGE reranker
- LLM: Gemini free tier (key in .env, only needed phase 6; check limits/models then). Keep LLM behind one small interface
- Seasons 2021-22..2026-27. DB port 5434, container nbarag-db

## Code map
- `sql/*.sql` schema, re-run in order, must be idempotent | `src/nbarag/db.py` connect/migrate/upsert
- `src/nbarag/ingest/nba_stats.py` stats; raw parquet cache `data/raw/nba/` | `tests/test_data.py` DB checks
- Tables: teams, players, games (tipoff_utc = as_of cutoff), team_game, player_game (147,730 rows)
- Run: `docker compose up -d --wait`; `.venv/Scripts/python -m nbarag.ingest.nba_stats 2026-27`; `.venv/Scripts/python -m pytest`

## Design rules
- Numbers come from SQL/model tools; RAG is for text (news, injuries, recaps, method docs).
- No leakage: every row/doc has a timestamp; filter `<= as_of` (before tip-off). Walk-forward backtests only.
- Cite sources; say "not enough data" rather than guess.

## Phases
- [x] 0 choose stack/data
- [x] 1 repo scaffold, DB, stats ingest
- [ ] 2 ESPN odds/props ingest + ID mapping
- [ ] 3 projections: minutes x rate -> distribution -> de-vig -> edge; Brier/log loss/calibration/CLV
- [ ] 4 RAG corpus, chunking, embeddings, BM25 + dense hybrid
- [ ] 5 rerank + evals: ~150 labelled Qs, Recall@k/MRR/nDCG, ablations, faithfulness
- [ ] 6 LLM tool-use layer + API + UI
- [ ] 7 CI, README, demo

## Verified 2026-12-01 (from user's PC)
- nba_api 1.12.0: PlayerGameLogs/TeamGameLogs return a whole season per call
- ESPN site API OK (no key): scoreboard, injuries, news (only 6 articles, no archive seen)
- ESPN odds: `sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{id}/competitions/{id}/odds`; props via `propBets.$ref` (paginated)
- Sampled dates: open+close seen 2023-11..2026-11; 2015/2018/2023-01 odds without that split; 2021-01 unusable. Props with open value seen 2023-11..2026-11
- cdn.nba.com 403 to plain curl

## Gotchas
- IST (Cup) feed repeats regular games; keep only 006 ids
- player_game has only players who played (no DNP/inactive rows)
- tipoff_utc is the scheduled time; overseas games can be ~10:30 ET
- ESPN prop `lastUpdated` can be after the game starts -> check vs tip-off or use `open`
- ESPN odds are mixed books by year; some "Live Odds" providers -> exclude
- nba_api/ESPN are unofficial: cache raw, throttle, don't redistribute data
- Untested: ESPN recaps as corpus; completeness of props across a full season

## Env
Win10, i9-9900K, 32GB, RTX 2080 8GB, F: 95GB free. Python 3.12.3, node, git OK. Docker Desktop must be started first. Git repo initialised (main).
