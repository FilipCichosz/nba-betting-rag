CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS teams (
  team_id bigint PRIMARY KEY, tricode text NOT NULL, name text NOT NULL
);
CREATE TABLE IF NOT EXISTS players (
  player_id bigint PRIMARY KEY, name text NOT NULL
);
CREATE TABLE IF NOT EXISTS games (
  game_id text PRIMARY KEY,
  season text NOT NULL,
  game_type text NOT NULL CHECK (game_type IN ('regular','playoffs','playin','cup_final')),
  game_date date NOT NULL,            -- US Eastern calendar date
  tipoff_utc timestamptz,             -- as_of cutoff for models and RAG; NULL = unknown
  status smallint NOT NULL,           -- 1 scheduled, 2 live, 3 final
  home_team_id bigint NOT NULL REFERENCES teams,
  away_team_id bigint NOT NULL REFERENCES teams,
  home_score int, away_score int,
  neutral boolean NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS games_date ON games (game_date);

CREATE TABLE IF NOT EXISTS team_game (
  game_id text REFERENCES games, team_id bigint REFERENCES teams,
  won boolean, pts int, fgm int, fga int, fg3m int, fg3a int, ftm int, fta int,
  oreb int, dreb int, ast int, tov int, stl int, blk int, pf int,
  off_rating real, def_rating real, pace real, poss real, efg_pct real, ts_pct real,
  oreb_pct real, dreb_pct real, tov_pct real,
  PRIMARY KEY (game_id, team_id)
);
CREATE TABLE IF NOT EXISTS player_game (
  game_id text REFERENCES games, player_id bigint REFERENCES players,
  team_id bigint NOT NULL REFERENCES teams,
  minutes real, pts int, fgm int, fga int, fg3m int, fg3a int, ftm int, fta int,
  oreb int, dreb int, reb int, ast int, tov int, stl int, blk int, pf int, plus_minus int,
  usg_pct real, ts_pct real, efg_pct real, ast_pct real, reb_pct real,
  off_rating real, def_rating real, pace real, poss real, pie real,
  PRIMARY KEY (game_id, player_id)
);
CREATE INDEX IF NOT EXISTS player_game_player ON player_game (player_id);
