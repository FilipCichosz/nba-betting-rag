CREATE TABLE IF NOT EXISTS espn_events (
  game_id text PRIMARY KEY REFERENCES games, event_id text NOT NULL UNIQUE,
  fetched_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS espn_athletes (
  athlete_id text PRIMARY KEY, name text NOT NULL, player_id bigint REFERENCES players
);
-- All prices are decimal odds. home_spread is the home handicap (-5.5 = home favoured).
CREATE TABLE IF NOT EXISTS game_odds (
  game_id text REFERENCES games, provider_id text, provider text NOT NULL,
  phase text CHECK (phase IN ('open','close')),
  home_spread real, home_spread_price real, away_spread_price real,
  total real, over_price real, under_price real, home_ml real, away_ml real,
  PRIMARY KEY (game_id, provider_id, phase)
);
-- phase 'open' = first line posted; 'last' = final stored line.
-- 'last' is a closing-line proxy: timestamps are mostly post-game syncs, but the lines show no
-- in-play information (tests/test_espn_data.py). pregame=true is the strict, smaller subset.
-- 2024-25 ESPN BET (58) 'open' often holds skewed alternate lines: require a near-even price.
CREATE TABLE IF NOT EXISTS player_props (
  game_id text REFERENCES games, player_id bigint REFERENCES players, provider_id text,
  market text, phase text CHECK (phase IN ('open','last')),
  line real NOT NULL, over_price real NOT NULL, under_price real NOT NULL,
  updated_at timestamptz NOT NULL,
  pregame boolean,      -- 'last': updated before tip-off. 'open': NULL, no timestamp exists
  side_source text NOT NULL CHECK (side_source IN ('label','order')),
  PRIMARY KEY (game_id, player_id, provider_id, market, phase)
);
CREATE INDEX IF NOT EXISTS player_props_player ON player_props (player_id, market);
-- Post-game record of who sat out: not known before tip-off by itself.
CREATE TABLE IF NOT EXISTS player_absences (
  game_id text REFERENCES games, player_id bigint REFERENCES players,
  reason text, coach_decision boolean NOT NULL,
  PRIMARY KEY (game_id, player_id)
);
