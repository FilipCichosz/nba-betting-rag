-- Projections for upcoming games. Assumes the player plays; injuries are not considered yet.
CREATE TABLE IF NOT EXISTS projections (
  game_id text REFERENCES games, player_id bigint REFERENCES players, market text,
  created_at timestamptz NOT NULL DEFAULT now(),
  team_id bigint NOT NULL REFERENCES teams,
  minutes real NOT NULL, mu real NOT NULL, alpha real NOT NULL,  -- var = mu + alpha * mu^2
  PRIMARY KEY (game_id, player_id, market),
  CHECK (minutes > 0 AND mu > 0 AND alpha > 0)
);
