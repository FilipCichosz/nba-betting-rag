-- Text corpus for retrieval. available_at is when the stored text existed: a document may only be
-- retrieved for a question asked at or after it (the as_of rule).
CREATE TABLE IF NOT EXISTS documents (
  doc_id text PRIMARY KEY,           -- 'espn:<id>', 'injury:<id>:<date>', 'method:<file>'
  source text NOT NULL,              -- espn_news | espn_injuries | method
  doc_type text NOT NULL,            -- preview | recap | news | story | injury_note | method
  title text NOT NULL,
  body text NOT NULL,
  published_at timestamptz NOT NULL,
  available_at timestamptz NOT NULL CHECK (available_at >= published_at),
  game_id text,                      -- NBA game id when the article is about one game
  team_ids bigint[] NOT NULL DEFAULT '{}',
  player_ids bigint[] NOT NULL DEFAULT '{}',
  url text,
  author text
);
CREATE INDEX IF NOT EXISTS documents_available ON documents (available_at);

CREATE TABLE IF NOT EXISTS chunks (
  chunk_id text PRIMARY KEY,         -- doc_id + '#' + n
  doc_id text NOT NULL REFERENCES documents ON DELETE CASCADE,
  n int NOT NULL,
  text text NOT NULL,                -- what the reader sees and the reranker scores
  context text NOT NULL,             -- one-line header: title, type, date, teams
  available_at timestamptz NOT NULL,
  doc_type text NOT NULL,
  game_id text,
  team_ids bigint[] NOT NULL DEFAULT '{}',
  player_ids bigint[] NOT NULL DEFAULT '{}',
  tsv tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', context), 'A') || to_tsvector('english', text)) STORED,
  embedding vector(1024)             -- BGE-M3 dense vector of context + text; NULL until embedded
);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_available ON chunks (available_at);
CREATE INDEX IF NOT EXISTS chunks_players ON chunks USING gin (player_ids);
CREATE INDEX IF NOT EXISTS chunks_teams ON chunks USING gin (team_ids);
