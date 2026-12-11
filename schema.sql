-- One database holds everything: input data, embeddings, runs and their results.
-- Postgres runs this file once, when the container starts with an empty volume.

CREATE EXTENSION IF NOT EXISTS vector;

-- Input: Motionen as fetched from the parliament's API. Refetching updates rows in place.
CREATE TABLE motions (
  id           text PRIMARY KEY,           -- business number, e.g. '24.3206'
  title        text NOT NULL,
  submitted    date NOT NULL,
  language     text,                       -- language it was submitted in (often unknown)
  party        text,                       -- submitter's party; empty for committees
  policy_areas text[] NOT NULL,            -- official topics, used to evaluate ours
  text         text NOT NULL,              -- submitted text, German (translated if needed)
  reason       text NOT NULL,              -- the submitter's reasons
  fetched_at   timestamptz NOT NULL DEFAULT now()
);

-- Embeddings depend only on the text and the model, not on any clustering setting,
-- so they are computed once per model and reused by every run.
CREATE TABLE embeddings (
  motion_id text REFERENCES motions,
  model     text,
  vector    vector,                        -- no fixed size: each model keeps its own
  PRIMARY KEY (motion_id, model)
);

-- One row per pipeline run: what went in (params) and how good it was (metrics).
CREATE TABLE runs (
  id         serial PRIMARY KEY,
  started_at timestamptz NOT NULL DEFAULT now(),
  params     jsonb NOT NULL,
  metrics    jsonb,
  is_active  boolean NOT NULL DEFAULT false  -- the run the API serves
);

-- Results always belong to a run, so runs can be compared and rolled back.
CREATE TABLE topics (
  run_id      int REFERENCES runs,
  id          int,
  label       text,
  description text,
  keywords    text[],
  centroid    vector,                      -- new texts join the nearest centroid
  PRIMARY KEY (run_id, id)
);

CREATE TABLE motion_topics (
  run_id      int REFERENCES runs,
  motion_id   text REFERENCES motions,
  topic_id    int,                         -- -1 = noise, no topic
  probability real,
  PRIMARY KEY (run_id, motion_id)
);
