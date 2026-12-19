-- RSI ledger schema (docs/RSI_PROPOSAL.md §6.3). SQLite, WAL mode.
-- One DB per workspace: <repo>/.sophia/rsi/<workspace-key>.sqlite

CREATE TABLE IF NOT EXISTS workspace (
  workspace_id TEXT PRIMARY KEY,
  repo_root TEXT NOT NULL,
  gpu_name TEXT,
  gpu_cc TEXT,
  driver TEXT,
  cuda_ver TEXT,
  seeded_from TEXT,
  baseline_measurement_id TEXT REFERENCES measurement_meta(measurement_id),
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS config (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS benchmark (
  bench_id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  version TEXT NOT NULL,
  inputs_hash TEXT NOT NULL UNIQUE,
  config_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS measurement_meta (
  measurement_id TEXT PRIMARY KEY,
  bench_id TEXT NOT NULL REFERENCES benchmark(bench_id),
  source TEXT NOT NULL,
  gate_json TEXT,
  measured_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS measurement (
  measurement_id TEXT NOT NULL,
  bench_id TEXT NOT NULL REFERENCES benchmark(bench_id),
  metric TEXT NOT NULL,
  value REAL NOT NULL,
  std REAL,
  n_runs INTEGER,
  measured_at TEXT NOT NULL,
  source TEXT NOT NULL,
  PRIMARY KEY (measurement_id, metric)
);

CREATE TABLE IF NOT EXISTS experiment (
  exp_id TEXT PRIMARY KEY,
  hypothesis TEXT NOT NULL,
  mode TEXT NOT NULL DEFAULT 'exploit',
  target_file TEXT,
  diff_path TEXT,
  bench_id TEXT REFERENCES benchmark(bench_id),
  baseline_measurement_id TEXT REFERENCES measurement_meta(measurement_id),
  measurement_id TEXT REFERENCES measurement_meta(measurement_id),
  target_metric TEXT,
  target_direction TEXT,
  verdict TEXT,
  reasons_json TEXT NOT NULL DEFAULT '[]',
  promoted INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_measurement_metric ON measurement(metric, measured_at);
CREATE INDEX IF NOT EXISTS idx_experiment_verdict ON experiment(verdict, created_at);