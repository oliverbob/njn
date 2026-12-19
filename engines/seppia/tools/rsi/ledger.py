"""SQLite ledger access. All SQL lives here; one function per operation."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = Path(__file__).with_name("schema.sql").read_text()


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    return conn


def init_workspace(conn: sqlite3.Connection, ws_id: str, root: str, gpu: dict[str, str]) -> None:
    conn.execute(
        """INSERT INTO workspace (workspace_id, repo_root, gpu_name, gpu_cc, driver, cuda_ver, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(workspace_id) DO UPDATE SET
             gpu_name = excluded.gpu_name, gpu_cc = excluded.gpu_cc,
             driver = excluded.driver, cuda_ver = excluded.cuda_ver""",
        (ws_id, root, gpu["gpu_name"], gpu["gpu_cc"], gpu["driver"], gpu["cuda_ver"], utcnow()),
    )
    conn.commit()


def workspace_row(conn: sqlite3.Connection, ws_id: str) -> sqlite3.Row:
    return conn.execute("SELECT * FROM workspace WHERE workspace_id = ?", (ws_id,)).fetchone()


def config_set(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO config (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    conn.commit()


def config_get(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM config WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def config_all(conn: sqlite3.Connection) -> dict[str, str]:
    return {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM config ORDER BY key")}


def register_benchmark(conn: sqlite3.Connection, bench_id: str, name: str, version: str,
                       inputs_hash: str, config_json: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO benchmark (bench_id, name, version, inputs_hash, config_json) "
        "VALUES (?, ?, ?, ?, ?)",
        (bench_id, name, version, inputs_hash, config_json),
    )
    conn.commit()


def insert_measurement(conn: sqlite3.Connection, measurement_id: str, bench_id: str, source: str,
                       gate: dict, metrics: dict[str, tuple[float, float | None, int | None]]) -> None:
    ts = utcnow()
    conn.execute(
        "INSERT INTO measurement_meta (measurement_id, bench_id, source, gate_json, measured_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (measurement_id, bench_id, source, json.dumps(gate), ts),
    )
    rows = [(measurement_id, bench_id, metric, v[0], v[1], v[2], ts, source)
            for metric, v in metrics.items()]
    conn.executemany(
        "INSERT INTO measurement (measurement_id, bench_id, metric, value, std, n_runs, measured_at, source) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()


def get_measurement(conn: sqlite3.Connection, measurement_id: str) -> tuple[sqlite3.Row, dict] | None:
    meta = conn.execute(
        "SELECT * FROM measurement_meta WHERE measurement_id = ?", (measurement_id,)
    ).fetchone()
    if meta is None:
        return None
    rows = conn.execute(
        "SELECT metric, value, std, n_runs FROM measurement WHERE measurement_id = ?",
        (measurement_id,),
    ).fetchall()
    return meta, {r["metric"]: {"value": r["value"], "std": r["std"], "n_runs": r["n_runs"]} for r in rows}


def latest_measurement(conn: sqlite3.Connection) -> tuple[sqlite3.Row, dict] | None:
    meta = conn.execute(
        "SELECT * FROM measurement_meta ORDER BY measured_at DESC, rowid DESC LIMIT 1"
    ).fetchone()
    if meta is None:
        return None
    return get_measurement(conn, meta["measurement_id"])


def metric_history(conn: sqlite3.Connection, metric: str) -> list[float]:
    rows = conn.execute(
        "SELECT value FROM measurement WHERE metric = ? ORDER BY measured_at", (metric,)
    ).fetchall()
    return [r["value"] for r in rows]


def get_baseline(conn: sqlite3.Connection, ws_id: str) -> str | None:
    row = conn.execute("SELECT baseline_measurement_id FROM workspace WHERE workspace_id = ?",
                       (ws_id,)).fetchone()
    return row["baseline_measurement_id"] if row else None


def set_baseline(conn: sqlite3.Connection, ws_id: str, measurement_id: str) -> None:
    conn.execute("UPDATE workspace SET baseline_measurement_id = ? WHERE workspace_id = ?",
                 (measurement_id, ws_id))
    conn.commit()


def insert_experiment(conn: sqlite3.Connection, exp: dict) -> None:
    conn.execute(
        """INSERT INTO experiment (exp_id, hypothesis, mode, target_file, diff_path, bench_id,
               baseline_measurement_id, measurement_id, target_metric, target_direction,
               verdict, reasons_json, promoted, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (exp["exp_id"], exp["hypothesis"], exp["mode"], exp.get("target_file"), exp.get("diff_path"),
         exp.get("bench_id"), exp.get("baseline_measurement_id"), exp.get("measurement_id"),
         exp.get("target_metric"), exp.get("target_direction"), exp["verdict"],
         json.dumps(exp.get("reasons", [])), 1 if exp.get("promoted") else 0, utcnow()),
    )
    conn.commit()


def list_experiments(conn: sqlite3.Connection, limit: int = 20,
                     verdict: str | None = None) -> list[sqlite3.Row]:
    if verdict:
        return conn.execute(
            "SELECT * FROM experiment WHERE verdict = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (verdict, limit),
        ).fetchall()
    return conn.execute(
        "SELECT * FROM experiment ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
    ).fetchall()


def get_experiment(conn: sqlite3.Connection, exp_id_prefix: str) -> sqlite3.Row | None:
    rows = conn.execute(
        "SELECT * FROM experiment WHERE exp_id = ? OR exp_id LIKE ?",
        (exp_id_prefix, exp_id_prefix + "%"),
    ).fetchall()
    return rows[0] if rows else None


def verdict_counts(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute("SELECT verdict, COUNT(*) AS n FROM experiment GROUP BY verdict").fetchall()
    return {r["verdict"]: r["n"] for r in rows}