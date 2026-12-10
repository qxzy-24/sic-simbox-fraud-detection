import os

import psycopg
from psycopg.rows import dict_row

KEYS = ("run_id", "sim_id", "window_hours", "observation_day")
COLS = KEYS + ("score", "model_name")
_memory: list[dict] = []


def _url():
    return os.getenv("DATABASE_URL")


def _query(sql, params=()):
    with psycopg.connect(_url(), row_factory=dict_row) as conn:
        cur = conn.execute(sql, params)
        return cur.fetchall() if cur.description else []


def init_db():
    if _url():
        _query("""CREATE TABLE IF NOT EXISTS alerts (
            id SERIAL PRIMARY KEY, run_id TEXT, sim_id TEXT,
            window_hours INT, observation_day INT,
            score DOUBLE PRECISION, model_name TEXT,
            status TEXT NOT NULL DEFAULT 'open',
            UNIQUE (run_id, sim_id, window_hours, observation_day))""")


def save_alert(alert: dict):
    """Insert or rescore an alert. The analyst's decision is never overwritten."""
    if _url():
        _query(
            f"INSERT INTO alerts ({','.join(COLS)}) VALUES (%s,%s,%s,%s,%s,%s) "
            f"ON CONFLICT ({','.join(KEYS)}) DO UPDATE "
            "SET score = EXCLUDED.score, model_name = EXCLUDED.model_name",
            [alert[c] for c in COLS],
        )
        return
    for row in _memory:
        if all(row[k] == alert[k] for k in KEYS):
            row.update({c: alert[c] for c in COLS})
            return
    _memory.append({**{c: alert[c] for c in COLS}, "id": len(_memory) + 1, "status": "open"})


def list_alerts():
    if _url():
        return _query("SELECT * FROM alerts ORDER BY score DESC")
    return sorted(_memory, key=lambda r: -r["score"])


def set_status(alert_id: int, status: str) -> bool:
    if _url():
        return bool(_query("UPDATE alerts SET status=%s WHERE id=%s RETURNING id", (status, alert_id)))
    for row in _memory:
        if row["id"] == alert_id:
            row["status"] = status
            return True
    return False
