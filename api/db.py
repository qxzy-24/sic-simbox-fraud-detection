"""Database helpers for alerts and analyst-reviewed case summaries."""

import json
import os

from copy import deepcopy

import psycopg
from psycopg.rows import dict_row


KEYS = (
    "run_id",
    "sim_id",
    "window_hours",
    "observation_day",
)

COLS = KEYS + (
    "score",
    "model_name",
    "explanation",
)

_memory: list[dict] = []




def _url():
    return os.getenv("DATABASE_URL")


def _query(sql, params=()):
    with psycopg.connect(
        _url(),
        row_factory=dict_row,
    ) as conn:
        cursor = conn.execute(sql, params)
        return cursor.fetchall() if cursor.description else []


def _decode_alert(row):
    """Decode JSON stored in TEXT columns."""

    result = dict(row)

    for field in ("explanation", "summary"):
        value = result.get(field)

        if isinstance(value, str):
            result[field] = json.loads(value)

    return result




def init_db():
    if not _url():
        return

    _query("""
        CREATE TABLE IF NOT EXISTS alerts (
            id SERIAL PRIMARY KEY,
            run_id TEXT,
            sim_id TEXT,
            window_hours INT,
            observation_day INT,
            score DOUBLE PRECISION,
            model_name TEXT,
            status TEXT NOT NULL DEFAULT 'open',
            UNIQUE (
                run_id,
                sim_id,
                window_hours,
                observation_day
            )
        )
    """)

    _query("""
        ALTER TABLE alerts
        ADD COLUMN IF NOT EXISTS explanation TEXT
    """)

    _query("""
        ALTER TABLE alerts
        ADD COLUMN IF NOT EXISTS summary TEXT
    """)


# =========================================================
# SAVE ALERTS
# =========================================================

# Insert or update one alert. The fraud-review status is never touched.
# The saved summary is reset when the score, model or explanation changes.
UPSERT_SQL = f"""
    INSERT INTO alerts (
        {",".join(COLS)}
    )
    VALUES (
        {",".join(["%s"] * len(COLS))}
    )
    ON CONFLICT (
        {",".join(KEYS)}
    )
    DO UPDATE SET
        summary = CASE
            WHEN alerts.score
                IS DISTINCT FROM EXCLUDED.score
            OR alerts.model_name
                IS DISTINCT FROM EXCLUDED.model_name
            OR alerts.explanation
                IS DISTINCT FROM EXCLUDED.explanation
            THEN NULL
            ELSE alerts.summary
        END,
        score = EXCLUDED.score,
        model_name = EXCLUDED.model_name,
        explanation = EXCLUDED.explanation
"""


def _row_values(alert: dict) -> list:
    return [
        (
            json.dumps(alert[column], allow_nan=False)
            if column == "explanation" and alert[column] is not None
            else alert[column]
        )
        for column in COLS
    ]


def _save_in_memory(alert: dict):
    """In-memory storage for local tests and demos."""

    for row in _memory:
        if all(row[key] == alert[key] for key in KEYS):
            changed = (
                row["score"] != alert["score"]
                or row["model_name"] != alert["model_name"]
                or row.get("explanation") != alert["explanation"]
            )

            row.update({
                column: deepcopy(alert[column])
                for column in COLS
            })

            if changed:
                row["summary"] = None

            return

    _memory.append({
        **{
            column: deepcopy(alert[column])
            for column in COLS
        },
        "id": len(_memory) + 1,
        "status": "open",
        "summary": None,
    })


def save_alerts(alerts: list[dict]):
    """
    Insert or update many alerts using ONE database connection.

    Preserves each alert's fraud-review status and invalidates
    a summary if the score, model or explanation changes.
    """

    alerts = [
        {**alert, "explanation": alert.get("explanation")}
        for alert in alerts
    ]

    if not alerts:
        return

    if _url():
        values = [_row_values(alert) for alert in alerts]

        with psycopg.connect(_url()) as conn:
            with conn.cursor() as cursor:
                cursor.executemany(UPSERT_SQL, values)

        return

    for alert in alerts:
        _save_in_memory(alert)


def save_alert(alert: dict):
    """Insert or update a single alert."""

    save_alerts([alert])


def list_alerts():
    if _url():
        rows = _query(
            "SELECT * FROM alerts ORDER BY score DESC"
        )
        return [_decode_alert(row) for row in rows]

    return sorted(
        _memory,
        key=lambda row: -row["score"],
    )


def get_alert(alert_id: int):
    """Retrieve an alert and its saved explanation."""

    if _url():
        rows = _query(
            "SELECT * FROM alerts WHERE id = %s",
            (alert_id,),
        )

        return _decode_alert(rows[0]) if rows else None

    for row in _memory:
        if row["id"] == alert_id:
            return row

    return None




def set_status(alert_id: int, status: str) -> bool:
    if _url():
        return bool(
            _query(
                """
                UPDATE alerts
                SET status = %s
                WHERE id = %s
                RETURNING id
                """,
                (status, alert_id),
            )
        )

    for row in _memory:
        if row["id"] == alert_id:
            row["status"] = status
            return True

    return False




def save_summary_if_absent(
    alert_id: int,
    summary: dict,
) -> bool:
    """
    Save a draft only when no summary exists.

    Prevents accidental overwriting of an
    existing or approved summary.
    """

    if _url():
        return bool(
            _query(
                """
                UPDATE alerts
                SET summary = %s
                WHERE id = %s
                  AND summary IS NULL
                RETURNING id
                """,
                (
                    json.dumps(summary, allow_nan=False),
                    alert_id,
                ),
            )
        )

    alert = get_alert(alert_id)

    if alert is None:
        return False

    if alert.get("summary") is not None:
        return False

    alert["summary"] = deepcopy(summary)

    return True




def save_reviewed_summary(
    alert_id: int,
    reviewed_summary: dict,
) -> bool:
    """
    Save approval or rejection of a pending summary.

    This does not update the fraud alert status.
    """

    if reviewed_summary.get("review_status") not in {
        "approved",
        "rejected",
    }:
        raise ValueError(
            "Expected an approved or rejected summary."
        )

    if _url():
        return bool(
            _query(
                """
                UPDATE alerts
                SET summary = %s
                WHERE id = %s
                  AND summary IS NOT NULL
                  AND summary::jsonb ->> 'review_status'
                      = 'pending_review'
                  AND summary::jsonb ->> 'summary_id'
                      = %s
                RETURNING id
                """,
                (
                    json.dumps(
                        reviewed_summary,
                        allow_nan=False,
                    ),
                    alert_id,
                    reviewed_summary["summary_id"],
                ),
            )
        )

    alert = get_alert(alert_id)

    if alert is None:
        return False

    existing = alert.get("summary")

    if existing is None:
        return False

    if existing.get("review_status") != "pending_review":
        return False

    if (
        existing.get("summary_id")
        != reviewed_summary.get("summary_id")
    ):
        return False

    alert["summary"] = deepcopy(reviewed_summary)

    return True
