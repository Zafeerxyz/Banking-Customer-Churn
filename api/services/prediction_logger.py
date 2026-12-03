import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

DB_PATH = Path("predictions.db")


def initialize_database():
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL,
                customer_input TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                churn_probability REAL NOT NULL,
                decision_threshold REAL NOT NULL,
                model_version TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def log_prediction(
    request_id,
    customer_input,
    prediction,
    churn_probability,
    decision_threshold,
    model_version,
    latency_ms,
):
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            """
            INSERT INTO predictions (
                request_id,
                customer_input,
                prediction,
                churn_probability,
                decision_threshold,
                model_version,
                latency_ms,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                request_id,
                json.dumps(customer_input),
                prediction,
                churn_probability,
                decision_threshold,
                str(model_version),
                latency_ms,
                datetime.now(UTC).isoformat(),
            ),
        )
