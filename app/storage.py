"""SQLite storage for saved results (standard library only, parameterised queries)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS saved_results (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at          TEXT NOT NULL,
    note                TEXT,
    symptoms            TEXT NOT NULL,
    status              TEXT NOT NULL,
    predictions         TEXT NOT NULL,
    recognised_symptoms TEXT NOT NULL,
    unknown_symptoms    TEXT NOT NULL,
    message             TEXT,
    model_version       TEXT
)
"""
JSON_COLUMNS = ("symptoms", "predictions", "recognised_symptoms", "unknown_symptoms")


class ResultStore:
    """Create, list, read and delete saved prediction results."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _to_dict(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for column in JSON_COLUMNS:
            item[column] = json.loads(item[column])
        return item

    def save(self, symptoms: list[str], result: dict[str, Any], note: str | None,
             model_version: str | None) -> dict[str, Any]:
        """Store one result and return it with its id and timestamp."""
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "INSERT INTO saved_results (created_at, note, symptoms, status, predictions,"
                " recognised_symptoms, unknown_symptoms, message, model_version)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (created_at, note, json.dumps(symptoms), result["status"],
                 json.dumps(result["predictions"]), json.dumps(result["recognised_symptoms"]),
                 json.dumps(result["unknown_symptoms"]), result.get("message"), model_version),
            )
            new_id = cursor.lastrowid
        return self.get(new_id)  # type: ignore[return-value]

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        """Most recent results first."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM saved_results ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._to_dict(r) for r in rows]

    def get(self, result_id: int) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM saved_results WHERE id = ?", (result_id,)).fetchone()
        return self._to_dict(row) if row else None

    def delete(self, result_id: int) -> bool:
        """Delete a result; returns False if it did not exist."""
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute("DELETE FROM saved_results WHERE id = ?", (result_id,))
        return cursor.rowcount > 0
