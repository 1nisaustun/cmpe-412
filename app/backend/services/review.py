"""Human-in-the-Loop review queue, stored in a SQLite file.

When a prediction is uncertain (confidence below the threshold, or no
confidence at all), POST /classify opens a review ticket here. A support agent
then either approves the model's category or corrects it. The final category
decides the department the email goes to.

Ticket life cycle:   pending --approve--> approved
                     pending --correct--> corrected
"""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PENDING, APPROVED, CORRECTED = "pending", "approved", "corrected"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at           TEXT NOT NULL,
    subject              TEXT NOT NULL,
    body                 TEXT NOT NULL,
    model_key            TEXT NOT NULL,
    model_name           TEXT NOT NULL,
    predicted_category   TEXT NOT NULL,
    confidence           REAL,                -- NULL when the model gives no score
    confidence_type      TEXT NOT NULL,
    suggested_department TEXT NOT NULL,
    reason               TEXT NOT NULL,
    status               TEXT NOT NULL DEFAULT 'pending',
    final_category       TEXT,
    final_department     TEXT,
    reviewer_note        TEXT,
    reviewed_at          TEXT
)
"""


class ReviewNotFoundError(KeyError):
    """No ticket with this id."""


class ReviewAlreadyResolvedError(RuntimeError):
    """The ticket was already approved or corrected."""


@dataclass(frozen=True)
class Review:
    id: int
    created_at: str
    subject: str
    body: str
    model_key: str
    model_name: str
    predicted_category: str
    confidence: float | None
    confidence_type: str
    suggested_department: str
    reason: str
    status: str
    final_category: str | None
    final_department: str | None
    reviewer_note: str | None
    reviewed_at: str | None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ReviewStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(_SCHEMA)

    def _connect(self):
        # A short-lived connection per operation is safe with FastAPI's worker threads.
        # closing() closes it; "with conn" inside commits the transaction.
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return _Transaction(conn)

    # -------------------------------------------------------------- writes
    def create(self, *, subject: str, body: str, model_key: str, model_name: str,
               predicted_category: str, confidence: float | None, confidence_type: str,
               suggested_department: str, reason: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO reviews (created_at, subject, body, model_key, model_name, predicted_category,"
                " confidence, confidence_type, suggested_department, reason)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (_now(), subject, body, model_key, model_name, predicted_category, confidence,
                 confidence_type, suggested_department, reason),
            )
            return cursor.lastrowid

    def resolve(self, review_id: int, *, status: str, final_category: str, final_department: str,
                note: str | None) -> Review:
        """Approve or correct a pending ticket."""
        if status not in (APPROVED, CORRECTED):
            raise ValueError(f"status must be '{APPROVED}' or '{CORRECTED}'")
        with self._connect() as conn:
            # Only a pending ticket is updated, so two agents cannot both resolve it.
            updated = conn.execute(
                "UPDATE reviews SET status = ?, final_category = ?, final_department = ?, reviewer_note = ?,"
                " reviewed_at = ? WHERE id = ? AND status = ?",
                (status, final_category, final_department, note, _now(), review_id, PENDING),
            ).rowcount
        if updated == 0:
            current = self.get(review_id)  # raises ReviewNotFoundError if missing
            raise ReviewAlreadyResolvedError(f"Review {review_id} is already {current.status}.")
        return self.get(review_id)

    # --------------------------------------------------------------- reads
    def get(self, review_id: int) -> Review:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM reviews WHERE id = ?", (review_id,)).fetchone()
        if row is None:
            raise ReviewNotFoundError(review_id)
        return Review(**dict(row))

    def list(self, status: str | None = None, limit: int = 100) -> list[Review]:
        query, params = "SELECT * FROM reviews", []
        if status:
            query, params = query + " WHERE status = ?", [status]
        # Pending tickets: oldest first (first in, first out). History: newest first.
        query += " ORDER BY id ASC" if status == PENDING else " ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(query + " LIMIT ?", (*params, limit)).fetchall()
        return [Review(**dict(row)) for row in rows]

    def counts(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute("SELECT status, COUNT(*) FROM reviews GROUP BY status").fetchall()
        counts = {PENDING: 0, APPROVED: 0, CORRECTED: 0}
        counts.update({status: n for status, n in rows})
        return counts


class _Transaction:
    """`with store._connect() as conn:` commits on success, rolls back on error, always closes."""

    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    def __enter__(self) -> sqlite3.Connection:
        return self._conn

    def __exit__(self, exc_type, exc, tb):
        with closing(self._conn):
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
        return False
