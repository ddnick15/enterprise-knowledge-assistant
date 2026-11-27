import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "document_registry.sqlite3"


def connect():
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    """Create the registry table if it does not exist."""

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with closing(connect()) as db:
        with db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    file_size INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'uploaded',
                    total_pages INTEGER DEFAULT 0,
                    total_chunks INTEGER DEFAULT 0,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)


def register_document(
    filename: str,
    stored_path: str,
    file_type: str,
    sha256: str,
    file_size: int,
    document_id: str | None = None
) -> dict:
    """Register an uploaded document."""

    document_id = document_id or f"doc_{uuid4().hex}"
    now = datetime.now(timezone.utc).isoformat()

    with closing(connect()) as db:
        with db:
            db.execute("""
                INSERT INTO documents (
                    document_id, filename, stored_path,
                    file_type, sha256, file_size, status,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'uploaded', ?, ?)
            """, (
                document_id,
                filename,
                stored_path,
                file_type,
                sha256,
                file_size,
                now,
                now
            ))

    return get_document(document_id)


def get_document(document_id: str) -> dict | None:
    with closing(connect()) as db:
        row = db.execute(
            "SELECT * FROM documents WHERE document_id = ?",
            (document_id,)
        ).fetchone()

    return dict(row) if row else None


def find_by_hash(sha256: str) -> dict | None:
    with closing(connect()) as db:
        row = db.execute(
            "SELECT * FROM documents WHERE sha256 = ?",
            (sha256,)
        ).fetchone()

    return dict(row) if row else None


def list_documents() -> list[dict]:
    with closing(connect()) as db:
        rows = db.execute("""
            SELECT * FROM documents
            ORDER BY created_at DESC
        """).fetchall()

    return [dict(row) for row in rows]


def update_document_status(
    document_id: str,
    status: str,
    total_pages: int | None = None,
    total_chunks: int | None = None,
    error_message: str | None = None
):
    """Reusable for future ingest and delete workflows."""

    allowed = {
        "uploaded", "processing",
        "completed", "failed", "deleting"
    }

    if status not in allowed:
        raise ValueError(f"Invalid document status: {status}")

    now = datetime.now(timezone.utc).isoformat()

    with closing(connect()) as db:
        with db:
            cursor = db.execute("""
                UPDATE documents
                SET status = ?,
                    total_pages = COALESCE(?, total_pages),
                    total_chunks = COALESCE(?, total_chunks),
                    error_message = ?,
                    updated_at = ?
                WHERE document_id = ?
            """, (
                status,
                total_pages,
                total_chunks,
                error_message,
                now,
                document_id
            ))

    return cursor.rowcount > 0


def delete_document_record(document_id: str) -> bool:
    """Registry removal; vector cleanup must happen first."""

    with closing(connect()) as db:
        with db:
            cursor = db.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,)
            )

    return cursor.rowcount > 0
