"""SQLite database connection manager and schema initialization."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

from app.exceptions import DatabaseError

DOCUMENTS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    name_normalized TEXT NOT NULL,
    category TEXT NOT NULL,
    category_normalized TEXT NOT NULL,
    description TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (name_normalized, category_normalized)
);

CREATE INDEX IF NOT EXISTS idx_documents_category_normalized
    ON documents (category_normalized);

CREATE TABLE IF NOT EXISTS document_embeddings (
    document_id INTEGER PRIMARY KEY,
    model_name TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    vector BLOB NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);
"""


class DatabaseManager:
    """Manages SQLite connections, schema setup, and liveness checks."""

    def __init__(self, database_path: str) -> None:
        self.database_path = database_path

    def _ensure_parent_dir(self) -> None:
        """Create the database parent directory for file-backed SQLite paths."""
        if self.database_path == ":memory:" or self.database_path.startswith("file:"):
            return
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection with commit/rollback handling."""
        conn: sqlite3.Connection | None = None
        try:
            self._ensure_parent_dir()
            conn = sqlite3.connect(self.database_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            if self.database_path != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except sqlite3.IntegrityError:
            if conn is not None:
                conn.rollback()
            raise
        except sqlite3.Error as exc:
            if conn is not None:
                conn.rollback()
            raise DatabaseError(
                "Database operation failed.",
                details={"reason": str(exc)},
            ) from exc
        finally:
            if conn is not None:
                conn.close()

    def initialize_schema(self) -> None:
        """Create required tables and indexes if they do not already exist."""
        with self.connection() as conn:
            conn.executescript(DOCUMENTS_SCHEMA_SQL)

    def check_connection(self) -> bool:
        """Execute a lightweight query to verify SQLite connectivity."""
        with self.connection() as conn:
            row = conn.execute("SELECT 1 AS ok;").fetchone()
            return bool(row and row["ok"] == 1)
