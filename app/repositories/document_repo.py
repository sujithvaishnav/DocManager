"""SQLite repository for document persistence."""

from dataclasses import dataclass
import re
import sqlite3

from app.exceptions import DuplicateDocumentError
from app.repositories.database import DatabaseManager


def normalize_key(value: str) -> str:
    """Normalize text for case- and whitespace-insensitive matching."""
    return re.sub(r"\s+", " ", value.strip().lower())


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """Internal representation of a persisted document row."""

    id: int
    name: str
    name_normalized: str
    category: str
    category_normalized: str
    description: str
    content: str
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class EmbeddingRecord:
    """Internal representation of a persisted document embedding row."""

    document_id: int
    model_name: str
    dimension: int
    vector: bytes
    updated_at: str


def _row_to_record(row: sqlite3.Row) -> DocumentRecord:
    """Convert a SQLite row into an immutable DocumentRecord."""
    return DocumentRecord(
        id=int(row["id"]),
        name=str(row["name"]),
        name_normalized=str(row["name_normalized"]),
        category=str(row["category"]),
        category_normalized=str(row["category_normalized"]),
        description=str(row["description"]),
        content=str(row["content"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


class DocumentRepository:
    """Encapsulates parameterized SQLite CRUD queries for documents."""

    _SELECT_COLS = (
        "id, name, name_normalized, category, category_normalized, "
        "description, content, created_at, updated_at"
    )

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create(
        self,
        *,
        name: str,
        category: str,
        description: str,
        content: str,
        created_at: str,
        updated_at: str,
    ) -> DocumentRecord:
        """Insert a new document row and return the persisted record."""
        name_norm = normalize_key(name)
        cat_norm = normalize_key(category)
        try:
            with self.db.connection() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO documents (
                        name, name_normalized, category, category_normalized,
                        description, content, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        name.strip(),
                        name_norm,
                        category.strip(),
                        cat_norm,
                        description.strip(),
                        content.strip(),
                        created_at,
                        updated_at,
                    ),
                )
                new_id = cursor.lastrowid
                row = conn.execute(
                    f"SELECT {self._SELECT_COLS} FROM documents WHERE id = ?;",
                    (new_id,),
                ).fetchone()
        except sqlite3.IntegrityError as exc:
            raise DuplicateDocumentError(
                f"A document named '{name.strip()}' already exists in category '{category.strip()}'.",
                details={"name": name.strip(), "category": category.strip()},
            ) from exc

        assert row is not None
        return _row_to_record(row)

    def get_by_id(self, doc_id: int) -> DocumentRecord | None:
        """Fetch a single document by ID, or None if absent."""
        with self.db.connection() as conn:
            row = conn.execute(
                f"SELECT {self._SELECT_COLS} FROM documents WHERE id = ?;",
                (doc_id,),
            ).fetchone()
        return _row_to_record(row) if row is not None else None

    def list_all(self, category: str | None = None) -> list[DocumentRecord]:
        """List all documents ordered by ID, optionally filtered by category."""
        with self.db.connection() as conn:
            if category is not None and category.strip():
                rows = conn.execute(
                    f"""
                    SELECT {self._SELECT_COLS}
                    FROM documents
                    WHERE category_normalized = ?
                    ORDER BY id ASC;
                    """,
                    (normalize_key(category),),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT {self._SELECT_COLS} FROM documents ORDER BY id ASC;"
                ).fetchall()
        return [_row_to_record(r) for r in rows]

    def list_by_category(
        self,
        category: str,
        *,
        exclude_id: int | None = None,
    ) -> list[DocumentRecord]:
        """List documents in a normalized category, optionally excluding one ID."""
        cat_norm = normalize_key(category)
        with self.db.connection() as conn:
            if exclude_id is not None:
                rows = conn.execute(
                    f"""
                    SELECT {self._SELECT_COLS}
                    FROM documents
                    WHERE category_normalized = ? AND id != ?
                    ORDER BY id ASC;
                    """,
                    (cat_norm, exclude_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT {self._SELECT_COLS}
                    FROM documents
                    WHERE category_normalized = ?
                    ORDER BY id ASC;
                    """,
                    (cat_norm,),
                ).fetchall()
        return [_row_to_record(r) for r in rows]

    def update(
        self,
        doc_id: int,
        *,
        name: str,
        category: str,
        description: str,
        content: str,
        updated_at: str,
    ) -> DocumentRecord | None:
        """Update an existing document row and return the updated record."""
        name_norm = normalize_key(name)
        cat_norm = normalize_key(category)
        try:
            with self.db.connection() as conn:
                cursor = conn.execute(
                    """
                    UPDATE documents
                    SET name = ?,
                        name_normalized = ?,
                        category = ?,
                        category_normalized = ?,
                        description = ?,
                        content = ?,
                        updated_at = ?
                    WHERE id = ?;
                    """,
                    (
                        name.strip(),
                        name_norm,
                        category.strip(),
                        cat_norm,
                        description.strip(),
                        content.strip(),
                        updated_at,
                        doc_id,
                    ),
                )
                if cursor.rowcount == 0:
                    return None
                conn.execute(
                    "DELETE FROM document_embeddings WHERE document_id = ?;",
                    (doc_id,),
                )
                row = conn.execute(
                    f"SELECT {self._SELECT_COLS} FROM documents WHERE id = ?;",
                    (doc_id,),
                ).fetchone()
        except sqlite3.IntegrityError as exc:
            raise DuplicateDocumentError(
                f"A document named '{name.strip()}' already exists in category '{category.strip()}'.",
                details={"name": name.strip(), "category": category.strip()},
            ) from exc

        return _row_to_record(row) if row is not None else None

    def delete(self, doc_id: int) -> bool:
        """Delete a document by ID; return True if a row was removed."""
        with self.db.connection() as conn:
            cursor = conn.execute("DELETE FROM documents WHERE id = ?;", (doc_id,))
            return cursor.rowcount > 0

    def count(self) -> int:
        """Return total number of stored documents."""
        with self.db.connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM documents;").fetchone()
        return int(row["total"]) if row is not None else 0

    def upsert_embedding(
        self,
        *,
        document_id: int,
        model_name: str,
        dimension: int,
        vector: bytes,
        updated_at: str,
    ) -> None:
        """Insert or update a cached embedding vector for an existing document."""
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO document_embeddings (
                    document_id, model_name, dimension, vector, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    model_name = excluded.model_name,
                    dimension = excluded.dimension,
                    vector = excluded.vector,
                    updated_at = excluded.updated_at;
                """,
                (document_id, model_name, dimension, sqlite3.Binary(vector), updated_at),
            )

    def list_embeddings(self) -> dict[int, EmbeddingRecord]:
        """Return all persisted document embeddings keyed by document_id."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT document_id, model_name, dimension, vector, updated_at
                FROM document_embeddings
                ORDER BY document_id ASC;
                """
            ).fetchall()
        return {
            int(row["document_id"]): EmbeddingRecord(
                document_id=int(row["document_id"]),
                model_name=str(row["model_name"]),
                dimension=int(row["dimension"]),
                vector=bytes(row["vector"]),
                updated_at=str(row["updated_at"]),
            )
            for row in rows
        }
