import hashlib
import logging
import sqlite3
import uuid
from pathlib import Path
from typing import Annotated
from fastapi import APIRouter, File, HTTPException, UploadFile
from backend.services.doc_loader import (DocumentProcessingError, load_document)
from backend.services.vector_store import VectorStore
from backend.services.text_cleaner import clean_text
from backend.services.chunking import sentence_chunking
from backend.services.embedding_service import generate_embeddings

router = APIRouter()
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = ROOT / "data" / "uploads"
DB_PATH = ROOT / "data" / "documents.db"

MAX_SIZE = 10 * 1024 * 1024  # 10 MB
ALLOWED = {".pdf", ".docx"}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def connect_db():
    return sqlite3.connect(DB_PATH)


def init_db():
    with connect_db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                stored_name TEXT NOT NULL,
                file_hash TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL,
                total_chunks INTEGER DEFAULT 0
            )
        """)


init_db()


@router.post("/documents/upload")
def upload_documents(
    files: Annotated[list[UploadFile], File()]):
    results = []

    for file in files:
        # Avoid using a user-supplied filename as a path.
        filename = Path(
            (file.filename or "").replace("\\", "/")
        ).name

        extension = Path(filename).suffix.lower()

        if extension not in ALLOWED:
            results.append({
                "filename": filename,
                "status": "rejected",
                "reason": "Only PDF and DOCX are supported"
            })
            continue

        content = file.file.read(MAX_SIZE + 1)

        if not content or len(content) > MAX_SIZE:
            results.append({
                "filename": filename,
                "status": "rejected",
                "reason": "File is empty or exceeds 10 MB"
            })
            continue

        file_hash = hashlib.sha256(content).hexdigest()

        with connect_db() as db:
            existing = db.execute(
                "SELECT id FROM documents WHERE file_hash = ?",
                (file_hash,)
            ).fetchone()

        if existing:
            results.append({
                "filename": filename,
                "document_id": existing[0],
                "status": "duplicate"
            })
            continue

        document_id = "doc_" + uuid.uuid4().hex[:12]
        stored_name = document_id + extension
        saved_path = UPLOAD_DIR / stored_name

        saved_path.write_bytes(content)

        # Validate actual readability, not just extension.
        try:
            load_document(str(saved_path))

        except DocumentProcessingError as error:
            saved_path.unlink(missing_ok=True)
            results.append({
                "filename": filename,
                "status": "rejected",
                "reason": str(error)
            })
            continue

        try:
            with connect_db() as db:
                db.execute(
                    """
                    INSERT INTO documents
                    (id, filename, stored_name, file_hash, status)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        filename,
                        stored_name,
                        file_hash,
                        "uploaded"
                    )
                )
        except sqlite3.IntegrityError:
            saved_path.unlink(missing_ok=True)
            results.append({
                "filename": filename,
                "status": "duplicate"
            })
            continue

        logger.info("Uploaded document: %s", document_id)

        results.append({
            "message": "Document uploaded successfully",
            "document_id": document_id,
            "filename": filename,
            "status": "uploaded"
        })

    return {"documents": results}


@router.get("/documents")
def list_documents():
    with connect_db() as db:
        rows = db.execute("""
            SELECT id, filename, status, total_chunks
            FROM documents
            ORDER BY rowid DESC
        """).fetchall()

    return [
        {
            "document_id": row[0],
            "filename": row[1],
            "status": row[2],
            "total_chunks": row[3]
        }
        for row in rows
    ]


@router.get("/documents/{document_id}")
def get_document(document_id: str):
    with connect_db() as db:
        row = db.execute(
            """
            SELECT id, filename, status, total_chunks
            FROM documents
            WHERE id = ?
            """,
            (document_id,)
        ).fetchone()

    if not row:
        raise HTTPException(404, "Document not found")

    return {
        "document_id": row[0],
        "filename": row[1],
        "status": row[2],
        "total_chunks": row[3]
    }




@router.post("/documents/ingest")
def ingest_document(document_id: str):

    # 1. Find the uploaded document.
    with connect_db() as db:
        row = db.execute(
            """
            SELECT filename, stored_name, status
            FROM documents WHERE id = ?
            """,
            (document_id,)
        ).fetchone()

        if not row:
            raise HTTPException(404, "Document not found")

        filename, stored_name, status = row

        if status == "completed":
            raise HTTPException(
                409, "Document already ingested"
            )

        if status == "processing":
            raise HTTPException(
                409, "Document is already processing"
            )

        # Mark as processing before starting.
        db.execute(
            """
            UPDATE documents
            SET status = 'processing'
            WHERE id = ?
            """,
            (document_id,)
        )

    file_path = UPLOAD_DIR / stored_name

    try:
        # 2. Extract text and preserve page metadata.
        sections = load_document(str(file_path))
        chunks = []

        for section in sections:
            cleaned = clean_text(section["text"])

            if not cleaned:
                continue

            metadata = {
                **section["metadata"],
                "source": filename,
                "document_id": document_id
            }

            # 3. Generate sentence-based chunks.
            new_chunks = sentence_chunking(
                text=cleaned,
                metadata=metadata,
                chunk_size=300,
                overlap=50
            )

            chunks.extend(new_chunks)

        if not chunks:
            raise ValueError("No usable text chunks found")

        # 4. Save embeddings in batches.
        store = VectorStore()
        batch_size = 16

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]

            texts = [item["text"] for item in batch]

            embeddings = generate_embeddings(texts)

            # Each uploaded document gets unique chunk IDs.
            ids = [
                f"{document_id}_chunk_{start + i}"
                for i in range(len(batch))
            ]

            metadatas = []

            for item in batch:
                metadata = {
                    **item["metadata"],
                    "document_id": document_id,
                    "source": filename
                }

                # ChromaDB cannot store None metadata.
                metadata = {
                    key: value
                    for key, value in metadata.items()
                    if value is not None
                }

                metadatas.append(metadata)

            store.collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas
            )

        # PDF pages are available from loader metadata.
        pages = {
            section["metadata"].get("page_number")
            for section in sections
            if section["metadata"].get("page_number")
        }

        total_pages = len(pages) if pages else None

        # 5. Mark document as completed.
        with connect_db() as db:
            db.execute(
                """
                UPDATE documents
                SET status = ?, total_chunks = ?
                WHERE id = ?
                """,
                ("completed", len(chunks), document_id)
            )

        logger.info(
            "Ingested %s: %d chunks",
            filename, len(chunks)
        )

        return {
            "document_id": document_id,
            "status": "completed",
            "total_pages": total_pages,
            "total_chunks": len(chunks)
        }

    except Exception:
        logger.exception(
            "Document ingestion failed: %s",
            document_id
        )

        # Clean up vectors from a partially failed ingestion.
        try:
            store = VectorStore()
            store.collection.delete(
                where={"document_id": document_id}
            )
        except Exception:
            logger.exception(
                "Unable to clean up partial vectors"
            )

        with connect_db() as db:
            db.execute(
                """
                UPDATE documents
                SET status = 'failed', total_chunks = 0
                WHERE id = ?
                """,
                (document_id,)
            )

        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed. Check server logs."
        )


@router.delete("/documents/{document_id}")
def delete_document(document_id: str):
    with connect_db() as db:
        row = db.execute(
            """
            SELECT stored_name FROM documents
            WHERE id = ?
            """,
            (document_id,)
        ).fetchone()

    if not row:
        raise HTTPException(404, "Document not found")

    # Only delete vectors tagged with this document ID.
    # Existing manually indexed documents are untouched.
    try:
        store = VectorStore()
        store.collection.delete(
            where={"document_id": document_id}
        )
    except Exception:
        logger.exception("Vector deletion failed")
        raise HTTPException(
            500, "Unable to delete document vectors"
        )

    saved_path = UPLOAD_DIR / row[0]
    saved_path.unlink(missing_ok=True)

    with connect_db() as db:
        db.execute(
            "DELETE FROM documents WHERE id = ?",
            (document_id,)
        )

    logger.info("Deleted document: %s", document_id)

    return {
        "document_id": document_id,
        "status": "deleted"
    }
