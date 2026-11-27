import json
from pathlib import Path
from backend.services.embedding_service import generate_embeddings
from backend.services.vector_store import VectorStore


CHUNKS_FILE = Path("data/chunks/sentence_300.json")
BATCH_SIZE = 20


def main():
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {CHUNKS_FILE}"
        )

    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    store = VectorStore()

    # Do not regenerate embeddings for existing IDs.
    indexed_ids = store.existing_ids()

    new_chunks = [
        chunk for chunk in chunks
        if chunk["chunk_id"] not in indexed_ids
    ]

    print(f"Total chunks in JSON: {len(chunks)}")
    print(f"Already indexed: {len(indexed_ids)}")
    print(f"New chunks to embed: {len(new_chunks)}")

    for start in range(0, len(new_chunks), BATCH_SIZE):
        batch = new_chunks[start:start + BATCH_SIZE]

        texts = [chunk["text"] for chunk in batch]

        print(
            f"Generating embeddings for "
            f"batch {start // BATCH_SIZE + 1}..."
        )

        embeddings = generate_embeddings(texts)

        print(f"Vector dimensions: {len(embeddings[0])}")

        store.add_chunks(batch, embeddings)

        print(f"Stored {len(batch)} chunks.")

    print("\nIndexing completed.")
    print(f"Total vectors in ChromaDB: {store.count()}")


if __name__ == "__main__":
    main()
