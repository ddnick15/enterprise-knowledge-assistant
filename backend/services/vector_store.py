
import chromadb

from backend.services.embedding_service import EMBEDDING_MODEL


DB_PATH = "chroma_db"
COLLECTION_NAME = "enterprise_knowledge_bge_small_v1"


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=DB_PATH)

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            configuration={
                "hnsw": {"space": "cosine"}
            },
            metadata={
                "embedding_model": EMBEDDING_MODEL
            }
        )

        stored_model = self.collection.metadata.get("embedding_model")

        if stored_model != EMBEDDING_MODEL:
            raise RuntimeError(
                f"Collection uses {stored_model}, "
                f"but your configuration uses {EMBEDDING_MODEL}. "
                "Use a separate collection when changing models."
            )

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]]
    ):
        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match."
            )

        if not chunks:
            return

        ids = [chunk["chunk_id"] for chunk in chunks]
        texts = [chunk["text"] for chunk in chunks]

        cleaned_metadata = []

        for chunk in chunks:
            metadata = chunk["metadata"].copy()

            # Chroma metadata should not contain None.
            # A DOCX page_number is None, so omit it.
            metadata = {
                key: value
                for key, value in metadata.items()
                if value is not None
            }

            metadata["token_count"] = chunk["token_count"]
            cleaned_metadata.append(metadata)

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=cleaned_metadata
        )

    def existing_ids(self) -> set[str]:
        """Return indexed IDs, for this small local prototype."""
        result = self.collection.get(include=[])
        return set(result["ids"])
    
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        similarity_threshold: float | None = None
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if similarity_threshold is not None:
            if not -1.0 <= similarity_threshold <= 1.0:
                raise ValueError(
                    "similarity_threshold must be between -1 and 1"
                )

        total = self.collection.count()

        if total == 0:
            return []

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"]
        )

        matches = []

        for chunk_id, text, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0]
        ):
            similarity = 1.0 - float(distance)

            # Filter results below the threshold.
            if (
                similarity_threshold is not None
                and similarity < similarity_threshold
            ):
                continue

            matches.append({
                "chunk_id": chunk_id,
                "text": text,
                "metadata": metadata,
                "distance": float(distance),
                "similarity": similarity
            })

        return matches

    def count(self) -> int:
        return self.collection.count()
