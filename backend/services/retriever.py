import re
from backend.services.embedding_service import (generate_query_embedding)
from backend.services.vector_store import VectorStore


def keywords(text: str) -> set[str]:
    """Simple words for our keyword-search baseline."""
    stopwords = {
        "the", "a", "an", "is", "are", "do", "does",
        "what", "how", "which", "of", "for", "to",
        "and", "in", "on", "at", "can", "i"
    }
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    return words - stopwords


class Retriever:
    def __init__(self):
        self.store = VectorStore()

    def semantic_search(
        self,
        question: str,
        top_k: int = 5,
        threshold: float = 0.65,
        source: str | None = None
    ) -> list[dict]:
        """Retrieve by meaning, optionally from one document."""

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not -1 <= threshold <= 1:
            raise ValueError("threshold must be between -1 and 1")

        if self.store.count() == 0:
            return []

        vector = generate_query_embedding(question)

        # Use Chroma's metadata filter when provided.
        where = {"source": source} if source else None

        result = self.store.collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, self.store.count()),
            where=where,
            include=["documents", "metadatas", "distances"]
        )

        matches = []

        for cid, text, meta, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0]
        ):
            similarity = 1.0 - float(distance)

            if similarity < threshold:
                continue

            matches.append({
                "chunk_id": cid,
                "text": text,
                "metadata": meta,
                "similarity": similarity
            })

        return matches

    def keyword_search(
        self,
        question: str,
        top_k: int = 5,
        source: str | None = None
    ) -> list[dict]:
        """
        Simple lexical baseline.
        Suitable for our small local collection.
        """

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_words = keywords(question)

        if not query_words:
            return []

        where = {"source": source} if source else None

        records = self.store.collection.get(
            where=where,
            include=["documents", "metadatas"]
        )

        matches = []

        for cid, text, meta in zip(
            records["ids"],
            records["documents"],
            records["metadatas"]
        ):
            shared = query_words & keywords(text)

            if not shared:
                continue

            score = len(shared) / len(query_words)

            matches.append({
                "chunk_id": cid,
                "text": text,
                "metadata": meta,
                "keyword_score": score
            })

        matches.sort(
            key=lambda item: item["keyword_score"],
            reverse=True
        )

        return matches[:top_k]

    def search(
        self,
        question: str,
        top_k: int = 5,
        threshold: float = 0.65,
        source: str | None = None,
        mode: str = "semantic"
    ) -> list[dict]:

        if mode == "semantic":
            return self.semantic_search(
                question, top_k, threshold, source
            )

        if mode == "keyword":
            return self.keyword_search(
                question, top_k, source
            )

        if mode != "hybrid":
            raise ValueError(
                "mode must be semantic, keyword, or hybrid"
            )

        # Retrieve from both systems.
        semantic = self.semantic_search(
            question, top_k, threshold, source
        )
        lexical = self.keyword_search(
            question, top_k, source
        )

        # Reciprocal Rank Fusion combines ranks, not
        # incomparable cosine and keyword scores.
        fused = {}

        for results in [semantic, lexical]:
            for rank, item in enumerate(results, start=1):
                cid = item["chunk_id"]

                if cid not in fused:
                    fused[cid] = {
                        **item,
                        "fusion_score": 0.0
                    }

                fused[cid]["fusion_score"] += (
                    1.0 / (60 + rank)
                )

        ranked = sorted(
            fused.values(),
            key=lambda item: item["fusion_score"],
            reverse=True
        )

        return ranked[:top_k]
