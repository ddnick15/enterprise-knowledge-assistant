from backend.services.embedding_service import (
    generate_query_embedding
)
from backend.services.vector_store import VectorStore


TOP_K = 5
SIMILARITY_THRESHOLD = 0.65


def main():
    store = VectorStore()

    if store.count() == 0:
        print("Vector database is empty.")
        print("Run python build_vector_db.py first.")
        return

    print(f"Searchable chunks: {store.count()}")

    while True:
        question = input(
            "\nEnter your question (or 'exit'): "
        ).strip()

        if question.lower() in {"exit", "quit"}:
            print("Exiting semantic search.")
            break

        if not question:
            continue

        # Step 1: Convert the question to a vector.
        query_vector = generate_query_embedding(question)

        # Step 2: Retrieve the closest chunks.
        results = store.search(
            query_embedding=query_vector,
            top_k=TOP_K,
            similarity_threshold=SIMILARITY_THRESHOLD
        )

        if not results:
            print(
                "\nNo chunks passed the similarity threshold."
            )
            print(
                "The available documents may not contain "
                "sufficiently relevant information."
            )
            continue

        # Step 3: Display the results.
        for rank, result in enumerate(results, start=1):
            metadata = result["metadata"]

            source = metadata.get("source", "Unknown")
            page = metadata.get("page_number", "N/A")
            similarity = result["similarity"]

            print("\n" + "=" * 65)
            print(f"RESULT #{rank}")
            print(f"Source: {source}")
            print(f"Page: {page}")
            print(f"Cosine similarity: {similarity:.4f}")
            print(f"Cosine distance: {result['distance']:.4f}")
            print(f"Chunk ID: {result['chunk_id']}")

            print("\nText:")
            print(result["text"][:700])


if __name__ == "__main__":
    main()
