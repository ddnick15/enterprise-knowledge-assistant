import argparse
import re
from backend.services.retriever import Retriever
from backend.services.prompt_builder import (FALLBACK_ANSWER,build_messages)
from backend.services.llm_service import (generate_answer,LLMServiceError)


def answer_question(
    question: str,
    retriever: Retriever,
    top_k: int = 5,
    threshold: float = 0.60,
    source: str | None = None,
    mode: str = "semantic"
) -> dict:
    """Run retrieval, prompting and generation."""

    results = retriever.search(
        question=question,
        top_k=top_k,
        threshold=threshold,
        source=source,
        mode=mode
    )

    if not results:
        return {
            "answer": FALLBACK_ANSWER,
            "sources": []
        }

    messages = build_messages(question, results)
    answer = generate_answer(messages)

    # Accept only source IDs that exist in retrieved context.
    cited_indices = {
        int(number)
        for number in re.findall(r"\[S(\d+)\]", answer)
    }

    valid_indices = {
        index
        for index in cited_indices
        if 1 <= index <= len(results)
    }

    if not valid_indices:
        # Avoid displaying an untraceable answer.
        return {
            "answer": FALLBACK_ANSWER,
            "sources": []
        }

    # Remove invalid source labels if generated.
    def validate_citation(match):
        index = int(match.group(1))
        return match.group(0) if index in valid_indices else ""

    answer = re.sub(
        r"\[S(\d+)\]",
        validate_citation,
        answer
    )

    sources = []

    for index in sorted(valid_indices):
        item = results[index - 1]
        metadata = item["metadata"]

        sources.append({
            "id": f"S{index}",
            "document": metadata.get(
                "source", "Unknown"
            ),
            "page": metadata.get("page_number"),
            "excerpt": item["text"][:350]
        })

    return {
        "answer": answer,
        "sources": sources
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["semantic", "keyword", "hybrid"],
        default="semantic"
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--threshold", type=float, default=0.60
    )
    parser.add_argument(
        "--source", type=str, default=None
    )

    args = parser.parse_args()

    retriever = Retriever()

    if retriever.store.count() == 0:
        print("No indexed documents. Build ChromaDB first.")
        return

    print("\nEnterprise Knowledge Assistant")
    print(f"Indexed chunks: {retriever.store.count()}")
    print(f"Retrieval mode: {args.mode}")
    print("Type 'exit' to stop.")

    history = []

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        try:
            response = answer_question(
                question=question,
                retriever=retriever,
                top_k=args.top_k,
                threshold=args.threshold,
                source=args.source,
                mode=args.mode
            )

        except LLMServiceError as error:
            print(f"\nLLM error: {error}")
            continue

        except Exception as error:
            print(f"\nRetrieval error: {error}")
            continue

        print("\nAssistant:")
        print(response["answer"])

        if response["sources"]:
            print("\nSources:")

            for source in response["sources"]:
                print(
                    f"\n[{source['id']}] "
                    f"{source['document']} "
                    f"(Page: {source['page'] or 'N/A'})"
                )
                print(f"Excerpt: {source['excerpt']}")

        history.append({
            "question": question,
            "answer": response["answer"],
            "sources": response["sources"]
        })

    print(f"\nSession ended. {len(history)} exchanges recorded.")


if __name__ == "__main__":
    main()
