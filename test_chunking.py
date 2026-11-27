
import json
from pathlib import Path

from backend.services.chunking import (
    fixed_size_chunking,
    sentence_chunking,
)

# INPUT_FOLDER = Path(r"E:\01 AI_DATA SCIENCE\PROJECTS\RAG\data\processed")
# OUTPUT_FOLDER = Path(r"E:\01 AI_DATA SCIENCE\PROJECTS\RAG\data\chunks")

# Automatically locate the RAG project folder.
PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FOLDER = PROJECT_ROOT / "data" / "processed"
OUTPUT_FOLDER = PROJECT_ROOT / "data" / "chunks"

CHUNK_SIZES = [300, 500, 800]
OVERLAP = 50

STRATEGIES = {
    "fixed": fixed_size_chunking,
    "sentence": sentence_chunking
}


def run_experiments():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    json_files = sorted(INPUT_FOLDER.glob("*.json"))

    if not json_files:
        print("No processed JSON files found.")
        return

    for chunk_size in CHUNK_SIZES:
        for strategy_name, chunk_function in STRATEGIES.items():

            all_chunks = []

            for json_path in json_files:
                with json_path.open(
                    "r", encoding="utf-8"
                ) as file:
                    document = json.load(file)

                for section in document["sections"]:
                    chunks = chunk_function(
                        text=section["text"],
                        metadata=section["metadata"],
                        chunk_size=chunk_size,
                        overlap=OVERLAP
                    )

                    all_chunks.extend(chunks)

            output_file = OUTPUT_FOLDER / (
                f"{strategy_name}_{chunk_size}.json"
            )

            with output_file.open(
                "w", encoding="utf-8"
            ) as file:
                json.dump(
                    all_chunks,
                    file,
                    indent=2,
                    ensure_ascii=False
                )

            token_counts = [
                chunk["token_count"]
                for chunk in all_chunks
            ]

            average_tokens = (
                sum(token_counts) / len(token_counts)
                if token_counts else 0
            )

            max_tokens = max(token_counts, default=0)

            print(
                f"{strategy_name:10} | "
                f"size={chunk_size:3} | "
                f"chunks={len(all_chunks):3} | "
                f"avg_tokens={average_tokens:6.1f} | "
                f"max_tokens={max_tokens:3}"
            )

            # Basic checks
            assert all(
                chunk["token_count"] <= chunk_size
                for chunk in all_chunks
            )

            assert all(
                "source" in chunk["metadata"]
                for chunk in all_chunks
            )

            assert all(
                "page_number" in chunk["metadata"]
                for chunk in all_chunks
            )

    print("\nExperiments completed.")
    print(f"Output folder: {OUTPUT_FOLDER.resolve()}")


if __name__ == "__main__":
    run_experiments()
