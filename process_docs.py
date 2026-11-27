
import json
from pathlib import Path
from backend.services.doc_loader import (load_document,DocumentProcessingError)
from backend.services.text_cleaner import clean_text


# Automatically locate the RAG project folder.
PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FOLDER = PROJECT_ROOT / "data" / "documents"
OUTPUT_FOLDER = PROJECT_ROOT / "data" / "processed"


def process_documents():

    # Ensure the output directory exists.
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    # Verify that the input directory exists.
    if not INPUT_FOLDER.is_dir():
        print(f"ERROR: Documents folder not found: {INPUT_FOLDER}")
        return

    processed_count = 0
    skipped_count = 0

    for file_path in sorted(INPUT_FOLDER.iterdir()):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in [".pdf", ".docx"]:
            continue

        print(f"\nProcessing: {file_path.name}")

        # Step 1: Extract the document safely.
        try:
            sections = load_document(str(file_path))

        except DocumentProcessingError as error:
            print(f"SKIPPED: {file_path.name}")
            print(f"Reason: {error}")

            skipped_count += 1
            continue

        # Step 2: Clean extracted text.
        cleaned_sections = []

        for section in sections:
            cleaned_text = clean_text(section["text"])

            if not cleaned_text:
                continue

            cleaned_sections.append({
                "text": cleaned_text,
                "metadata": section["metadata"]
            })

        # Step 3: Reject documents with no useful text.
        if not cleaned_sections:
            print(f"SKIPPED: {file_path.name}")
            print("Reason: No readable text after cleaning.")

            skipped_count += 1
            continue

        # Step 4: Prepare the JSON structure.
        document_data = {
            "document_name": file_path.name,
            "total_sections": len(cleaned_sections),
            "sections": cleaned_sections
        }

        output_name = (
            f"{file_path.stem}_{file_path.suffix[1:].lower()}.json"
        )

        output_path = OUTPUT_FOLDER / output_name

        # Step 5: Save the processed document.
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                document_data,
                file,
                indent=2,
                ensure_ascii=False
            )

        print(f"Saved: {output_path}")
        processed_count += 1

    # Step 6: Display summary.
    print("\n" + "=" * 50)
    print("DOCUMENT PROCESSING SUMMARY")
    print("=" * 50)
    print(f"Successfully processed: {processed_count}")
    print(f"Skipped documents: {skipped_count}")
    print(f"Output directory: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    process_documents()
