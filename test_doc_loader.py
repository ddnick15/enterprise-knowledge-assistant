from pathlib import Path
from backend.services.doc_loader import (
    load_document,
    DocumentProcessingError
)


# Documents folder
PROJECT_ROOT = Path(__file__).resolve().parent
DOCUMENT_FOLDER = PROJECT_ROOT / "data" / "documents"


def main():

    if not DOCUMENT_FOLDER.exists():
        print("Documents folder does not exist!")
        return

    files = [
        file for file in DOCUMENT_FOLDER.iterdir()
        if file.is_file()
        and file.suffix.lower() in [".pdf", ".docx"]
    ]

    if not files:
        print("No PDF or DOCX documents found.")
        return

    results = {
        "success": 0,
        "failed": 0
    }

    for file_path in files:

        print("\n" + "=" * 60)
        print("DOCUMENT:", file_path.name)
        print("=" * 60)

        try:

            extracted_data = load_document(str(file_path))

            print("STATUS: SUCCESS")
            print("Extracted sections:", len(extracted_data))

            results["success"] += 1

            for item in extracted_data:

                print("\nMetadata:")
                print(item["metadata"])

                print("\nExtracted text:")
                print(item["text"][:500])

        except DocumentProcessingError as error:

            print("STATUS: FAILED")
            print("Reason:", error)

            results["failed"] += 1

        except Exception as error:

            print("STATUS: UNEXPECTED ERROR")
            print("Reason:", error)

            results["failed"] += 1

    # Final summary
    print("\n" + "=" * 60)
    print("DOCUMENT PROCESSING SUMMARY")
    print("=" * 60)

    print("Total documents:", len(files))
    print("Successful:", results["success"])
    print("Failed:", results["failed"])

    print("\nPROCESSING COMPLETED.")


if __name__ == "__main__":
    main()
