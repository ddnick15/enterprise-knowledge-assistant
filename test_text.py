
from pathlib import Path

from backend.services.doc_loader import (
    load_document,
    DocumentProcessingError
)

from backend.services.text_cleaner import clean_text


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DOCUMENT_FOLDER = PROJECT_ROOT / "data" / "documents"

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\nENTERPRISE KNOWLEDGE ASSISTANT")
    print("DOCUMENT TEXT CLEANING PIPELINE")

    # Check documents folder
    if not DOCUMENT_FOLDER.exists():

        print("\nERROR: Documents folder does not exist!")
        return

    # Find supported documents
    files = sorted(
        file_path
        for file_path in DOCUMENT_FOLDER.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:

        print("\nNo PDF or DOCX documents found.")
        return

    # Processing statistics
    total_documents = len(files)

    successful_documents = 0
    failed_documents = 0

    total_sections = 0

    # --------------------------------------------------
    # DOCUMENT PROCESSING
    # --------------------------------------------------

    for file_path in files:

        print("\n" + "=" * 60)
        print("DOCUMENT:", file_path.name)
        print("=" * 60)

        try:

            # STEP 1: Extract document content
            extracted_sections = load_document(
                str(file_path)
            )

            if not extracted_sections:

                raise DocumentProcessingError(
                    "No sections extracted from document."
                )

            document_success = True

            # STEP 2: Clean extracted text
            for section_number, section in enumerate(
                extracted_sections,
                start=1
            ):

                original_text = section["text"]

                cleaned_text = clean_text(original_text)

                if not cleaned_text.strip():

                    raise DocumentProcessingError(
                        "Text became empty after cleaning."
                    )

                total_sections += 1

                # STEP 3: Display results
                print(
                    f"\nSECTION: {section_number}"
                )

                print("\nSOURCE METADATA:")
                print(section["metadata"])

                print("\nORIGINAL TEXT:")
                print(original_text[:300])

                print("\nCLEANED TEXT:")
                print(cleaned_text[:300])

                print("\nOriginal characters:",
                      len(original_text))

                print("Cleaned characters:",
                      len(cleaned_text))

            if document_success:

                successful_documents += 1

                print("\nSTATUS: SUCCESS")

        # Handle expected document errors
        except DocumentProcessingError as error:

            print("\nSTATUS: FAILED")
            print("DOCUMENT ERROR:", error)

            failed_documents += 1

        # Handle unexpected errors
        except Exception as error:

            print("\nSTATUS: UNEXPECTED ERROR")
            print("ERROR:", error)

            failed_documents += 1

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("TEXT CLEANING SUMMARY")
    print("=" * 60)

    print("Total documents:", total_documents)

    print("Successfully processed:", successful_documents)

    print("Failed documents:", failed_documents)

    print("Total sections processed:", total_sections)

    if total_documents > 0:

        success_rate = (
            successful_documents / total_documents
        ) * 100

        print(f"Success rate: {success_rate:.2f}%")

    print("\nTEXT CLEANING PIPELINE COMPLETED.")


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
