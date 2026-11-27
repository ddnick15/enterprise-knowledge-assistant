
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.services.doc_loader import (
    load_document,
    DocumentProcessingError
)


def expect_rejection(path: Path):
    try:
        load_document(str(path))
        print(f"FAIL: {path.name} was accepted")

    except DocumentProcessingError as error:
        print(f"PASS: {path.name}")
        print(f"Reason: {error}")


def main():
    with TemporaryDirectory() as directory:
        folder = Path(directory)

        # Test 1: Empty PDF
        empty_pdf = folder / "empty.pdf"
        empty_pdf.write_bytes(b"")
        expect_rejection(empty_pdf)

        # Test 2: Unsupported extension
        text_file = folder / "notes.txt"
        text_file.write_text("Hello", encoding="utf-8")
        expect_rejection(text_file)

        # Test 3: Invalid PDF content
        bad_pdf = folder / "corrupted.pdf"
        bad_pdf.write_text(
            "This is not a real PDF",
            encoding="utf-8"
        )
        expect_rejection(bad_pdf)

        # Test 4: Invalid DOCX content
        bad_docx = folder / "corrupted.docx"
        bad_docx.write_text(
            "This is not a real DOCX",
            encoding="utf-8"
        )
        expect_rejection(bad_docx)


if __name__ == "__main__":
    main()
