from pathlib import Path
import hashlib
import zipfile
import pymupdf
from docx import Document

# CONFIGURATION
SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# CUSTOM EXCEPTION
class DocumentProcessingError(Exception):
    """Raised when a document cannot be processed."""

# FILE VALIDATION
def validate_document(file_path: str) -> Path:
    """
    Validate a document before extraction.

    Checks:
    1. File existence
    2. Supported extension
    3. File size
    4. Maximum file size
    5. File readability
    """

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise DocumentProcessingError(
            f"File does not exist: {path}"
        )

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentProcessingError(
            f"Unsupported file type: {extension}"
        )

    file_size = path.stat().st_size

    if file_size == 0:
        raise DocumentProcessingError(
            f"File is empty: {path.name}"
        )

    if file_size > MAX_FILE_SIZE_BYTES:
        raise DocumentProcessingError(
            f"File exceeds maximum size of "
            f"{MAX_FILE_SIZE_MB} MB: {path.name}"
        )

    try:
        with path.open("rb") as file:
            file.read(1)

    except OSError as error:
        raise DocumentProcessingError(
            f"Unable to access file: {path.name}"
        ) from error

    return path


# DOCUMENT FINGERPRINT
def calculate_file_hash(path: Path) -> str:
    """
    Generate SHA-256 fingerprint.

    Used for document identification
    and duplicate detection.
    """

    sha256 = hashlib.sha256()

    try:
        with path.open("rb") as file:

            for chunk in iter(
                lambda: file.read(8192), b""
            ):
                sha256.update(chunk)

    except OSError as error:
        raise DocumentProcessingError(
            f"Unable to calculate document hash: {path.name}"
        ) from error

    return sha256.hexdigest()


# METADATA GENERATION
def create_metadata(
    path: Path,
    file_type: str,
    file_hash: str,
    page_number: int | None = None
) -> dict:
    """
    Generate common document metadata.
    """

    return {
        "source": path.name,
        "file_type": file_type,
        "file_size_bytes": path.stat().st_size,
        "file_hash": file_hash,
        "page_number": page_number
    }

# PDF EXTRACTION
def load_pdf(file_path: str) -> list[dict]:
    """
    Extract readable text from PDF page by page.

    Supports:
    - Multiple pages
    - Empty page skipping
    - Password-protected PDF detection
    - Corrupted PDF handling
    """

    path = validate_document(file_path)

    sections = []

    file_hash = calculate_file_hash(path)

    try:

        with pymupdf.open(str(path)) as document:

            # Check password protection
            if document.needs_pass:

                raise DocumentProcessingError(
                    f"Password-protected PDF: {path.name}"
                )

            # Extract text page by page
            for page_number, page in enumerate(
                document, start=1
            ):

                text = page.get_text("text").strip()

                # Skip empty pages
                if not text:
                    continue

                sections.append({
                    "text": text,
                    "metadata": create_metadata(
                        path=path,
                        file_type="pdf",
                        file_hash=file_hash,
                        page_number=page_number
                    )
                })

    except DocumentProcessingError:
        raise

    except Exception as error:

        raise DocumentProcessingError(
            f"Unable to read PDF: {path.name}"
        ) from error

    # Reject PDFs with no extractable text
    if not sections:

        raise DocumentProcessingError(
            f"No readable text found in PDF: {path.name}. "
            "The document may be image-based or empty."
        )

    return sections


# DOCX EXTRACTION
def load_docx(file_path: str) -> list[dict]:
    """
    Extract readable text from Word documents.

    Supports:
    - Paragraphs
    - Tables
    - Corrupted DOCX detection
    - Empty document detection
    """

    path = validate_document(file_path)

    # DOCX is a ZIP-based Office Open XML package.
    # Check its container before passing it to python-docx.

    if not zipfile.is_zipfile(path):

        raise DocumentProcessingError(
            f"Invalid or corrupted DOCX file: {path.name}"
        )

    file_hash = calculate_file_hash(path)

    try:

        document = Document(str(path))

        extracted_content = []

        # Extract paragraphs
        for paragraph in document.paragraphs:

            text = paragraph.text.strip()

            if text:
                extracted_content.append(text)

        # Extract tables
        for table in document.tables:

            for row in table.rows:

                cell_texts = [
                    cell.text.strip()
                    for cell in row.cells
                    if cell.text.strip()
                ]

                if cell_texts:

                    extracted_content.append(
                        " | ".join(cell_texts)
                    )

    except Exception as error:

        raise DocumentProcessingError(
            f"Unable to read DOCX: {path.name}"
        ) from error

    full_text = "\n".join(extracted_content).strip()

    if not full_text:

        raise DocumentProcessingError(
            f"No readable text found in DOCX: {path.name}"
        )

    return [{
        "text": full_text,
        "metadata": create_metadata(
            path=path,
            file_type="docx",
            file_hash=file_hash,
            page_number=None
        )
    }]


# MAIN DOCUMENT LOADER
def load_document(file_path: str) -> list[dict]:
    """
    Automatically identify and process documents.

    Routes PDF and DOCX files to the
    appropriate extraction function.
    """

    path = validate_document(file_path)

    extension = path.suffix.lower()

    if extension == ".pdf":

        return load_pdf(str(path))

    elif extension == ".docx":

        return load_docx(str(path))

    raise DocumentProcessingError(
        f"Unsupported document format: {extension}"
    )
