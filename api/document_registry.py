
import hashlib
import json
from pathlib import Path

from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
REGISTRY_PATH = PROJECT_ROOT / "data" / "documents.json"


def calculate_file_hash(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def load_registry() -> dict:
    """Load the document registry."""

    if not REGISTRY_PATH.exists():
        return {}

    with REGISTRY_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_registry(registry: dict) -> None:
    """Save registry atomically."""

    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = REGISTRY_PATH.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)

    temporary_path.replace(REGISTRY_PATH)


def initialize_registry() -> dict:
    """Register the existing Docker PDF if not already registered."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    registry = load_registry()

    existing_pdf = RAW_DIR / "docker_guide.pdf"

    if existing_pdf.exists():
        file_hash = calculate_file_hash(existing_pdf)

        registry.setdefault(
            "docker_manual_001",
            {
                "document_id": "docker_manual_001",
                "filename": existing_pdf.name,
                "path": str(existing_pdf.relative_to(PROJECT_ROOT)),
                "sha256": file_hash
            }
        )

    save_registry(registry)

    return registry


def generate_document_id() -> str:
    """Generate a unique document ID."""

    return f"doc_{uuid4().hex}"


def find_duplicate(
    filename: str,
    file_hash: str,
    registry: dict
) -> dict | None:
    """Find an existing document with the same name or content."""

    for document in registry.values():

        if document["sha256"] == file_hash:
            return {
                "type": "same_content",
                "document": document
            }

        if document["filename"].lower() == filename.lower():
            return {
                "type": "same_name",
                "document": document
            }

    return None


def generate_unique_filename(filename: str) -> str:
    """Generate a filename that does not overwrite an existing file."""

    original = Path(filename)

    counter = 2

    while True:
        candidate = (
            f"{original.stem}_{counter}{original.suffix}"
        )

        if not (RAW_DIR / candidate).exists():
            return candidate

        counter += 1
