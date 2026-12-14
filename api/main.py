
import hashlib
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware

from ingestion.document_loader import load_pdf
from ingestion.chunking import chunk_pages
from ingestion.embedding import EmbeddingService

from vectorstore.qdrant_store import QdrantVectorStore
from vectorstore.indexing import DocumentIndexer

from retrieval.retriever import Retriever
from generation.llm_client import OllamaLLM
from generation.rag_chain import RAGChain

from api.schemas import ChatRequest, ChatResponse, SourceResponse

from api.document_registry import (
    PROJECT_ROOT,
    RAW_DIR,
    load_registry,
    save_registry,
    find_duplicate,
    generate_unique_filename,
    generate_document_id
)


DOCUMENT_ID = "docker_manual_001"
MAX_FILE_SIZE = 25 * 1024 * 1024

UPLOAD_LOCK = Lock()


def calculate_upload_hash(upload: UploadFile) -> tuple[str, int]:
    """Calculate SHA-256 and file size without saving the upload."""

    sha256 = hashlib.sha256()
    total_size = 0

    upload.file.seek(0)

    while True:
        block = upload.file.read(1024 * 1024)

        if not block:
            break

        total_size += len(block)

        if total_size > MAX_FILE_SIZE:
            upload.file.seek(0)
            raise HTTPException(
                status_code=413,
                detail="PDF exceeds the 25 MB upload limit."
            )

        sha256.update(block)

    upload.file.seek(0)

    return sha256.hexdigest(), total_size


def cleanup_failed_upload(
    document_id: str | None,
    saved_path: Path | None,
    file_created: bool
):
    """
    Remove vectors and the uploaded PDF after a failed upload.

    Existing documents are not affected because Qdrant deletion
    is filtered by the newly generated document ID.
    """

    if document_id is not None:
        try:
            app.state.vector_store.delete_document(document_id)
            print(
                f"Rolled back Qdrant data for document: {document_id}"
            )
        except Exception as cleanup_error:
            print(
                "WARNING: Could not remove partially indexed Qdrant data: "
                f"{cleanup_error}"
            )

    if file_created and saved_path is not None:
        try:
            if saved_path.exists():
                saved_path.unlink()
                print(f"Removed failed upload: {saved_path}")
        except OSError as cleanup_error:
            print(
                f"WARNING: Could not remove uploaded PDF: {cleanup_error}"
            )


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Initializing RAG backend...")

    embedding_service = EmbeddingService()
    vector_store = QdrantVectorStore()

    try:
        if not vector_store.collection_exists():
            raise RuntimeError(
                "Qdrant collection does not exist. "
                "Run run_pdf_pipeline.py first."
            )

        retriever = Retriever(
            embedding_service=embedding_service,
            vector_store=vector_store
        )

        llm = OllamaLLM(model="llama3.2:3b")

        app.state.rag = RAGChain(
            retriever=retriever,
            llm=llm
        )

        app.state.vector_store = vector_store

        app.state.indexer = DocumentIndexer(
            embedding_service=embedding_service,
            vector_store=vector_store,
            batch_size=32
        )

        print("RAG backend initialized successfully!")

        yield

    finally:
        vector_store.close()
        print("RAG backend resources closed.")


app = FastAPI(
    title="RAG Document QA API",
    description="API for asking questions and uploading PDF documents.",
    version="1.3.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"message": "RAG API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


# NEW ENDPOINT: Retrieve all registered documents.
@app.get("/documents")
def list_documents():
    try:
        registry = load_registry()

        documents = [
            {
                "document_id": document["document_id"],
                "filename": document["filename"],
                "path": document["path"]
            }
            for document in registry.values()
        ]

        return {
            "total_documents": len(documents),
            "documents": documents
        }

    except Exception as error:
        print(f"Document listing failed: {error}")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve uploaded documents."
        )


@app.post("/documents/upload")
def upload_document(
    file: UploadFile = File(...),
    confirm_same_name: bool = Form(False)
):
    saved_path = None
    file_created = False
    new_document_id = None

    with UPLOAD_LOCK:

        try:
            # 1. Validate filename.
            original_filename = Path(
                (file.filename or "").replace("\\", "/")
            ).name

            if not original_filename:
                raise HTTPException(
                    status_code=400,
                    detail="A filename is required."
                )

            if Path(original_filename).suffix.lower() != ".pdf":
                raise HTTPException(
                    status_code=400,
                    detail="Only PDF files are allowed."
                )

            # 2. Validate PDF signature.
            file.file.seek(0)
            header = file.file.read(5)
            file.file.seek(0)

            if header != b"%PDF-":
                raise HTTPException(
                    status_code=400,
                    detail="The uploaded file is not a valid PDF."
                )

            # 3. Calculate hash before saving.
            file_hash, file_size = calculate_upload_hash(file)

            # 4. Load existing registry.
            registry = load_registry()

            # 5. Check for duplicate filename/content.
            duplicate = find_duplicate(
                filename=original_filename,
                file_hash=file_hash,
                registry=registry
            )

            if duplicate:

                existing = duplicate["document"]

                # Exact content duplicate.
                if duplicate["type"] == "same_content":
                    return {
                        "status": "duplicate",
                        "message": (
                            "This PDF already exists. "
                            "No second copy was saved."
                        ),
                        "existing_document": existing,
                        "confirmation_required": False
                    }

                # Same filename, different content.
                if not confirm_same_name:
                    return {
                        "status": "confirmation_required",
                        "message": (
                            "A document with this filename already "
                            "exists, but its content is different."
                        ),
                        "existing_document": existing,
                        "uploaded_filename": original_filename,
                        "suggested_filename": generate_unique_filename(
                            original_filename
                        ),
                        "confirmation_required": True
                    }

                # Confirmation received: use a unique filename.
                final_filename = generate_unique_filename(
                    original_filename
                )

            else:
                existing_path = RAW_DIR / original_filename

                # Handle files missing from the registry.
                if existing_path.exists():

                    if not confirm_same_name:
                        return {
                            "status": "confirmation_required",
                            "message": (
                                "A file with this name already exists "
                                "in the storage folder."
                            ),
                            "uploaded_filename": original_filename,
                            "suggested_filename": generate_unique_filename(
                                original_filename
                            ),
                            "confirmation_required": True
                        }

                    final_filename = generate_unique_filename(
                        original_filename
                    )

                else:
                    final_filename = original_filename

            # 6. Create storage directory.
            RAW_DIR.mkdir(parents=True, exist_ok=True)

            saved_path = RAW_DIR / final_filename

            # 7. Save without overwriting an existing file.
            file.file.seek(0)

            with saved_path.open("xb") as destination:
                file_created = True

                while True:
                    block = file.file.read(1024 * 1024)

                    if not block:
                        break

                    destination.write(block)

            # 8. Generate unique document ID.
            new_document_id = generate_document_id()

            # 9. Extract PDF text.
            pages = load_pdf(
                pdf_path=str(saved_path),
                document_id=new_document_id
            )

            if not pages:
                raise HTTPException(
                    status_code=422,
                    detail="No extractable text was found in this PDF."
                )

            # 10. Create chunks.
            chunks = chunk_pages(
                pages=pages,
                chunk_size=1000,
                chunk_overlap=200
            )

            if not chunks:
                raise HTTPException(
                    status_code=422,
                    detail="No document chunks could be generated."
                )

            # 11. Generate embeddings and index in Qdrant.
            indexed_count = app.state.indexer.index_chunks(chunks)

            if indexed_count != len(chunks):
                raise RuntimeError(
                    "Not all document chunks were indexed."
                )

            # 12. Register only after successful indexing.
            registry[new_document_id] = {
                "document_id": new_document_id,
                "filename": final_filename,
                "path": str(
                    saved_path.relative_to(PROJECT_ROOT)
                ),
                "sha256": file_hash
            }

            save_registry(registry)

            return {
                "status": "success",
                "message": "PDF uploaded and indexed successfully.",
                "document": registry[new_document_id],
                "pages_extracted": len(pages),
                "chunks_indexed": indexed_count,
                "file_size": file_size
            }

        except HTTPException:
            cleanup_failed_upload(
                document_id=new_document_id,
                saved_path=saved_path,
                file_created=file_created
            )
            raise

        except Exception as error:
            cleanup_failed_upload(
                document_id=new_document_id,
                saved_path=saved_path,
                file_created=file_created
            )

            print(f"Document upload failed: {error}")

            raise HTTPException(
                status_code=500,
                detail="An error occurred while processing the PDF."
            )

        finally:
            file.file.seek(0)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    try:
        result = app.state.rag.ask(
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id
        )

        sources = [
            SourceResponse(
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                page_number=chunk.page_number,
                score=chunk.score,
                text=chunk.text
            )
            for chunk in result.retrieved_chunks
        ]

        return ChatResponse(
            answer=result.answer,
            sources=sources
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        print(f"Chat request failed: {error}")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating the answer."
        )
