from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from ingestion.embedding import EmbeddingService
from vectorstore.qdrant_store import QdrantVectorStore
from retrieval.retriever import Retriever
from generation.llm_client import OllamaLLM
from generation.rag_chain import RAGChain

from api.schemas import ChatRequest, ChatResponse, SourceResponse


DOCUMENT_ID = "docker_manual_001"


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

        print("RAG backend initialized successfully!")

        yield

    finally:
        vector_store.close()
        print("RAG backend resources closed.")


app = FastAPI(
    title="RAG Document QA API",
    description="API for asking questions about indexed documents.",
    version="1.0.0",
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
    return {
        "message": "RAG API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    try:
        result = app.state.rag.ask(
            query=request.query,
            top_k=request.top_k,
            document_id=DOCUMENT_ID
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

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating the answer."
        )