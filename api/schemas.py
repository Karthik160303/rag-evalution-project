
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Question asked by the user"
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of relevant chunks to retrieve"
    )

    document_id: str | None = Field(
        default=None,
        description="Optional document ID. If omitted, search all documents."
    )


class SourceResponse(BaseModel):
    chunk_id: str
    source: str
    page_number: int | None
    score: float
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
