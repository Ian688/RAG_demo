from pydantic import BaseModel
from typing import Optional


class UploadResponse(BaseModel):
    filename: str
    chunk_count: int
    message: str


class AskRequest(BaseModel):
    question: str
    top_k: Optional[int] = 3


class SourceRef(BaseModel):
    content: str
    metadata: dict


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceRef]


class HealthResponse(BaseModel):
    status: str = "ok"
    embedding_model: str = ""
    llm_model: str = ""
