from fastapi import FastAPI, UploadFile, File
from app.config import settings
from app.models import HealthResponse, UploadResponse, AskRequest, AskResponse
from app.rag_engine import RAGEngine
import os
import shutil

app = FastAPI(title="RAG Knowledge Assistant")
engine = RAGEngine()

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        embedding_model=settings.embedding_model,
        llm_model=settings.llm_model,
    )


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    # 保存上传文件
    file_path = os.path.join(DATA_DIR, file.filename)
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    # 加载 + 切分 + 索引
    chunks = engine.load_and_split(file_path)
    count = engine.index_documents(chunks)

    return UploadResponse(
        filename=file.filename,
        chunk_count=count,
        message=f"文件已处理，共 {count} 个片段",
    )


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    result = engine.ask(question=req.question, top_k=req.top_k)
    return AskResponse(
        answer=result["answer"],
        sources=result["sources"],
    )
