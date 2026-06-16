from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "qwen2.5:3B"
    chunk_size: int = 500
    chunk_overlap: int = 50
    chroma_persist_dir: str = "./chroma_db"
    retriever_k: int = 3

    class Config:
        env_prefix = "AI_KB_"


settings = Settings()