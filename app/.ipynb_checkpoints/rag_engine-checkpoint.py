from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

from app.config import settings


class RAGEngine:
    def __init__(self):
        self.embeddings = OllamaEmbeddings(model=settings.embedding_model)
        self.llm = ChatOllama(model=settings.llm_model)
        self._vectorstore: Chroma | None = None

    # ── 文档加载与切分 ──

    def load_and_split(self, file_path: str) -> list:
        path = Path(file_path)
        if path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(path))
        else:
            loader = TextLoader(str(path), encoding="utf-8")

        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", " ", ""],
        )
        return splitter.split_documents(docs)

    # ── 向量库 ──

    def index_documents(self, chunks: list) -> int:
        self._vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=settings.chroma_persist_dir,
        )
        return self._vectorstore._chroma_collection.count()

    def load_vectorstore(self):
        self._vectorstore = Chroma(
            persist_directory=settings.chroma_persist_dir,
            embedding_function=self.embeddings,
        )
        return self._vectorstore

    # ── RAG 问答 ──

    def ask(self, question: str, top_k: int | None = None) -> dict:
        if self._vectorstore is None:
            self.load_vectorstore()

        k = top_k or settings.retriever_k
        docs = self._vectorstore.similarity_search(question, k=k)

        context = "\n\n".join(d.page_content for d in docs)
        prompt = f"""根据以下上下文回答问题。如果上下文里没有相关信息，就说不知道。

上下文：
{context}

问题：{question}
回答："""

        resp = self.llm.invoke(prompt)
        return {
            "answer": resp.content,
            "sources": [
                {"content": d.page_content, "metadata": d.metadata}
                for d in docs
            ],
        }
