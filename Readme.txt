```markdown
# RAG Knowledge Assistant

基于 LangChain + Chroma + Ollama 的本地知识库问答系统。

## 架构

```
用户请求 → FastAPI → RAG Engine → Chroma（向量检索）
                           ↓
                   Ollama LLM（生成回答）
```

## 快速开始

```bash
# 1. 启动 Ollama
ollama serve

# 2. 启动服务
cd ~/Downloads/RAG_demo
uvicorn app.main:app --reload

# 3. 上传文档
curl -X POST http://localhost:8000/upload -F "file=@data/sample.pdf"

# 4. 提问
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"这个文档讲了什么？"}'
```

API 文档：`http://localhost:8000/docs`

## 技术栈

| 组件 | 选型 | 说明 |
|:---|:---|---:|
| 后端框架 | FastAPI | 高性能异步 Python 框架 |
| 向量库 | Chroma | 本地轻量，无需额外服务 |
| Embedding | nomic-embed-text | Ollama 本地模型，274MB |
| LLM | qwen2.5:3B | 本地运行，中文效果好 |
| 文档加载 | LangChain | 支持 PDF / TXT |

## 项目结构

```
RAG_demo/
├── app/
│   ├── main.py         # FastAPI 入口
│   ├── rag_engine.py   # RAG 核心逻辑
│   ├── models.py       # 数据模型
│   └── config.py       # 配置
├── data/               # 上传文档存放
└── README.md
```
```