# RAG Research Agent

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0+-00324d.svg)](https://github.com/langchain-ai/langgraph)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-orange.svg)](https://gradio.app/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/cuper800/RAG-AGENT/pulls)

基於 LangGraph ReAct Agent 的智慧研究助手，整合本地向量知識庫（Chroma）、網路搜尋（DuckDuckGo）與大型語言模型（Qwen2.5-72B），具備自主決策能力，可自動選擇工具、推理並回答問題。全程使用免費開源方案，無需付費 API。

<p align="center">
  <img src="static/studio_ui.png" width="600" alt="RAG Research Agent UI">
</p>

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Agent Tools](#agent-tools)
- [Configuration](#configuration)
- [Development](#development)
- [Testing](#testing)
- [Contributing](#contributing)
- [Roadmap](#roadmap)
- [FAQ](#faq)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Overview

本專案基於 [langchain-ai/rag-research-agent-template](https://github.com/langchain-ai/rag-research-agent-template) 進行改造，將原本依賴付費 API（OpenAI、Anthropic）的固定 RAG Pipeline 轉換為：

1. **完全免費方案**：使用 HuggingFace Inference API（Qwen2.5-72B-Instruct）+ 本地 Embedding（all-MiniLM-L6-v2）
2. **真正的 ReAct Agent**：具備自主決策能力，可自動選擇工具、多輪推理、直到找到滿意答案
3. **視覺化互動介面**：Gradio Web UI，即時顯示 Agent 思考過程與工具呼叫
4. **本地向量資料庫**：Chroma 本地持久化，無需 Docker 或外部服務

## Features

- **ReAct Agent 架構**：基於 LangGraph `create_react_agent`，自主決定搜尋策略與工具使用
- **知識庫搜尋**：Chroma 向量資料庫 + HuggingFace Embedding，搜尋 LangChain/LangGraph 文件
- **網路搜尋**：DuckDuckGo HTML 版本，穩定支援中英文搜尋
- **網頁瀏覽**：直接讀取指定 URL 的頁面內容，提取深度資訊
- **多語言支援**：Agent 以使用者問題的語言回應（中文/英文）
- **即時思考過程**：右側面板顯示 Agent 的每一步推理、工具呼叫與結果
- **完全免費**：無需 OpenAI、Anthropic 等付費 API Key

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      User Interface                         │
│  ┌──────────────────────────┐ ┌──────────────────────────┐  │
│  │     Gradio Chatbot       │ │   Agent Thinking Panel   │  │
│  │   (對話介面, Markdown)    │ │  (工具呼叫 / 推理過程)    │  │
│  └────────────┬─────────────┘ └──────────────────────────┘  │
└───────────────┼─────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────┐
│                    ReAct Agent (LangGraph)                   │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  Qwen2.5-72B-Instruct (HuggingFace Inference API)  │    │
│  │  Observe → Think → Act → Observe → ...              │    │
│  └─────────────────────────────────────────────────────┘    │
└───────────────┼─────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────┐
│                       Tool Layer                            │
│  ┌───────────────┐ ┌───────────────┐ ┌───────────────────┐  │
│  │  Knowledge     │ │  Web Search   │ │  Browse Webpage   │  │
│  │  Base Search   │ │  (DuckDuckGo  │ │  (requests +      │  │
│  │  (Chroma +     │ │   HTML API)   │ │   BeautifulSoup)  │  │
│  │  HF Embedding) │ │               │ │                   │  │
│  └───────┬───────┘ └───────┬───────┘ └───────┬───────────┘  │
└──────────┼─────────────────┼─────────────────┼──────────────┘
           │                 │                 │
           ▼                 ▼                 ▼
┌──────────────────┐ ┌──────────────┐ ┌──────────────────┐
│  Chroma DB       │ │  DuckDuckGo  │ │  Target Webpage  │
│  (Local Persist) │ │  html.ddg.com│ │  (Any URL)       │
└──────────────────┘ └──────────────┘ └──────────────────┘
```

## Technology Stack

| Component | Technologies |
|-----------|-------------|
| Agent Framework | LangGraph 1.0+, LangChain 1.2+, `create_react_agent` |
| LLM | Qwen2.5-72B-Instruct (HuggingFace Inference API, free) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 (local) |
| Vector DB | ChromaDB (local persistent storage) |
| Web Search | DuckDuckGo HTML API (no JS required) |
| Web Scraping | requests + BeautifulSoup4 |
| UI Framework | Gradio 6.x |
| Language | Python 3.11 |

## Getting Started

### Prerequisites

- Python 3.9+
- [HuggingFace Account](https://huggingface.co/join)（免費，用於取得 API Token）
- 無需 GPU（LLM 使用雲端 Inference API）
- 無需 Docker

### Installation

1. Clone the repository:

```bash
git clone https://github.com/cuper800/RAG-AGENT.git
cd RAG-AGENT
```

2. Create and activate a conda environment:

```bash
conda create -n rag-research-agent python=3.11 -y
conda activate rag-research-agent
```

3. Install dependencies:

```bash
pip install -e ".[dev]"
pip install gradio langchain-huggingface langchain-chroma chromadb
pip install duckduckgo-search requests beautifulsoup4
```

4. Configure environment variables:

```bash
cp .env.example .env
```

Edit `.env` and add your HuggingFace API Token:

```dotenv
HUGGINGFACEHUB_API_TOKEN=hf_your_token_here
CHROMA_PERSIST_DIR=./chroma_db
```

5. Index documents (optional, sample docs included):

```bash
python -c "
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import json

embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
with open('src/sample_docs.json') as f:
    docs = [Document(page_content=d['page_content'], metadata=d.get('metadata', {})) for d in json.load(f)]

vstore = Chroma(collection_name='langchain_index', embedding_function=embeddings, persist_directory='./chroma_db')
vstore.add_documents(docs)
print(f'Indexed {len(docs)} documents')
"
```

6. Launch the application:

```bash
python app.py
```

Open http://127.0.0.1:7860 in your browser.

## Project Structure

```
rag-research-agent/
├── app.py                          # Main entry: Agent + Tools + Gradio UI
├── src/
│   ├── shared/
│   │   ├── configuration.py        # Base configuration (embedding, retriever)
│   │   ├── retrieval.py            # Vector store retriever factory
│   │   ├── utils.py                # load_chat_model (HuggingFace support)
│   │   └── state.py                # Shared state definitions
│   ├── retrieval_graph/
│   │   ├── configuration.py        # Retrieval graph config (model defaults)
│   │   ├── graph.py                # Original retrieval pipeline graph
│   │   ├── prompts.py              # Prompt templates
│   │   ├── state.py                # Graph state definitions
│   │   └── researcher_graph/       # Researcher subgraph
│   └── index_graph/                # Document indexing graph
│       └── graph.py
├── chroma_db/                      # Local Chroma vector database (auto-created)
├── static/                         # Static assets
├── tests/                          # Test files
├── .env.example                    # Environment variable template
├── langgraph.json                  # LangGraph configuration
├── pyproject.toml                  # Python project configuration
├── Makefile                        # Build commands
└── README.md                       # This file
```

## Agent Tools

### 1. search_knowledge_base

搜尋本地 Chroma 向量資料庫，用於查找 LangChain/LangGraph 相關文件。

```
Input:  query (str) - 搜尋關鍵字
Output: Top-4 相似文件，含來源與內容摘要
Backend: Chroma + sentence-transformers/all-MiniLM-L6-v2
```

### 2. web_search

網路搜尋，用於查找即時資訊、一般知識或知識庫缺乏的內容。

```
Input:  query (str) - 搜尋關鍵字
Output: Top-5 搜尋結果，含標題、摘要、URL
Backend: DuckDuckGo HTML API（穩定、支援中文、不需 JS）
Fallback: DuckDuckGo Python API (DDGS)
```

### 3. browse_webpage

讀取指定 URL 的網頁內容，用於在搜尋後深入閱讀特定頁面。

```
Input:  url (str) - 目標網頁 URL
Output: 純文字內容（去除 script/style/nav，截斷至 3000 字元）
Backend: requests + BeautifulSoup
```

## Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `HUGGINGFACEHUB_API_TOKEN` | HuggingFace API Token | Yes |
| `CHROMA_PERSIST_DIR` | Chroma 資料庫路徑 | No (default: `./chroma_db`) |

### Model Configuration

在 `src/shared/configuration.py` 中可調整預設模型：

| Setting | Default | Description |
|---------|---------|-------------|
| `embedding_model` | `huggingface/sentence-transformers/all-MiniLM-L6-v2` | 文字嵌入模型 |
| `retriever_provider` | `chroma` | 向量資料庫後端 |
| `query_model` | `huggingface/Qwen/Qwen2.5-72B-Instruct` | 查詢生成 LLM |
| `response_model` | `huggingface/Qwen/Qwen2.5-72B-Instruct` | 回應生成 LLM |

## Development

### Code Style

- Python: PEP 8, use `ruff` for linting
- Type hints: Use `mypy` for type checking

```bash
# Lint code
ruff check src/

# Type check
mypy src/
```

### Branch Naming

- `feature/` - 新功能
- `fix/` - Bug 修復
- `docs/` - 文件更新
- `refactor/` - 重構

## Testing

```bash
# Run all tests
pytest

# With coverage
pytest --cov=src --cov-report=html

# Run specific test
pytest tests/ -v
```

## Contributing

歡迎提交 Pull Request。

1. Fork 此專案
2. 建立 feature branch (`git checkout -b feature/your-feature`)
3. Commit 修改 (`git commit -m 'Add your feature'`)
4. Push 到 branch (`git push origin feature/your-feature`)
5. 發起 Pull Request

### Pull Request Guidelines

- 清楚描述修改內容
- 確保所有測試通過
- 遵循 code style guidelines
- 更新相關文件

## Roadmap

- [ ] 支援更多 LLM 後端（Ollama 本地模型、Llama 3）
- [ ] 新增更多知識庫文件來源（PDF、URL 批次匯入）
- [ ] Agent 對話記憶持久化
- [ ] 多 Agent 協作（Researcher + Summarizer + Reviewer）
- [ ] Docker 部署支援
- [ ] Web API 服務化（FastAPI）
- [ ] 搜尋品質優化（SerpAPI / Tavily 整合）

## FAQ

**Q: 需要 GPU 嗎？**

A: 不需要。LLM 使用 HuggingFace Inference API（雲端推理），Embedding 模型（all-MiniLM-L6-v2）很小，CPU 即可運行。

**Q: HuggingFace Inference API 是免費的嗎？**

A: 是的。HuggingFace 提供免費的 Inference API 額度，足夠個人使用與開發測試。只需註冊帳號並取得 API Token。

**Q: 為什麼不用 Google 搜尋？**

A: Google 會封鎖自動化搜尋請求（CAPTCHA / 異常流量偵測）。本專案使用 DuckDuckGo HTML 版本，穩定性高且完整支援中文搜尋。

**Q: 可以更換為其他 LLM 嗎？**

A: 可以。修改 `app.py` 中 `get_agent()` 的模型名稱即可。支援所有 HuggingFace 上的對話模型（如 `meta-llama/Llama-3.1-70B-Instruct`）。

**Q: Chroma 資料庫可以匯入自己的文件嗎？**

A: 可以。將文件轉為 LangChain `Document` 物件後，使用 `vstore.add_documents(docs)` 即可匯入。

**Q: 回應速度慢怎麼辦？**

A: HuggingFace Inference API 的回應時間取決於模型負載。Agent 可能需要多輪工具呼叫，每輪約 20-40 秒。可考慮更換為較小的模型以提升速度。

## License

MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

- [LangChain](https://github.com/langchain-ai/langchain) - LLM application framework
- [LangGraph](https://github.com/langchain-ai/langgraph) - Stateful agent framework
- [langchain-ai/rag-research-agent-template](https://github.com/langchain-ai/rag-research-agent-template) - Original template
- [Hugging Face](https://huggingface.co/) - Free LLM Inference API
- [ChromaDB](https://www.trychroma.com/) - Local vector database
- [Gradio](https://gradio.app/) - Web UI framework
- [DuckDuckGo](https://duckduckgo.com/) - Privacy-first search engine

## Contact

- Issues: [GitHub Issues](https://github.com/cuper800/RAG-AGENT/issues)
