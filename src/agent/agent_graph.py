"""
RAG Research Agent - ReAct Agent 架構
真正的 Agent：自主決策、工具選擇、推理迴圈
"""

import os
from typing import Any

from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from duckduckgo_search import DDGS


# ===== 工具定義 =====

@tool
def search_knowledge_base(query: str) -> str:
    """Search the local knowledge base (vector database) for LangChain/LangGraph related documentation.
    Use this tool when the user asks about LangChain, LangGraph, LangSmith concepts, APIs, or usage.
    
    Args:
        query: The search query to find relevant documents.
    """
    persist_directory = os.environ.get("CHROMA_PERSIST_DIR", "./chroma_db")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vstore = Chroma(
        collection_name="langchain_index",
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )
    docs = vstore.similarity_search(query, k=4)
    if not docs:
        return "No relevant documents found in the knowledge base."
    
    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        results.append(f"[{i}] (source: {source})\n{doc.page_content[:500]}")
    return "\n\n---\n\n".join(results)


@tool
def web_search(query: str) -> str:
    """Search the web using DuckDuckGo for up-to-date information.
    Use this tool when the knowledge base doesn't have enough info, or for general/recent topics.
    
    Args:
        query: The search query.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results:
            return "No web search results found."
        
        formatted = []
        for i, r in enumerate(results, 1):
            formatted.append(f"[{i}] {r['title']}\n{r['body']}\nURL: {r['href']}")
        return "\n\n---\n\n".join(formatted)
    except Exception as e:
        return f"Web search failed: {e}"


# 所有可用工具
ALL_TOOLS = [search_knowledge_base, web_search]


# ===== Agent System Prompt =====

AGENT_SYSTEM_PROMPT = """You are an intelligent research assistant powered by LangGraph.
You have access to the following tools:

1. **search_knowledge_base** - Search local vector database for LangChain/LangGraph documentation
2. **web_search** - Search the web via DuckDuckGo for up-to-date information

## How to work:
- For LangChain/LangGraph questions: FIRST search the knowledge base, then supplement with web search if needed.
- For general questions: Use web search directly.
- You decide when you have enough information to answer. Don't over-search.
- If one search gives good results, answer directly. Don't search unnecessarily.
- Be concise and helpful. Cite your sources.

## Important:
- Think step by step about what information you need.
- Choose the right tool for the job.
- You can call tools multiple times if the first result isn't sufficient.
- When you have enough info, provide a clear, well-structured answer.
- Respond in the same language as the user's question."""


def build_agent_graph():
    """Build and return the ReAct agent graph."""
    from shared.utils import load_chat_model
    from langgraph.prebuilt import create_react_agent

    model = load_chat_model("huggingface/Qwen/Qwen2.5-72B-Instruct")

    agent = create_react_agent(
        model=model,
        tools=ALL_TOOLS,
        prompt=AGENT_SYSTEM_PROMPT,
    )
    agent.name = "RAGResearchAgent"
    return agent
