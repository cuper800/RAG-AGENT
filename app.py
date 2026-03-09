"""
RAG Research Agent - ReAct Agent 視覺化介面
具備自主決策能力：知識庫搜尋 + Google 網路搜尋 + 推理迴圈
"""

import os
import sys
import time
import json

from dotenv import load_dotenv

load_dotenv()
os.environ["HF_TOKEN"] = os.environ.get("HUGGINGFACEHUB_API_TOKEN", "")

# 確保 src 目錄在 Python path 中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import gradio as gr
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ===== 工具定義 =====

@tool
def search_knowledge_base(query: str) -> str:
    """Search the local knowledge base (vector database) for LangChain/LangGraph documentation.
    Use this when the user asks about LangChain, LangGraph, LangSmith concepts or usage.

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
    """Search the web for up-to-date information on any topic.
    Use this for general questions, recent events, or when the knowledge base lacks info.

    Args:
        query: The search query.
    """
    import requests
    from bs4 import BeautifulSoup
    from urllib.parse import quote_plus, unquote

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    }

    # 使用 DuckDuckGo HTML 版本（穩定、支援中文、不需 JS）
    try:
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        resp = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(resp.text, "html.parser")

        results = []
        for item in soup.select("div.result, div.web-result"):
            a = item.select_one("a.result__a")
            snippet_el = item.select_one("a.result__snippet")
            if not a:
                continue

            title = a.get_text(strip=True)
            raw_href = a.get("href", "")
            # DuckDuckGo HTML 版的連結格式: //duckduckgo.com/l/?uddg=<encoded_url>&rut=...
            if "uddg=" in raw_href:
                from urllib.parse import parse_qs, urlparse
                parsed = urlparse(raw_href)
                qs = parse_qs(parsed.query)
                link = qs.get("uddg", [raw_href])[0]
            else:
                link = raw_href
            snippet = snippet_el.get_text(strip=True) if snippet_el else ""

            if title and link:
                results.append(f"[{len(results)+1}] {title}\n{snippet}\nURL: {link}")
            if len(results) >= 5:
                break

        if results:
            return "\n\n---\n\n".join(results)
    except Exception:
        pass

    # Fallback: DuckDuckGo Python API
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=5))
        if hits:
            formatted = []
            for i, r in enumerate(hits, 1):
                formatted.append(f"[{i}] {r['title']}\n{r['body']}\nURL: {r['href']}")
            return "\n\n---\n\n".join(formatted)
    except Exception:
        pass

    return "No search results found."


@tool
def browse_webpage(url: str) -> str:
    """Fetch and read the content of a specific webpage URL.
    Use this after google_search to read the actual page content for more details.

    Args:
        url: The full URL of the webpage to read.
    """
    try:
        import requests
        from bs4 import BeautifulSoup
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        # 移除 script/style
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        # 截斷
        return text[:3000] if len(text) > 3000 else text
    except Exception as e:
        return f"Failed to fetch webpage: {e}"


ALL_TOOLS = [search_knowledge_base, web_search, browse_webpage]

AGENT_SYSTEM_PROMPT = """You are an intelligent research assistant.
You have access to the following tools:

1. **search_knowledge_base** - Search local vector database for LangChain/LangGraph documentation
2. **web_search** - Search the web for up-to-date information on any topic
3. **browse_webpage** - Read the content of a specific URL (use after google_search)

## How to work:
- For LangChain/LangGraph questions: search the knowledge base first, supplement with Google if needed.
- For general/recent questions: use google_search, then browse_webpage for details if needed.
- Be efficient: if one search gives good results, answer directly.
- Respond in the same language as the user's question.
- Cite your sources."""


# ===== 延遲載入 Agent =====
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        from shared.utils import load_chat_model
        from langgraph.prebuilt import create_react_agent
        model = load_chat_model("huggingface/Qwen/Qwen2.5-72B-Instruct")
        _agent = create_react_agent(
            model=model,
            tools=ALL_TOOLS,
            prompt=AGENT_SYSTEM_PROMPT,
        )
        _agent.name = "RAGResearchAgent"
    return _agent


TOOL_NAMES = {
    "search_knowledge_base": "[Knowledge Base] 知識庫搜尋",
    "web_search": "[Web] 網路搜尋",
    "browse_webpage": "[Browse] 瀏覽網頁",
}


def parse_tool_call(msg):
    if not hasattr(msg, "tool_calls") or not msg.tool_calls:
        return None
    calls = []
    for tc in msg.tool_calls:
        name = tc.get("name", "unknown")
        args = tc.get("args", {})
        label = TOOL_NAMES.get(name, name)
        query = args.get("query", args.get("url", str(args)))
        calls.append((label, query))
    return calls


async def run_agent(user_message: str, chat_history: list):
    if not user_message or not user_message.strip():
        yield chat_history, "### Agent 思考過程\n\n*請輸入問題...*"
        return

    agent = get_agent()
    history = list(chat_history or [])
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": "Agent 思考中..."})
    steps = []
    loop_count = 0

    yield history, "### Agent 思考過程\n\n啟動 ReAct Agent..."

    t0 = time.time()
    final_response = ""

    try:
        async for event in agent.astream(
            {"messages": [("user", user_message)]},
            stream_mode="updates",
        ):
            for node_name, node_output in event.items():
                elapsed = time.time() - t0
                messages = node_output.get("messages", [])

                for m in messages:
                    msg_type = type(m).__name__

                    if msg_type == "AIMessage":
                        tool_calls = parse_tool_call(m)
                        if tool_calls:
                            loop_count += 1
                            for label, query in tool_calls:
                                steps.append(
                                    f"**[{elapsed:.1f}s] Round {loop_count}** "
                                    f"Agent uses **{label}**\n"
                                    f"> `{query}`"
                                )
                            history[-1] = {
                                "role": "assistant",
                                "content": f"Agent 使用工具搜尋中... (第 {loop_count} 輪)"
                            }
                        elif hasattr(m, "content") and m.content:
                            final_response = m.content
                            steps.append(f"**[{elapsed:.1f}s]** Agent 生成最終回應")

                    elif msg_type == "ToolMessage":
                        tool_name = getattr(m, "name", "tool")
                        label = TOOL_NAMES.get(tool_name, tool_name)
                        content = m.content if hasattr(m, "content") else str(m)
                        preview = content[:200] + "..." if len(content) > 200 else content
                        steps.append(f"**[{elapsed:.1f}s]** {label} 回傳\n> {preview}")
                        history[-1] = {"role": "assistant", "content": "Agent 分析結果中..."}

                if final_response:
                    history[-1] = {"role": "assistant", "content": final_response}

                log = "### Agent 思考過程\n\n" + "\n\n---\n\n".join(steps)
                yield history, log

        total = time.time() - t0
        steps.append(f"**[{total:.1f}s] Done** -- 共 {loop_count} 輪工具呼叫")
        log = "### Agent 思考過程\n\n" + "\n\n---\n\n".join(steps)
        if final_response:
            history[-1] = {"role": "assistant", "content": final_response}
        yield history, log

    except Exception as e:
        import traceback
        history[-1] = {"role": "assistant", "content": f"Agent 錯誤: {e}"}
        steps.append(f"**失敗**: {e}\n```\n{traceback.format_exc()}\n```")
        log = "### Agent 思考過程\n\n" + "\n\n---\n\n".join(steps)
        yield history, log


# ===== Gradio UI =====
with gr.Blocks(title="RAG Research Agent") as demo:

    gr.Markdown(
        """
        # RAG Research Agent (ReAct)
        **自主決策 Agent** -- 自動選擇工具、推理、搜尋、回答
        
        | 工具 | 說明 |
        |------|------|
        | Knowledge Base | 本地向量知識庫 (Chroma) |
        | Web Search | 網路搜尋 (DuckDuckGo) |
        | Browse Webpage | 瀏覽並讀取網頁內容 |
        | LLM | Qwen2.5-72B-Instruct (HuggingFace) |
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="Agent 對話",
                height=500,
                render_markdown=True,
                placeholder="輸入問題，Agent 會自主決定如何搜尋和回答...",
            )
            with gr.Row():
                msg = gr.Textbox(
                    placeholder="例如: What is LangGraph? / 今天台灣天氣如何？",
                    show_label=False,
                    scale=5,
                    lines=1,
                )
                send = gr.Button("發送", scale=1, variant="primary")

        with gr.Column(scale=2):
            steps_md = gr.Markdown(
                value="### Agent 思考過程\n\n*等待查詢...*\n\n"
                      "Agent 會顯示:\n"
                      "- 決定使用哪個工具\n"
                      "- 搜尋查詢內容\n"
                      "- 工具回傳結果摘要\n"
                      "- 是否需要更多搜尋\n"
                      "- 最終回應生成",
            )

    with gr.Row():
        clear = gr.Button("清除對話")

    with gr.Accordion("範例問題", open=True):
        gr.Examples(
            examples=[
                ["What is LangGraph and how does it work?"],
                ["How do I create a custom retriever in LangChain?"],
                ["Python 最新版本是什麼？有什麼新功能？"],
                ["比較 LangChain 和 LlamaIndex 的差異"],
            ],
            inputs=msg,
        )

    def clear_all():
        return [], "### Agent 思考過程\n\n*等待查詢...*", ""

    send.click(run_agent, [msg, chatbot], [chatbot, steps_md]).then(
        lambda: "", outputs=msg
    )
    msg.submit(run_agent, [msg, chatbot], [chatbot, steps_md]).then(
        lambda: "", outputs=msg
    )
    clear.click(clear_all, outputs=[chatbot, steps_md, msg])


if __name__ == "__main__":
    print("啟動 RAG Research Agent (ReAct)...")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(
            font=[gr.themes.GoogleFont("Inter"), gr.themes.GoogleFont("Noto Sans TC")],
            font_mono=[gr.themes.GoogleFont("JetBrains Mono"), gr.themes.GoogleFont("Fira Code")],
        ),
        css="""
        .chatbot .message { font-size: 15px; line-height: 1.6; }
        """,
    )
