from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from ..Config.models import get_llm
from ..Graph.state import RAGState
from ..Retrival.Reranker import rerank_documents
from ..Retrival.RetrivalStrat import create_retriever


@tool
def search_knowledge_base(query: str) -> str:
    """
    Search internal Redwood Inference company documents (Slack, Gmail, Jira, Linear,
    GitHub, Confluence, Google Drive, HubSpot, Fireflies) for facts, tickets, policies,
    incidents, emails, or project details. Pass a clear, standalone search query.
    """
    # Schema placeholder for LLM tool-calling; actual execution happens in `retrieval_tool_node`
    # so server-side RBAC (user_roles, user_email) from `config` can never be overridden by the LLM.
    return ""


def retrival(
    query: str,
    vector_store,
    chunked_documents,
    user_roles=None,
    user_email=None,
):
    """Run hybrid RBAC-filtered retrieval (Qdrant + BM25 + MultiQuery) and Cohere reranking."""
    llm = get_llm()

    retriever = create_retriever(
        vector_store=vector_store,
        chunked_documents=chunked_documents,
        llm=llm,
        user_roles=user_roles,
        user_email=user_email,
    )
    retrieved_docs = retriever.invoke(query)

    if not retrieved_docs:
        return []

    reranked_docs, _ = rerank_documents(query, retrieved_docs)
    return reranked_docs


def _format_docs_for_llm(docs) -> str:
    """Turn retrieved Document chunks into labeled text blocks the chatbot can cite."""
    if not docs:
        return "No matching documents found."

    blocks = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        file_name = doc.metadata.get("file_name", "")
        blocks.append(f"[{source} | {file_name}]\n{doc.page_content}")

    return "\n\n---\n\n".join(blocks)


def retrieval_tool_node(state: RAGState, config: RunnableConfig):
    """
    Execute every `search_knowledge_base` tool call requested by the chatbot,
    enforcing server-side RBAC from `config["configurable"]`.
    """
    cfg = config.get("configurable", {})
    vector_store = cfg["vector_store"]
    chunked_documents = cfg["chunked_documents"]
    user_roles = cfg.get("user_roles", ["all_employees"])
    user_email = cfg.get("user_email")

    last_message = state["messages"][-1]
    tool_messages = []

    # Preserve any citations already collected earlier in this same turn.
    sources = list(state.get("sources", []))
    seen_doc_ids = {item["doc_id"] for item in sources}

    for tool_call in last_message.tool_calls:
        query = (tool_call.get("args") or {}).get("query", "").strip()

        if not query:
            result_text = "No search query provided."
        else:
            docs = retrival(
                query=query,
                vector_store=vector_store,
                chunked_documents=chunked_documents,
                user_roles=user_roles,
                user_email=user_email,
            )
            result_text = _format_docs_for_llm(docs)

            for doc in docs:
                doc_id = doc.metadata.get("doc_id", "")
                if doc_id not in seen_doc_ids:
                    seen_doc_ids.add(doc_id)
                    sources.append(
                        {
                            "source": doc.metadata.get("source", "unknown"),
                            "doc_id": doc_id,
                            "file_name": doc.metadata.get("file_name", ""),
                        }
                    )

        tool_messages.append(
            ToolMessage(
                content=result_text,
                tool_call_id=tool_call["id"],
            )
        )

    return {"messages": tool_messages, "sources": sources}
