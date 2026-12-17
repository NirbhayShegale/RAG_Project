from ..Retrival.QueryEnhancer import rewrite_query_with_history
from ..Retrival.Reranker import rerank_documents
from ..Retrival.RetrivalStrat import create_retriever
from ..Graph.state import RAGState
from ..Config.models import get_llm
from langchain_core.runnables import RunnableConfig


def retrival(
    query,
    vector_store,
    chunked_documents,
    user_roles=None,
    user_email=None,
    history=None,
):
    llm = get_llm()
    standalone_query = rewrite_query_with_history(query, llm, history=history)

    retriever = create_retriever(
        vector_store=vector_store,
        chunked_documents=chunked_documents,
        llm=llm,
        user_roles=user_roles,
        user_email=user_email,
    )
    retrieved_docs = retriever.invoke(standalone_query)

    if not retrieved_docs:
        return []

    reranked_docs, _ = rerank_documents(standalone_query, retrieved_docs)
    return reranked_docs


def run_retrival(state: RAGState, config: RunnableConfig):
    cfg = config.get("configurable", {})
    vector_store = cfg["vector_store"]
    chunked_documents = cfg["chunked_documents"]
    user_roles = cfg.get("user_roles", ["all_employees"])
    user_email = cfg.get("user_email")
    history = state.get("messages", [])

    reranked_docs = retrival(
        state["Userquery"],
        vector_store,
        chunked_documents,
        user_roles=user_roles,
        user_email=user_email,
        history=history,
    )

    # Keep a simple, deduplicated list of sources so the API can show citations.
    sources = []
    seen_doc_ids = set()
    for doc in reranked_docs:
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

    context_str = "\n\n".join(doc.page_content for doc in reranked_docs)
    return {"Context": context_str, "sources": sources}