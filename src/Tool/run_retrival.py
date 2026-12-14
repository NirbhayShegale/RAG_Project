from ..Retrival.QueryEnhancer import HYDE
from ..Retrival.Reranker import rerank_documents
from ..Retrival.RetrivalStrat import create_retriever
from ..Graph.state import RAGState
from ..Config.models import get_llm
from ..Config.logger import get_logger
from langchain_core.runnables import RunnableConfig



def retrival(query, vector_store, chunked_documents):
    llm = get_llm()
    enhanced_query = HYDE(query, llm)

    retriever = create_retriever(vector_store, chunked_documents, llm)
    retrieved_docs = retriever.invoke(enhanced_query)

    reranked_docs, rerank_response = rerank_documents(enhanced_query, retrieved_docs)

    return reranked_docs


def run_retrival(state: RAGState, config: RunnableConfig):
    cfg = config.get("configurable", {})
    vector_store = cfg["vector_store"]
    chunked_documents = cfg["chunked_documents"]

    reranked_docs = retrival(state['Userquery'], vector_store, chunked_documents)
    context_str = "\n\n".join(doc.page_content for doc in reranked_docs)
    return {"Context": context_str}