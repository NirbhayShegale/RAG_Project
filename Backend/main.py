from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
import uuid

load_dotenv()

from src.Ingestion.VectorDB import (
    close_vector_store,
    create_vector_store,
    load_chunks_from_collection,
)
from src.Graph.state import RAGState
from src.Graph.graph import chatbot

COLLECTION_NAME = "secure_rag"


def main():
    vector_store = None

    try:
        # Connect to the already-ingested Qdrant collection (no re-embedding needed).
        vector_store = create_vector_store(COLLECTION_NAME, recreate=False)
        chunked_documents = load_chunks_from_collection(COLLECTION_NAME)
        print(f"Loaded '{COLLECTION_NAME}' with {len(chunked_documents)} chunks.\n")

        thread_id = str(uuid.uuid4())
        config = {
            "configurable": {
                "thread_id": thread_id,
                "vector_store": vector_store,
                "chunked_documents": chunked_documents,
                "user_roles": ["all_employees", "engineering","sales"],
                "user_email": None,
            }
        }

        while True:
            query = input("You: ").strip()

            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                break

            turn_input: RAGState = {
                "messages": [HumanMessage(content=query)],
                "sources": [],
            }

            final_state = chatbot.invoke(turn_input, config=config)
            print(f"AI: {final_state['messages'][-1].content}\n")

    finally:
        if vector_store is not None:
            close_vector_store()


if __name__ == "__main__":
    main()
