from dotenv import load_dotenv
import uuid

load_dotenv()

from src.Ingestion.VectorDB import (
    close_vector_store,
    create_vector_store,
    load_chunks_from_collection,
)
from src.Graph.state import RAGState
from src.Graph.graph import workflow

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

        first_turn = True

        while True:
            query = input("You: ").strip()

            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                break

            if first_turn:
                turn_input: RAGState = {"Userquery": query, "messages": []}
                first_turn = False
            else:
                turn_input = {"Userquery": query}

            final_state = workflow.invoke(turn_input, config=config)
            print(f"AI: {final_state['response'].content}\n")

    finally:
        if vector_store is not None:
            close_vector_store()


if __name__ == "__main__":
    main()
