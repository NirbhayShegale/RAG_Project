from pathlib import Path

from .Chunking import split_documents
from .DocLoad import load_documents
from .VectorDB import close_vector_store, create_vector_store

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = BACKEND_ROOT / "data" / "sample"


def run_ingestion(
    folder_path,
    collection_name,
    batch_size=100,
    recreate=False,
):
    """Load files from folder_path, split into chunks, and upload to Qdrant in batches."""
    documents = load_documents(folder_path)
    chunked_documents = split_documents(documents)
    vector_store = create_vector_store(collection_name, recreate=recreate)

    for start in range(0, len(chunked_documents), batch_size):
        batch = chunked_documents[start : start + batch_size]
        vector_store.add_documents(batch)

    return vector_store, chunked_documents


# Only run when this file is executed directly (never on import).
if __name__ == "__main__":
    try:
        _, chunks = run_ingestion(
            folder_path=DEFAULT_DATA_DIR,
            collection_name="secure_rag",
            recreate=True,
        )
        print(f"Ingested {len(chunks)} chunks from '{DEFAULT_DATA_DIR}' into 'secure_rag'.")
    finally:
        close_vector_store()