from pathlib import Path

from .Chunking import split_documents
from .DocLoad import load_documents
from .VectorDB import close_vector_store, create_vector_store

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = BACKEND_ROOT / "data" / "raw"
DEFAULT_SAMPLE_DIR = BACKEND_ROOT / "data" / "sample"


def resolve_data_dir() -> Path:
    """Use full data/raw when available locally, otherwise fall back to data/sample."""
    if DEFAULT_RAW_DIR.exists() and any(DEFAULT_RAW_DIR.rglob("*.txt")):
        return DEFAULT_RAW_DIR
    return DEFAULT_SAMPLE_DIR


def run_ingestion(
    folder_path,
    collection_name,
    limit=None,
    limit_per_source=None,
    batch_size=100,
    recreate=False,
):
    """Load raw files, split them into chunks, and upload them to Qdrant in batches."""
    documents = load_documents(folder_path, limit=limit, limit_per_source=limit_per_source)
    chunked_documents = split_documents(documents)
    vector_store = create_vector_store(collection_name, recreate=recreate)

    for start in range(0, len(chunked_documents), batch_size):
        batch = chunked_documents[start : start + batch_size]
        vector_store.add_documents(batch)

    return vector_store, chunked_documents


# Only run when this file is executed directly (never on import).
if __name__ == "__main__":
    data_dir = resolve_data_dir()
    try:
        _, chunks = run_ingestion(
            folder_path=data_dir,
            collection_name="secure_rag",
            limit_per_source=10,  # 10 docs per connector (80 total across all roles)
            recreate=True,
        )
        print(f"Ingested {len(chunks)} chunks from '{data_dir}' into 'secure_rag'.")
    finally:
        close_vector_store()