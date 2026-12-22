import argparse
import sys
import uuid
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
# Example output: Path("D:/Projects/New folder/RAG_Project/Backend")

# Allows running this file directly (IDE Run button) as well as via `python -m src.Ingestion.run_ingestion`.
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from src.Ingestion.Chunking import split_documents
from src.Ingestion.DocLoad import load_documents
from src.Ingestion.VectorDB import close_vector_store, create_vector_store

SAMPLE_DATA_DIR = BACKEND_ROOT / "data" / "sample"
RAW_DATA_DIR = BACKEND_ROOT / "data" / "raw"


def _make_chunk_ids(chunks) -> list[str]:
    """Give every chunk a repeatable UUID so re-running ingestion updates instead of duplicating."""
    chunk_ids = []
    seen_per_file = {}
    # Tracks how many chunks we've seen from each file so far: {"linear/eng.txt": 2}

    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        file_name = chunk.metadata.get("file_name", "unknown")
        file_key = f"{source}/{file_name}"
        # Example output: "linear/dsid_0001__ENG-30521.txt"

        chunk_num = seen_per_file.get(file_key, 0)
        seen_per_file[file_key] = chunk_num + 1

        # Same file + same chunk number -> always generates the exact same UUID.
        unique_key = f"{file_key}#{chunk_num}"
        # Example output: "linear/dsid_0001__ENG-30521.txt#0"

        chunk_ids.append(str(uuid.uuid5(uuid.NAMESPACE_URL, unique_key)))
        # Example output: "00267a7f-ab0f-5c65-b1c5-984f327a591a"

    return chunk_ids
    # Example output: ["00267a7f-...", "4f91c2a0-...", ...] (1 ID per chunk, e.g. 807 IDs)


def run_ingestion(folder_path, collection_name, batch_size=100, recreate=False):
    """Load .txt files, split them into chunks, embed them, and save them in Qdrant."""
    # Example call: run_ingestion(SAMPLE_DATA_DIR, "secure_rag", recreate=True)

    # Step 1: Load all .txt files and attach RBAC metadata (allowed_roles, allowed_users, source).
    documents = load_documents(folder_path)
    # Example output: [Document(page_content="...", metadata={"source": "linear", ...}), ...] (90 docs)

    if not documents:
        # Stop early so recreate=True never wipes Qdrant when the folder is empty or missing.
        raise ValueError(f"No .txt files found in '{folder_path}'.")

    # Step 2: Split each document into overlapping ~1000-char chunks and build repeatable IDs.
    chunks = split_documents(documents)
    # Example output: list of 807 smaller Document chunks (each keeps its parent RBAC metadata)

    chunk_ids = _make_chunk_ids(chunks)
    # Example output: 807 deterministic UUID strings matching `chunks` 1-to-1

    # Step 3: Open (or reset) the Qdrant collection.
    vector_store = create_vector_store(collection_name, recreate=recreate)
    # Example output: QdrantVectorStore connected to collection "secure_rag"

    # Step 4: Embed and upload chunks in small batches (100 at a time) so progress is visible.
    total = len(chunks)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        vector_store.add_documents(chunks[start:end], ids=chunk_ids[start:end])
        # Embeds these chunks with FastEmbed (384-d vectors) and upserts them into Qdrant.
        print(f"Uploaded {end}/{total} chunks")
        # Example output: "Uploaded 100/807 chunks", "Uploaded 200/807 chunks", ..., "Uploaded 807/807 chunks"

    return vector_store, chunks
    # Example output: (QdrantVectorStore, [807 Document chunks])


# Only runs when executed directly:
#   uv run python -m src.Ingestion.run_ingestion                  (sample, recreate)
#   uv run python -m src.Ingestion.run_ingestion --dataset raw    (raw, recreate)
#   uv run python -m src.Ingestion.run_ingestion --no-recreate    (upsert without wiping)
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["sample", "raw"], default="sample")
    parser.add_argument("--no-recreate", action="store_true")
    args = parser.parse_args()

    folder = RAW_DATA_DIR if args.dataset == "raw" else SAMPLE_DATA_DIR

    try:
        _, chunks = run_ingestion(
            folder_path=folder,
            collection_name="secure_rag",
            recreate=not args.no_recreate,
        )
        print(f"Done: {len(chunks)} chunks ingested from '{folder}' into 'secure_rag'.")
    finally:
        close_vector_store()
