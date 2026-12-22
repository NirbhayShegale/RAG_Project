import os
from pathlib import Path

from dotenv import load_dotenv
from fastembed import TextEmbedding
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, Filter, PayloadSchemaType, VectorParams

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# __file__   -> ".../Backend/src/Ingestion/VectorDB.py"
# parents[0] -> ".../Backend/src/Ingestion"
# parents[1] -> ".../Backend/src"
# parents[2] -> ".../Backend"  (example output: Path("R:/gundu/EnterpriseRAG/Backend"))

load_dotenv(PROJECT_ROOT / ".env")
# Always loads Backend/.env even if the script is run from the repo root

QDRANT_URL = os.getenv("QDRANT_URL")
# Example output: None (uses local disk DB) OR "http://localhost:6333" (if set in .env)

QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
# Optional API key for Qdrant Cloud or an authenticated Qdrant server

QDRANT_LOCAL_PATH = str(PROJECT_ROOT / "qdrant.db")
# Example output: "R:\\gundu\\EnterpriseRAG\\Backend\\qdrant.db"

class LocalFastEmbeddings(Embeddings):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = TextEmbedding(model_name=model_name)
        # Loads the local ONNX embedding model (384-dimensional vectors)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Example input:  ["GPU worker baseline...", "Q3 sales notes..."]
        return [vec.tolist() for vec in self.model.embed(texts)]
        # self.model.embed(texts) yields one numpy array per text -> .tolist() makes plain floats
        # Example output: [[0.012, -0.045, ... (384 floats)], [0.031, 0.018, ... (384 floats)]]

    def embed_query(self, text: str) -> list[float]:
        # Example input:  "What are the GPU baseline requirements?"
        return next(self.model.query_embed(text)).tolist()
        # query_embed() yields 1 numpy vector -> next(...) grabs it -> .tolist() converts to list
        # Example output: [0.024, -0.019, ... (384 floats)]


VECTOR_SIZE = 384
# Must match the vector length produced by BAAI/bge-small-en-v1.5

embeddings = LocalFastEmbeddings(model_name="BAAI/bge-small-en-v1.5")
# Reusable embedding instance passed into QdrantVectorStore

client = (
    QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    if QDRANT_URL
    else QdrantClient(path=QDRANT_LOCAL_PATH)
)
# Example output: QdrantClient connected to local folder "R:/gundu/EnterpriseRAG/Backend/qdrant.db"
#                 (or to QDRANT_URL if configured in .env)

# LangChain stores Document.metadata inside Qdrant's payload under the "metadata" key,
# so indexed fields use the "metadata.<field>" dot path.
RBAC_INDEX_FIELDS = (
    "metadata.allowed_roles",
    "metadata.allowed_users",
    "metadata.source",
)
# Example stored payload structure in Qdrant:
# {
#     "page_content": "From: Vivek ...",
#     "metadata": {
#         "allowed_roles": ["exec"],
#         "allowed_users": ["ceo@redwood.ai", "vivek.kulkarni@redwood.ai"],
#         "source": "gmail",
#     },
# }


def create_vector_store(collection_name: str, recreate: bool = False):
    """Connect to (and create if needed) a Qdrant collection with RBAC payload indexes."""
    # Example call: create_vector_store("secure_rag", recreate=True)

    if recreate and client.collection_exists(collection_name):
        # On Windows, local Qdrant keeps storage.sqlite open during delete_collection(),
        # so old points can reappear on recreate. Clear all points first in local mode.
        if not QDRANT_URL:
            client.delete(collection_name=collection_name, points_selector=Filter())
        # client.collection_exists("secure_rag") -> True or False
        client.delete_collection(collection_name)
        # Deletes the old "secure_rag" collection so ingestion starts fresh

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        # Creates empty collection "secure_rag" storing 384-d vectors compared with cosine similarity

        # Keyword indexes let Qdrant filter by roles/users/source during vector search.
        for field_name in RBAC_INDEX_FIELDS:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )
            # Runs 3 times for: "metadata.allowed_roles", "metadata.allowed_users", "metadata.source"

    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    # Example output: LangChain QdrantVectorStore handle (supports .add_documents() & .as_retriever())


def load_chunks_from_collection(collection_name: str) -> list[Document]:
    """Read already-ingested chunks back from Qdrant (used by BM25 without re-ingesting)."""
    # Example call: load_chunks_from_collection("secure_rag")
    chunks: list[Document] = []
    offset = None
    # Pagination cursor: None means "start from the very first stored point"

    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        # Fetches up to 256 stored records per loop (skips 384-float vectors since BM25 only needs text)
        # Example page 1: points = [Record(...), ... (256 items)], offset = "a8f3..." (next page ID)
        # Example last page: points = [Record(...), ... (<=256 items)], offset = None

        for point in points:
            payload = point.payload or {}
            # Example payload:
            # {
            #     "page_content": "GPU worker baseline requirements...",
            #     "metadata": {"doc_id": "dsid_007f", "source": "confluence", "allowed_roles": ["all_employees"], ...},
            # }

            chunks.append(
                Document(
                    page_content=payload.get("page_content", ""),
                    metadata=payload.get("metadata", {}),
                )
            )
            # Rebuilds each Qdrant record into a LangChain Document object

        if offset is None:
            break
            # No more pages left in Qdrant -> exit the while loop

    return chunks
    # Example output: [Document(page_content="...", metadata={...}), ...] (all chunks in "secure_rag")


def close_vector_store():
    """Release the Qdrant client connection cleanly before Python shuts down."""
    client.close()

