import os
from pathlib import Path

from dotenv import load_dotenv
from fastembed import TextEmbedding
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_LOCAL_PATH = str(PROJECT_ROOT / "qdrant.db")

class LocalFastEmbeddings(Embeddings):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(self.model.query_embed(text)).tolist()


VECTOR_SIZE = 384

embeddings = LocalFastEmbeddings(model_name="BAAI/bge-small-en-v1.5")

client = QdrantClient(url=QDRANT_URL) if QDRANT_URL else QdrantClient(path=QDRANT_LOCAL_PATH)

# LangChain stores Document.metadata inside Qdrant's payload under the "metadata" key,
# so indexed fields use the "metadata.<field>" dot path.
RBAC_INDEX_FIELDS = (
    "metadata.allowed_roles",
    "metadata.allowed_users",
    "metadata.source",
)


def create_vector_store(collection_name: str, recreate: bool = False):
    """Connect to (and create if needed) a Qdrant collection with RBAC payload indexes."""
    if recreate and client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

        # Keyword indexes let Qdrant filter by roles/users/source during vector search.
        for field_name in RBAC_INDEX_FIELDS:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )

    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )


def load_chunks_from_collection(collection_name: str) -> list[Document]:
    """Read already-ingested chunks back from Qdrant (used by BM25 without re-ingesting)."""
    chunks: list[Document] = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            chunks.append(
                Document(
                    page_content=payload.get("page_content", ""),
                    metadata=payload.get("metadata", {}),
                )
            )
        if offset is None:
            break

    return chunks


def close_vector_store():
    """Release the Qdrant client connection cleanly before Python shuts down."""
    client.close()
