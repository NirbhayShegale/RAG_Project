"""
Simple, readable FastAPI backend for the Enterprise RBAC RAG system.

Run from the project root:
    uv run uvicorn API.api:app --reload

Then open interactive docs at:
    http://localhost:8000/docs
"""

import time
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

load_dotenv()

from src.Graph.graph import chatbot
from src.Graph.state import RAGState
from src.Ingestion.VectorDB import (
    close_vector_store,
    create_vector_store,
    load_chunks_from_collection,
)
from src.Retrival.RetrivalStrat import filter_chunks_for_user

COLLECTION_NAME = "secure_rag"


# ==============================================================================
# 1. Demo Users & Server-Side RBAC Lookup
# ==============================================================================
# In real production apps, user identity comes from a JWT token and roles come
# from a database. Here we keep a simple dictionary so it is easy to read and test.
# IMPORTANT: Roles are always looked up on the server — never trusted from the body.

USERS = {
    "intern": {
        "user_id": "intern",
        "name": "Intern",
        "email": "intern@redwood.ai",
        "roles": ["all_employees"],
    },
    "engineer": {
        "user_id": "engineer",
        "name": "Software Engineer",
        "email": "dev@redwood.ai",
        "roles": ["all_employees", "engineering"],
    },
    "sales": {
        "user_id": "sales",
        "name": "Sales Rep",
        "email": "rep@redwood.ai",
        "roles": ["all_employees", "sales"],
    },
    "support": {
        "user_id": "support",
        "name": "Support Agent",
        "email": "support@redwood.ai",
        "roles": ["all_employees", "support"],
    },
    "vivek": {
        "user_id": "vivek",
        "name": "Vivek Kulkarni (Gmail Participant)",
        "email": "vivek.kulkarni@redwood.ai",
        "roles": ["all_employees"],
    },
    "exec": {
        "user_id": "exec",
        "name": "Executive",
        "email": "ceo@redwood.ai",
        "roles": ["all_employees", "exec"],
    },
}


def get_current_user(x_user_id: str = Header(default="intern")) -> dict:
    """Read X-User-Id from the request header and return that user's roles and email."""
    user = USERS.get(x_user_id.strip().lower())
    if user is None:
        valid_ids = ", ".join(USERS.keys())
        raise HTTPException(
            status_code=401,
            detail=f"Unknown X-User-Id '{x_user_id}'. Try one of: {valid_ids}",
        )
    return user


# ==============================================================================
# 2. Request & Response Schemas
# ==============================================================================

class UserInfo(BaseModel):
    user_id: str
    name: str
    email: str
    roles: list[str]


class SourceItem(BaseModel):
    source: str
    doc_id: str
    file_name: str


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, description="The question to ask the RAG assistant.")
    session_id: str | None = Field(
        default=None,
        description="Optional session ID for multi-turn follow-up questions.",
    )


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    user: UserInfo
    sources: list[SourceItem]
    latency_ms: int


# ==============================================================================
# 3. App Startup & Shutdown (Lifespan)
# ==============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the existing Qdrant collection once on startup, and close it on shutdown."""
    app.state.vector_store = create_vector_store(COLLECTION_NAME, recreate=False)
    app.state.chunked_documents = load_chunks_from_collection(COLLECTION_NAME)
    print(f"API ready: loaded '{COLLECTION_NAME}' with {len(app.state.chunked_documents)} chunks.")
    try:
        yield
    finally:
        close_vector_store()


app = FastAPI(
    title="Redwood Enterprise RBAC RAG API",
    description="Role-based RAG API over EnterpriseRAG-Bench with Qdrant + BM25 + Cohere reranking.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow local frontends (Streamlit, React, Next.js) to talk to this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# 4. Endpoints
# ==============================================================================

@app.get("/health")
def health_check():
    """Quick check to verify the API and vector store are loaded."""
    return {
        "status": "ok",
        "collection": COLLECTION_NAME,
        "chunks_loaded": len(app.state.chunked_documents),
    }


@app.get("/users", response_model=list[UserInfo])
def list_demo_users():
    """List all available demo personas you can pass in the X-User-Id header."""
    return list(USERS.values())


@app.get("/access")
def check_my_access(user: dict = Depends(get_current_user)):
    """Show how many chunks and which sources the current user is allowed to see."""
    allowed_chunks = filter_chunks_for_user(
        app.state.chunked_documents,
        user_roles=user["roles"],
        user_email=user["email"],
    )
    visible_sources = sorted({doc.metadata.get("source", "unknown") for doc in allowed_chunks})

    return {
        "user": user,
        "accessible_chunks": len(allowed_chunks),
        "total_chunks": len(app.state.chunked_documents),
        "visible_sources": visible_sources,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, user: dict = Depends(get_current_user)) -> ChatResponse:
    """Ask a question as the authenticated user (enforces RBAC on retrieval)."""
    start_time = time.perf_counter()
    session_id = req.session_id or str(uuid.uuid4())

    # Prefix thread_id with user_id so one user can never reuse another user's chat history.
    thread_id = f"{user['user_id']}:{session_id}"

    config = {
        "configurable": {
            "thread_id": thread_id,
            "vector_store": app.state.vector_store,
            "chunked_documents": app.state.chunked_documents,
            "user_roles": user["roles"],
            "user_email": user["email"],
        }
    }

    # Append the new user message and reset `sources` so citations reflect only this turn.
    turn: RAGState = {
        "messages": [HumanMessage(content=req.query)],
        "sources": [],
    }

    try:
        result = chatbot.invoke(turn, config=config)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG pipeline error: {exc}") from exc

    latency_ms = int((time.perf_counter() - start_time) * 1000)
    final_answer = result["messages"][-1].content

    return ChatResponse(
        answer=final_answer,
        session_id=session_id,
        user=UserInfo(**user),
        sources=[SourceItem(**src) for src in result.get("sources", [])],
        latency_ms=latency_ms,
    )
