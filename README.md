# Enterprise RBAC RAG

A Role-Based Access Control (RBAC) Retrieval-Augmented Generation system for multi-source enterprise knowledge bases. It combines **Qdrant** vector search, **BM25** keyword search, **Cohere** reranking, and **LangGraph** conversational orchestration with **mandatory, fail-closed RBAC pre-filtering** across both dense and sparse retrieval paths.

---

## Key Features

- **Pre-Retrieval RBAC Enforcement (Fail-Closed):** Documents are tagged at ingestion with `allowed_roles` and `allowed_users` metadata. Every query filters Qdrant payload indexes *before* vector similarity search and filters in-memory chunks *before* BM25 scoring—restricted chunks never reach the reranker or LLM.
- **Role-Level & User-Level Permissions:**
  - Source-based access rules across Confluence, Google Drive, GitHub, Jira, HubSpot, Fireflies, Slack, and Gmail.
  - Channel-aware Slack RBAC (`#eng*`, `#sec*`, `#incidents`, `#sales`, `#support`, `#product`, etc.).
  - Participant-level Gmail RBAC parsed from `From:`, `To:`, and `Cc:` headers so individual participants can access their own threads without holding an executive role.
- **Hybrid Retrieval + Reranking:**
  - Local embeddings via FastEmbed (`BAAI/bge-small-en-v1.5`, 384 dims) stored in Qdrant.
  - 50/50 `EnsembleRetriever` combining Qdrant semantic search and BM25 lexical search, expanded with `MultiQueryRetriever`.
  - Deduplication and Cohere `rerank-v3.5` (`top_n=5`) for high-precision context selection.
- **Conversational LangGraph Agent:**
  - History-aware query rewriting (`QueryEnhancer.py`) resolves follow-up pronouns into standalone search queries without inventing entity names.
  - Session memory isolated per user via `thread_id = f"{user_id}:{session_id}"` so users can never access another user's chat history.
  - Strict grounding system prompt with prompt-injection resistance and anti-leakage rules (never confirms whether restricted documents exist).
- **FastAPI Backend & Next.js Frontend:**
  - FastAPI REST service (`Backend/API/api.py`) with server-side persona/role lookup via the `X-User-Id` header and interactive OpenAPI docs (`/docs`).
  - Next.js 16 + React 19 + Tailwind CSS 4 web app (`Frontend/`, currently in early setup).

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion Pipeline"]
        Raw["Enterprise Docs\n(8 Connectors)"] --> Load["DocLoad.py\nRBAC Metadata Tagging"]
        Load --> Chunk["Chunking.py\n1000 chars / 100 overlap"]
        Chunk --> Embed["FastEmbed\nBAAI/bge-small-en-v1.5"]
        Embed --> Qdrant[("Qdrant\nPayload Indexes:\nallowed_roles, allowed_users, source")]
    end

    subgraph Query["Query & Agent Pipeline (LangGraph)"]
        User["User Request\n(X-User-Id header)"] --> Auth["Server-Side RBAC Lookup\n(roles + email)"]
        Auth --> Rewrite["QueryEnhancer\nHistory-Aware Rewrite"]
        Rewrite --> Hybrid["MultiQuery + Hybrid Search\n50% Qdrant (pre-filtered)\n50% BM25 (pre-filtered)"]
        Qdrant --> Hybrid
        Hybrid --> Rerank["Cohere rerank-v3.5\n(top 5)"]
        Rerank --> Agent["RAG Agent (Groq LLM)\nStrict Grounding + Citations"]
        Agent --> Resp["Answer + Sources + Latency"]
    end
```

---

## Repository Structure

```text
EnterpriseRAG/
├── Backend/
│   ├── API/
│   │   └── api.py                  # FastAPI server (/health, /users, /access, /chat)
│   ├── data/
│   │   ├── sample/                 # Committed 80-doc sample dataset (10 per source)
│   │   └── raw/                    # Gitignored full dataset (~40k files, optional)
│   ├── src/
│   │   ├── Agent/
│   │   │   ├── RAG_Agent.py        # LLM invocation & message state update
│   │   │   └── RAG_Agent_prompt.py # Grounding, citation & RBAC anti-leakage prompt
│   │   ├── Config/
│   │   │   └── models.py           # ChatGroq LLM configuration
│   │   ├── Graph/
│   │   │   ├── graph.py            # LangGraph StateGraph + MemorySaver
│   │   │   └── state.py            # RAGState TypedDict
│   │   ├── Ingestion/
│   │   │   ├── DocLoad.py          # Connector loader + RBAC metadata extraction
│   │   │   ├── Chunking.py         # RecursiveCharacterTextSplitter
│   │   │   ├── VectorDB.py         # Qdrant client, FastEmbed & payload indexes
│   │   │   └── run_ingestion.py    # Batch ingestion entrypoint
│   │   ├── Retrival/
│   │   │   ├── QueryEnhancer.py    # Follow-up question rewriter
│   │   │   ├── RetrivalStrat.py    # RBAC filters, Qdrant + BM25 hybrid & MultiQuery
│   │   │   └── Reranker.py         # Deduplication + Cohere rerank-v3.5
│   │   └── Tool/
│   │       └── run_retrival.py     # Retrieval node returning context + source citations
│   ├── main.py                     # Interactive CLI chat runner
│   ├── pyproject.toml              # Python dependencies (managed with uv)
│   └── .env.example                # Environment variable template
├── Frontend/                       # Next.js 16 + Tailwind CSS 4 frontend (WIP)
└── README.md
```

---

## RBAC Access Rules

### Document Source Permissions

| Source | Allowed Roles | Additional Rules |
| --- | --- | --- |
| `confluence` | `all_employees` | — |
| `google_drive` | `all_employees` | — |
| `github` | `engineering`, `product`, `exec` | — |
| `linear` | `engineering`, `product`, `exec` | — |
| `jira` | `support`, `engineering`, `exec` | — |
| `hubspot` | `sales`, `exec` | — |
| `fireflies` | `sales`, `product`, `exec` | — |
| `gmail` | `exec` | Also grants access to explicit `From` / `To` / `Cc` participants via `allowed_users` |
| `slack` | Channel-dependent | `#eng*`, `#sec*`, `#architecture`, `#devex`, `#incidents` → `engineering, exec`; `#sales`, `#marketing`, `#partnerships` → `sales, exec`; `#support`, `#customer-success` → `support, engineering, exec`; `#product` → `product, engineering, exec`; others → `all_employees` |

### Built-In Demo Personas (`X-User-Id` Header)

| `X-User-Id` | Name | Email | Roles |
| --- | --- | --- | --- |
| `intern` | Intern | `intern@redwood.ai` | `all_employees` |
| `engineer` | Software Engineer | `dev@redwood.ai` | `all_employees`, `engineering` |
| `sales` | Sales Rep | `rep@redwood.ai` | `all_employees`, `sales` |
| `support` | Support Agent | `support@redwood.ai` | `all_employees`, `support` |
| `vivek` | Vivek Kulkarni (Gmail Participant) | `vivek.kulkarni@redwood.ai` | `all_employees` (+ own Gmail threads) |
| `exec` | Executive | `ceo@redwood.ai` | `all_employees`, `exec` |

---

## Dataset

This repository includes a lightweight **80-document sample dataset** in `Backend/data/sample/` (10 documents per connector across all 8 sources, `< 1 MB` total) so you can run ingestion and verify every RBAC role and persona out of the box.

The full multi-connector dataset (~40,000 files / ~250 MB) is intentionally excluded from Git via `.gitignore` (`Backend/data/raw/`). If you place the full dataset under `Backend/data/raw/`, `run_ingestion.py` will automatically detect and use it instead of `Backend/data/sample/`.

---

## Quick Start

### Prerequisites

- **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+** (for the Next.js frontend)
- API keys for **Groq** (`GROQ_API_KEY`) and **Cohere** (`COHERE_API_KEY`)

### 1. Backend Setup

```bash
cd Backend

# Install dependencies
uv sync

# Configure environment variables
cp .env.example .env
# Edit .env and add your GROQ_API_KEY and COHERE_API_KEY
```

### 2. Ingest Documents into Qdrant

```bash
# Runs from Backend/ — uses data/raw if present, otherwise data/sample
uv run python -m src.Ingestion.run_ingestion
```

This creates a local Qdrant database in `Backend/qdrant.db/` (or connects to `QDRANT_URL` if set in `.env`).

### 3. Run the FastAPI Server

```bash
uv run uvicorn API.api:app --reload
```

- API base URL: `http://localhost:8000`
- Interactive Swagger docs: `http://localhost:8000/docs`

You can also test directly from the terminal via the CLI:

```bash
uv run python main.py
```

### 4. Test RBAC Endpoints

```bash
# Check health
curl http://localhost:8000/health

# Compare visible sources by role
curl -H "X-User-Id: intern" http://localhost:8000/access
curl -H "X-User-Id: engineer" http://localhost:8000/access
curl -H "X-User-Id: exec" http://localhost:8000/access

# Ask a question as a specific user
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-User-Id: engineer" \
  -d '{"query": "What are the GPU worker baseline requirements?"}'
```

### 5. Frontend Setup (WIP)

```bash
cd Frontend
npm install
npm run dev
```

Open `http://localhost:3000`.

---

## Design Decisions & Lessons Learned

1. **Single Payload-Indexed Vector Store vs. Per-Role Vector Stores:**
   Maintaining a separate vector collection per role duplicates embeddings across overlapping roles, inflates storage/ingestion cost, and breaks down with user-level permissions (like Gmail participants). Using a single Qdrant collection with `KEYWORD` payload indexes on `metadata.allowed_roles` and `metadata.allowed_users` enforces exact RBAC at query time with zero duplication.
2. **History-Aware Query Rewriting Instead of HyDE:**
   Hypothetical Document Embeddings (HyDE) caused hallucinations on internal enterprise queries because the LLM could not reliably guess internal employee names, document IDs, or ticket identifiers when generating hypothetical passages. Replacing HyDE with lightweight history-aware query rewriting (`QueryEnhancer.py`) combined with BM25 + dense hybrid search improved grounding and identifier recall.
3. **User-Isolated Conversation Threads:**
   Prefixing LangGraph checkpointer IDs with `f"{user_id}:{session_id}"` ensures conversation history cannot leak across users even if a session ID is reused.
