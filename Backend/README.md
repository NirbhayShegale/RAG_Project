# Enterprise RBAC RAG — Backend

FastAPI + LangGraph + Qdrant backend for the Enterprise RBAC RAG system.

For full architecture, RBAC access rules, and setup instructions, see the [root README](../README.md).

## Quick Commands

Run from `Backend/`:

```bash
# 1. Install dependencies
uv sync

# 2. Configure API keys
cp .env.example .env

# 3. Ingest sample dataset into local Qdrant (Backend/qdrant.db/)
uv run python -m src.Ingestion.run_ingestion

# 4. Start the API server (Swagger UI at http://localhost:8000/docs)
uv run uvicorn API.api:app --reload

# Optional: Interactive CLI mode
uv run python main.py
```
