from langchain_classic.retrievers import EnsembleRetriever, MultiQueryRetriever
from langchain_community.retrievers import BM25Retriever
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue


def build_rbac_filter(user_roles: list[str], user_email: str | None = None) -> Filter:
    """
    Build a Qdrant pre-filter so vector search ONLY looks at chunks this user can access.

    A chunk is allowed if:
      - any of user_roles is in metadata.allowed_roles, OR
      - user_email is in metadata.allowed_users (e.g., private Gmail threads).
    """
    clean_roles = [role.lower() for role in user_roles if role]
    conditions = []

    if clean_roles:
        conditions.append(
            FieldCondition(
                key="metadata.allowed_roles",
                match=MatchAny(any=clean_roles),
            )
        )

    if user_email:
        conditions.append(
            FieldCondition(
                key="metadata.allowed_users",
                match=MatchValue(value=user_email.strip().lower()),
            )
        )

    # Fail closed: if neither roles nor email were provided, match nothing.
    if not conditions:
        return Filter(
            must=[
                FieldCondition(
                    key="metadata.allowed_roles",
                    match=MatchValue(value="__no_access__"),
                )
            ]
        )

    # `should` means OR: matching either a role OR an explicit email grants access.
    return Filter(should=conditions)


def filter_chunks_for_user(
    documents: list,
    user_roles: list[str],
    user_email: str | None = None,
) -> list:
    """Apply the exact same RBAC rule to in-memory chunks before BM25 keyword search."""
    roles_set = {role.lower() for role in user_roles if role}
    email = user_email.strip().lower() if user_email else None

    allowed_docs = []
    for doc in documents:
        doc_roles = {r.lower() for r in doc.metadata.get("allowed_roles", [])}
        doc_users = {u.lower() for u in doc.metadata.get("allowed_users", [])}

        has_role_access = bool(roles_set & doc_roles)
        has_user_access = bool(email and email in doc_users)

        if has_role_access or has_user_access:
            allowed_docs.append(doc)

    return allowed_docs


def create_retriever(
    vector_store,
    chunked_documents,
    llm,
    user_roles: list[str] | None = None,
    user_email: str | None = None,
    k: int = 10,
):
    """Build a hybrid (Qdrant + BM25) retriever with mandatory RBAC pre-filtering."""
    if user_roles is None:
        user_roles = ["all_employees"]

    # 1. Vector retriever with Qdrant-side RBAC pre-filtering
    rbac_filter = build_rbac_filter(user_roles, user_email)
    vector_retriever = vector_store.as_retriever(
        search_kwargs={"k": k, "filter": rbac_filter}
    )

    # 2. Keyword (BM25) retriever over only the chunks this user is allowed to see
    allowed_chunks = filter_chunks_for_user(chunked_documents, user_roles, user_email)

    if allowed_chunks:
        bm25_retriever = BM25Retriever.from_documents(allowed_chunks, k=k)
        base_retriever = EnsembleRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            weights=[0.5, 0.5],
        )
    else:
        # BM25 cannot be built on an empty list; vector_retriever will safely return [].
        base_retriever = vector_retriever

    # 3. Expand the query into multiple phrasings to improve recall
    return MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm,
    )