from langchain_core.messages import HumanMessage, SystemMessage

REWRITER_SYSTEM_PROMPT = """You rewrite follow-up questions into standalone search queries for a company knowledge base.

Rules:
- Use the recent conversation history ONLY to resolve unclear references (like "it", "they", "that incident", or "their policy").
- Return ONE clear, self-contained search query.
- Do NOT answer the question.
- Do NOT invent new facts, names, dates, or technical terms that were not mentioned.
- If the latest question is already self-contained, return it unchanged.
- Output ONLY the rewritten query with no quotes or explanation."""


def _format_recent_history(history: list, max_messages: int = 6) -> str:
    """Turn the last few chat messages into readable 'User / Assistant' lines."""
    lines = []
    for msg in history[-max_messages:]:
        role = "User" if getattr(msg, "type", "") == "human" else "Assistant"
        content = getattr(msg, "content", str(msg)).strip()
        # Keep assistant turns compact so entity names stay clear without long walls of text.
        if len(content) > 400:
            content = content[:400] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def rewrite_query_with_history(
    query: str,
    llm,
    history: list | None = None,
    max_history_messages: int = 6,
) -> str:
    """Rewrite a follow-up question into a standalone query using recent chat history."""
    # On the first turn (no chat history), skip the extra LLM call completely.
    if not history:
        return query

    formatted_history = _format_recent_history(history, max_messages=max_history_messages)
    user_prompt = (
        f"Recent conversation:\n{formatted_history}\n\n"
        f"Latest user question:\n{query}\n\n"
        "Standalone search query:"
    )

    response = llm.invoke(
        [
            SystemMessage(content=REWRITER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )
    rewritten = (response.content or "").strip().strip('"').strip("'")
    return rewritten or query
