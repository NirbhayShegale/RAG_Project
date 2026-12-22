from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from src.Agent.RAG_Agent_prompt import RAG_AGENT_SYSTEM_PROMPT
from src.Config.models import get_llm
from src.Graph.state import RAGState
from src.Tool.run_retrival import search_knowledge_base

# Safety cap so the chatbot can refine a search once if needed, but never loops forever.
MAX_SEARCH_CALLS_PER_TURN = 2


def _count_tool_calls_in_current_turn(messages) -> int:
    """Count how many ToolMessages were added since the latest user message."""
    count = 0
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, ToolMessage):
            count += 1
    return count


def chatbot_node(state: RAGState):
    """
    Main chatbot LLM node.

    - Sees the full conversation history (`state["messages"]`) plus any search results (`ToolMessage`).
    - Decides on its own whether to reply directly OR call `search_knowledge_base(query=...)`.
    """
    messages = state["messages"]
    llm = get_llm()

    messages_to_send = [SystemMessage(content=RAG_AGENT_SYSTEM_PROMPT), *messages]

    # Bind the search tool unless we already hit the per-turn search limit.
    if _count_tool_calls_in_current_turn(messages) < MAX_SEARCH_CALLS_PER_TURN:
        model = llm.bind_tools([search_knowledge_base])
    else:
        model = llm
        # Explicitly tell the model to stop calling tools so Groq never rejects a tool call.
        messages_to_send.append(
            SystemMessage(
                content=(
                    "Search limit reached for this turn. Do NOT call any tools. "
                    "Reply to the user now using only the retrieved documents above, or say: "
                    "\"I don't have enough information in the available documents to answer that.\""
                )
            )
        )

    response = model.invoke(messages_to_send)

    # `add_messages` in RAGState automatically appends this AIMessage to state["messages"].
    return {"messages": [response]}
