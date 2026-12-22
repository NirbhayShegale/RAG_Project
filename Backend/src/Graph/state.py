from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class RAGState(TypedDict):
    # Full conversation history: HumanMessage, AIMessage (with/without tool calls), ToolMessage.
    # `add_messages` automatically appends new messages to the checkpointed conversation.
    messages: Annotated[list[BaseMessage], add_messages]

    # Deduplicated citations collected during the current turn (reset to [] on each new user message).
    sources: list[dict[str, Any]]
