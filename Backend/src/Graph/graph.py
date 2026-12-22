from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.Agent.RAG_Agent import chatbot_node
from src.Graph.state import RAGState
from src.Tool.run_retrival import retrieval_tool_node


def should_use_tools(state: RAGState) -> str:
    """
    Route after the chatbot responds:
    - If the LLM requested a `search_knowledge_base` tool call -> go to "tools"
    - Otherwise -> finish this turn (END) and send the reply to the user
    """
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return END


# Build the RAG Chatbot loop:
#   Direct chat ("hi", "thanks"):  START -> chatbot -> END
#   Knowledge question:            START -> chatbot -> tools (RBAC search) -> chatbot -> END
graph = StateGraph(RAGState)

graph.add_node("chatbot", chatbot_node)
graph.add_node("tools", retrieval_tool_node)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges(
    "chatbot",
    should_use_tools,
    {"tools": "tools", END: END},
)
graph.add_edge("tools", "chatbot")

# Keeps multi-turn chat history in memory per `thread_id`.
memory = MemorySaver()
chatbot = graph.compile(checkpointer=memory)
