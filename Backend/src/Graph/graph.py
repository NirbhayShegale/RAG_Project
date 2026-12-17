from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from src.Graph.state import RAGState

from src.Agent.RAG_Agent import RAG_Agent_node
from src.Tool.run_retrival import run_retrival

graph = StateGraph(RAGState)


graph.add_node("RetrivalTool", run_retrival)
graph.add_node("RAG_Agent_node", RAG_Agent_node)

graph.add_edge(START , "RetrivalTool")
graph.add_edge("RetrivalTool", "RAG_Agent_node")
graph.add_edge("RAG_Agent_node", END)

memory = MemorySaver()
workflow = graph.compile(checkpointer=memory)
