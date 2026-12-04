from langgraph.graph import StateGraph, START, END

from langgraph.prebuilt import ToolNode, tools_condition

from agent.state import AgentState

from agent.nodes import call_model

from tools.task_tools import task_tools


# Create the graph

workflow = StateGraph(AgentState)


# Register nodes

workflow.add_node("llm", call_model)

workflow.add_node(
    "tools",
    ToolNode(task_tools)
)


# Define the starting point

workflow.add_edge(START, "llm")


# Conditional routing

workflow.add_conditional_edges(
    "llm",
    tools_condition,
)


# After executing a tool, return to the LLM

workflow.add_edge("tools", "llm")


# Compile the graph

agent_graph = workflow.compile()