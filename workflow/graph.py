from langgraph.graph import StateGraph, START, END

from workflow.state import DataAnalystState

from workflow.nodes import (
    load_data_node,
    profile_data_node,
    validate_data_node,
    clean_data_node,
    analyze_data_node,
    preprocess_data_node,
    visualize_data_node
)


# Create StateGraph
builder = StateGraph(DataAnalystState)


# Register nodes
builder.add_node("loading", load_data_node)
builder.add_node("profiling", profile_data_node)
builder.add_node("validation", validate_data_node)
builder.add_node("cleaning", clean_data_node)
builder.add_node("analysis", analyze_data_node)
builder.add_node("preprocessing", preprocess_data_node)
builder.add_node("visualization", visualize_data_node)


# Connect nodes
builder.add_edge(START, "loading")
builder.add_edge("loading", "profiling")
builder.add_edge("profiling", "validation")
builder.add_edge("validation", "cleaning")
builder.add_edge("cleaning", "analysis")
builder.add_edge("analysis", "preprocessing")
builder.add_edge("preprocessing", "visualization")
builder.add_edge("visualization", END)


# Compile workflow
workflow = builder.compile()