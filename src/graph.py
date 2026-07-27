from langgraph.graph import StateGraph, END
from src.state import AgentState
from src.nodes import draft_node, extract_claims_node, verify_claims, revise_node

def build_cove_draft(vector_store, openai_api_key):
    """
        The LangGraph tool that actually creates the agentic loop for us.
    """

    builder = StateGraph(AgentState)

    builder.add_node("draft", lambda state: draft_node(state=state, vector_store=vector_store, openai_api_key=openai_api_key))
    builder.add_node("extract_claims", lambda state: extract_claims_node(state=state, openai_api_key=openai_api_key))
    builder.add_node("verify_claims", lambda state: verify_claims(state=state, openai_api_key=openai_api_key))
    builder.add_node("revise_answer", lambda state: revise_node(state=state, openai_api_key=openai_api_key))

    builder.set_entry_point("draft")
    builder.add_edge("draft", "extract_claims")
    builder.add_edge("extract_claims", "verify_claims")
    builder.add_edge("verify_claims", "revise_answer")
    builder.add_edge("revise_answer", END)

    app = builder.compile()

    return app