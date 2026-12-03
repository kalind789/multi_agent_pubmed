from functools import partial

from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from .config import Settings, get_settings
from .dependencies import Dependencies
from .nodes import draft_node, extract_claims_node, has_failed_claims, revise_node, verify_claims
from .state import AgentState


def _make_llm(model: str, api_key: str | None, settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        api_key=api_key,  # type: ignore[arg-type]  # plain str is accepted at runtime
        model=model,
        temperature=0,
        timeout=settings.llm_timeout,
        max_retries=settings.llm_max_retries,
    )


def build_dependencies(
    vector_store=None,
    openai_api_key: str | None = None,
    parent_dict: dict | None = None,
    *,
    retriever=None,
    draft_llm=None,
    claims_llm=None,
    verify_llm=None,
    revise_llm=None,
    max_revisions: int | None = None,
    settings: Settings | None = None,
) -> Dependencies:
    """Create the LLM clients once. Any injected llm/retriever is used as-is (e.g. test fakes)."""
    settings = settings or get_settings()
    key = openai_api_key or settings.openai_api_key

    if retriever is None:
        if vector_store is None:
            raise ValueError("Provide either `retriever` or `vector_store`.")
        retriever = vector_store.as_retriever(search_kwargs={"k": settings.retrieval_k})

    return Dependencies(
        draft_llm=draft_llm or _make_llm(settings.draft_model, key, settings),
        claims_llm=claims_llm or _make_llm(settings.claims_model, key, settings),
        verify_llm=verify_llm or _make_llm(settings.verify_model, key, settings),
        revise_llm=revise_llm or _make_llm(settings.revise_model, key, settings),
        retriever=retriever,
        parent_dict=parent_dict or {},
        max_revisions=settings.max_revisions if max_revisions is None else max_revisions,
    )


def route_after_verify(state: AgentState, max_revisions: int) -> str:
    """Revise only if some claim failed and the revision budget is not exhausted."""
    if (
        has_failed_claims(state.get("verified_claims") or [])
        and state.get("iteration", 0) < max_revisions
    ):
        return "revise_answer"
    return END


def build_graph(deps: Dependencies):
    """Compile the CoVE graph from an already-built dependency holder."""
    builder = StateGraph(AgentState)

    builder.add_node("draft", partial(draft_node, deps=deps))
    builder.add_node("extract_claims", partial(extract_claims_node, deps=deps))
    builder.add_node("verify_claims", partial(verify_claims, deps=deps))
    builder.add_node("revise_answer", partial(revise_node, deps=deps))

    builder.set_entry_point("draft")
    builder.add_edge("draft", "extract_claims")
    builder.add_edge("extract_claims", "verify_claims")
    builder.add_conditional_edges(
        "verify_claims",
        partial(route_after_verify, max_revisions=deps.max_revisions),
        {"revise_answer": "revise_answer", END: END},
    )
    # Re-extract claims from the revised answer, then re-verify it
    builder.add_edge("revise_answer", "extract_claims")

    return builder.compile()


def build_cove_draft(
    vector_store=None,
    openai_api_key: str | None = None,
    parent_dict: dict | None = None,
    *,
    deps: Dependencies | None = None,
    **overrides,
):
    """Build the compiled app. Pass `deps` directly, or vector_store/parent_dict plus optional
    overrides (retriever, *_llm, max_revisions, settings)."""
    deps = deps or build_dependencies(vector_store, openai_api_key, parent_dict, **overrides)
    return build_graph(deps)
