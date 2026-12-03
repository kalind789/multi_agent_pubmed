from pubmed_cove.graph import build_dependencies, build_graph
from pubmed_cove.prompts import INSUFFICIENT_EVIDENCE_ANSWER

from .conftest import FakeRetriever, FakeStructuredLLM, FakeTextLLM, audit_result, claims_result


def test_all_claims_pass(make_deps):
    deps = make_deps(draft=("the draft",))
    result = build_graph(deps).invoke({"question": "q"})
    assert result["final_answer"] == result["draft_answer"] == "the draft"
    assert deps.revise_llm.calls == 0


def test_failing_claim_revised_then_passes(make_deps):
    deps = make_deps(
        draft=("bad draft",),
        verify=(audit_result(False), audit_result(True)),
        revise=("good answer",),
    )
    result = build_graph(deps).invoke({"question": "q"})
    assert result["draft_answer"] == "bad draft"
    assert result["final_answer"] == "good answer"
    assert result["iteration"] == 1
    assert deps.revise_llm.calls == 1


def test_persistent_failure_stops_at_max_revisions(make_deps):
    deps = make_deps(verify=(audit_result(False),), revise=("still bad",), max_revisions=2)
    result = build_graph(deps).invoke({"question": "q"})
    assert result["iteration"] == 2
    assert deps.revise_llm.calls == 2
    assert deps.verify_llm.calls == 3
    assert result["final_answer"] == "still bad"


def test_zero_max_revisions_never_revises(make_deps):
    deps = make_deps(verify=(audit_result(False),), max_revisions=0)
    result = build_graph(deps).invoke({"question": "q"})
    assert deps.revise_llm.calls == 0
    assert result["final_answer"] == "draft"


def test_empty_retrieval_returns_insufficient_evidence(make_deps):
    deps = make_deps(retrieved=[])
    result = build_graph(deps).invoke({"question": "q"})
    assert result["final_answer"] == INSUFFICIENT_EVIDENCE_ANSWER
    assert deps.draft_llm.calls == 0


def test_build_dependencies_uses_injected_fakes(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    llm = FakeTextLLM()
    s = FakeStructuredLLM([claims_result("x")])
    deps = build_dependencies(
        retriever=FakeRetriever([]),
        draft_llm=llm,
        claims_llm=s,
        verify_llm=s,
        revise_llm=llm,
        max_revisions=5,
    )
    assert deps.draft_llm is llm and deps.max_revisions == 5 and deps.parent_dict == {}


def test_build_dependencies_requires_retriever_or_store(monkeypatch):
    import pytest

    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    with pytest.raises(ValueError):
        build_dependencies()
