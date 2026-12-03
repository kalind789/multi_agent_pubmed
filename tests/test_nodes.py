from langchain_core.documents import Document
from langgraph.graph import END

from pubmed_cove.graph import route_after_verify
from pubmed_cove.nodes import (
    current_answer,
    draft_node,
    extract_claims_node,
    has_failed_claims,
    reformat_parent_context,
    revise_node,
    verify_claims,
)
from pubmed_cove.prompts import INSUFFICIENT_EVIDENCE_ANSWER

from .conftest import audit_result, audits, claims_result


def test_reformat_parent_context_dedupes_and_uses_parent(docs, parent_dict):
    out = reformat_parent_context(docs, parent_dict)
    assert out.count("[PMID: 1]") == 1
    assert "FULL ABSTRACT ONE" in out
    assert "chunk A1" not in out
    # pubid 2 has no parent: falls back to the chunk text
    assert "[PMID: 2]" in out and "chunk B" in out


def test_reformat_parent_context_empty():
    assert reformat_parent_context([], {}) == ""


def test_has_failed_claims():
    assert not has_failed_claims([])
    assert not has_failed_claims(audits(True, True))
    assert has_failed_claims(audits(True, False))


def test_current_answer():
    assert current_answer({"draft_answer": "d"}) == "d"
    assert current_answer({"draft_answer": "d", "final_answer": "f"}) == "f"
    assert current_answer({}) == ""


def test_route_after_verify():
    assert route_after_verify({"verified_claims": audits(True), "iteration": 0}, 2) == END
    assert route_after_verify({}, 2) == END
    assert (
        route_after_verify({"verified_claims": audits(False), "iteration": 1}, 2) == "revise_answer"
    )
    assert route_after_verify({"verified_claims": audits(False), "iteration": 2}, 2) == END


def test_draft_node_empty_retrieval_skips_llm(make_deps):
    deps = make_deps(retrieved=[])
    out = draft_node({"question": "q"}, deps)
    assert out["draft_answer"] == INSUFFICIENT_EVIDENCE_ANSWER
    assert out["context_docs"] == []
    assert deps.draft_llm.calls == 0


def test_draft_node_normal(make_deps, docs):
    deps = make_deps(draft=("my draft",))
    out = draft_node({"question": "q"}, deps)
    assert out["draft_answer"] == "my draft"
    assert out["context_docs"] == docs
    assert out["iteration"] == 0
    assert deps.retriever.calls == ["q"]


def test_extract_claims(make_deps, docs):
    deps = make_deps(claims=(claims_result("a", "b"),))
    out = extract_claims_node({"context_docs": docs, "draft_answer": "text"}, deps)
    assert out == {"claims": ["a", "b"]}


def test_extract_claims_no_context_or_blank_answer(make_deps, docs):
    deps = make_deps()
    assert extract_claims_node({"context_docs": [], "draft_answer": "x"}, deps) == {"claims": []}
    assert extract_claims_node({"context_docs": docs, "draft_answer": "  "}, deps) == {"claims": []}
    assert deps.claims_llm.calls == 0


def test_verify_no_claims(make_deps):
    deps = make_deps()
    out = verify_claims({"claims": [], "draft_answer": "d"}, deps)
    assert out == {"verified_claims": [], "final_answer": "d"}
    assert deps.verify_llm.calls == 0


def test_verify_claims_without_context(make_deps):
    deps = make_deps()
    out = verify_claims({"claims": ["c"], "draft_answer": "d", "context_docs": []}, deps)
    assert len(out["verified_claims"]) == 1
    assert not out["verified_claims"][0].is_supported
    assert deps.verify_llm.calls == 0


def test_verify_claims_normal(make_deps, docs):
    deps = make_deps(verify=(audit_result(True, False),))
    state = {"claims": ["a", "b"], "draft_answer": "d", "context_docs": docs}
    out = verify_claims(state, deps)
    assert [a.is_supported for a in out["verified_claims"]] == [True, False]
    assert out["final_answer"] == "d"


def test_revise_keeps_answer_when_all_pass(make_deps, docs):
    deps = make_deps()
    state = {
        "question": "q",
        "draft_answer": "d",
        "verified_claims": audits(True),
        "context_docs": docs,
    }
    assert revise_node(state, deps) == {"final_answer": "d"}
    assert deps.revise_llm.calls == 0


def test_revise_rewrites_and_increments(make_deps, docs):
    deps = make_deps(revise=("better",))
    state = {
        "question": "q",
        "draft_answer": "d",
        "verified_claims": audits(False),
        "context_docs": docs,
        "iteration": 1,
    }
    assert revise_node(state, deps) == {"final_answer": "better", "iteration": 2}


def test_revise_without_context(make_deps):
    deps = make_deps()
    state = {"question": "q", "draft_answer": "d", "verified_claims": audits(False)}
    out = revise_node(state, deps)
    assert out["final_answer"] == INSUFFICIENT_EVIDENCE_ANSWER
    assert out["iteration"] == 1


def test_document_import_used():
    assert Document(page_content="x").page_content == "x"
