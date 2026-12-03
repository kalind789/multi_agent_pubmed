"""Shared fakes: no network, no API keys."""

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableLambda

from pubmed_cove.dependencies import Dependencies
from pubmed_cove.nodes import AuditResultList, ClaimsList
from pubmed_cove.state import SingleClaimAudit


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.calls = []

    def invoke(self, question):
        self.calls.append(question)
        return self.docs


class FakeTextLLM(Runnable):
    """Chat-model stand-in: returns queued replies (last one repeats), records calls."""

    def __init__(self, replies=("answer",)):
        self.replies = list(replies)
        self.calls = 0

    def invoke(self, input, config=None, **kwargs):
        i = min(self.calls, len(self.replies) - 1)
        self.calls += 1
        return SimpleNamespace(content=self.replies[i])


class FakeStructuredLLM:
    """Returns queued structured results; the last one repeats."""

    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def _next(self, _prompt):
        i = min(self.calls, len(self.results) - 1)
        self.calls += 1
        return self.results[i]

    def with_structured_output(self, schema):
        return RunnableLambda(self._next)


def audits(*flags):
    return [
        SingleClaimAudit(claim=f"claim {i}", is_supported=f, explanation="x")
        for i, f in enumerate(flags)
    ]


def claims_result(*claims):
    return ClaimsList(claims=list(claims))


def audit_result(*flags):
    return AuditResultList(audits=audits(*flags))


@pytest.fixture
def docs():
    return [
        Document(page_content="chunk A1", metadata={"pubid": 1}),
        Document(page_content="chunk A2", metadata={"pubid": 1}),
        Document(page_content="chunk B", metadata={"pubid": 2}),
    ]


@pytest.fixture
def parent_dict():
    return {"1": {"content": "FULL ABSTRACT ONE"}}


@pytest.fixture
def make_deps(docs, parent_dict):
    def _make(
        *,
        retrieved=None,
        draft=("draft",),
        claims=None,
        verify=None,
        revise=("revised",),
        max_revisions=2,
    ):
        return Dependencies(
            draft_llm=FakeTextLLM(draft),
            claims_llm=FakeStructuredLLM(claims or (claims_result("c1"),)),
            verify_llm=FakeStructuredLLM(verify or (audit_result(True),)),
            revise_llm=FakeTextLLM(revise),
            retriever=FakeRetriever(docs if retrieved is None else retrieved),
            parent_dict=parent_dict,
            max_revisions=max_revisions,
        )

    return _make
