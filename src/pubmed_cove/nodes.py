import json

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from .dependencies import Dependencies
from .prompts import (
    DRAFT_HUMAN_PROMPT,
    DRAFT_SYSTEM_PROMPT,
    EXTRACT_CLAIMS_SYSTEM_PROMPT,
    INSUFFICIENT_EVIDENCE_ANSWER,
    REVISE_HUMAN_PROMPT,
    REVISE_SYSTEM_PROMPT,
    VERIFY_SYSTEM_PROMPT,
)
from .state import AgentState, SingleClaimAudit

STRUCTURED_RETRY_ATTEMPTS = 3


class ClaimsList(BaseModel):
    claims: list[str]


class AuditResultList(BaseModel):
    audits: list[SingleClaimAudit]


def reformat_context(context_docs):
    formatted_context = ""
    for doc in context_docs:
        pmid = doc.metadata.get("pubid")
        formatted_context += f"[PMID: {pmid}] \n{doc.page_content}\n\n"

    return formatted_context


def reformat_parent_context(context_docs, parent_dict):
    """Look up the full parent abstract of each retrieved child chunk (deduplicated)."""
    formatted_context = ""
    seen = set()
    for doc in context_docs:
        pmid = str(doc.metadata.get("pubid"))
        if pmid in seen:
            continue
        seen.add(pmid)
        parent = parent_dict.get(pmid)
        text = parent["content"] if parent else doc.page_content
        formatted_context += f"[PMID: {pmid}] \n{text}\n\n"

    return formatted_context


def has_failed_claims(audits: list[SingleClaimAudit]) -> bool:
    return any(not audit.is_supported for audit in audits)


def current_answer(state: AgentState) -> str:
    """The latest answer: the revised one if a revision happened, else the draft."""
    return state.get("final_answer") or state.get("draft_answer", "")


def _structured(llm, schema):
    return llm.with_structured_output(schema).with_retry(
        stop_after_attempt=STRUCTURED_RETRY_ATTEMPTS
    )


def draft_node(state: AgentState, deps: Dependencies):
    """Based on the user's question, have an agent draft an answer"""
    question = state["question"]

    result = deps.retriever.invoke(question)

    # Nothing retrieved: don't send an empty context to the LLM
    if not result:
        return {
            "context_docs": [],
            "draft_answer": INSUFFICIENT_EVIDENCE_ANSWER,
            "iteration": 0,
        }

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", DRAFT_SYSTEM_PROMPT),
            ("human", DRAFT_HUMAN_PROMPT),
        ]
    )
    chain = prompt | deps.draft_llm
    response = chain.invoke(
        {
            "context": reformat_context(result),
            "question": question,
        }
    )

    return {
        "context_docs": result,
        "draft_answer": response.content,
        "iteration": 0,
    }


def extract_claims_node(state: AgentState, deps: Dependencies):
    """From the current answer (draft, or revision on later passes) extract claims"""
    # No evidence means the answer is the canned insufficient-evidence message: nothing to audit
    if not state.get("context_docs"):
        return {"claims": []}

    answer = current_answer(state)
    if not answer.strip():
        return {"claims": []}

    prompt = ChatPromptTemplate.from_messages([("system", EXTRACT_CLAIMS_SYSTEM_PROMPT)])
    chain = prompt | _structured(deps.claims_llm, ClaimsList)
    response = chain.invoke({"draft_answer": answer})

    return {"claims": response.claims}


def verify_claims(state: AgentState, deps: Dependencies):
    claims = state.get("claims") or []
    answer = current_answer(state)

    # Nothing to verify: the current answer stands as is
    if not claims:
        return {"verified_claims": [], "final_answer": answer}

    context_docs = state.get("context_docs") or []
    if not context_docs:
        audits = [
            SingleClaimAudit(
                claim=c, is_supported=False, explanation="No source context available."
            )
            for c in claims
        ]
        return {"verified_claims": audits, "final_answer": answer}

    # Verify against the full parent abstracts, not just the retrieved child chunks
    formatted_context = reformat_parent_context(context_docs, deps.parent_dict)

    prompt = ChatPromptTemplate.from_messages([("system", VERIFY_SYSTEM_PROMPT)])
    chain = prompt | _structured(deps.verify_llm, AuditResultList)
    response = chain.invoke({"context": formatted_context, "claims": claims})

    return {"verified_claims": list(response.audits), "final_answer": answer}


def revise_node(state: AgentState, deps: Dependencies):
    question = state["question"]
    answer = current_answer(state)
    audits = state.get("verified_claims") or []
    iteration = state.get("iteration", 0)
    context_docs = state.get("context_docs") or []

    # If all claims have passed (or there is nothing to audit), keep the answer
    if not has_failed_claims(audits):
        return {"final_answer": answer}

    # Without any context there is nothing to ground a revision in
    if not context_docs:
        return {"final_answer": INSUFFICIENT_EVIDENCE_ANSWER, "iteration": iteration + 1}

    formatted_context = reformat_parent_context(context_docs, deps.parent_dict)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", REVISE_SYSTEM_PROMPT),
            ("human", REVISE_HUMAN_PROMPT),
        ]
    )
    chain = prompt | deps.revise_llm
    response = chain.invoke(
        {
            "context": formatted_context,
            "draft": answer,
            "audits": json.dumps([a.model_dump() for a in audits], indent=2),
            "question": question,
        }
    )

    return {"final_answer": response.content, "iteration": iteration + 1}
