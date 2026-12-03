from typing import TypedDict

from langchain_core.documents import Document
from pydantic import BaseModel


class SingleClaimAudit(BaseModel):
    """The verdict on one claim, checked against the source context."""

    claim: str
    is_supported: bool
    explanation: str


class AgentState(TypedDict, total=False):
    question: str  # the question asked by the user
    context_docs: list[Document]  # the context retrieved from the vectorstore
    draft_answer: str  # the answer that the agent drafts based on context
    claims: list[str]  # factual claims made in the current answer
    verified_claims: list[SingleClaimAudit]  # audit of each claim against the context
    final_answer: str  # latest verified/revised answer
    iteration: int  # number of revisions performed so far
