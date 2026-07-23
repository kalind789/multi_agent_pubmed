from typing import TypedDict, List
from langchain_core.documents import Document

class AgentState(TypedDict):
    question: str                   # the question asked by the user
    context_docs: List[Document]    # the context retrieved from the vectorstore
    draft_answer: str               # the answer that the agent drafts based on context
    claims: List[str]               # factual claim made by an agent (points made in the draft)
    verified_claims: List[dict]     # claims verified against the context (which of those points are actually true)
    final_answer: str               # final answer after agent verification