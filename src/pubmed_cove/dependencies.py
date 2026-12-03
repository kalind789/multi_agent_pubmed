"""Dependency holder shared by the graph nodes (kept separate to avoid import cycles)."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Dependencies:
    """Everything the nodes need from the outside world. Tests can pass fakes.

    - *_llm: chat models (anything with .invoke / .with_structured_output).
    - retriever: anything with .invoke(question) -> list[Document].
    - parent_dict: str(pubid) -> {"content": full abstract}.
    """

    draft_llm: Any
    claims_llm: Any
    verify_llm: Any
    revise_llm: Any
    retriever: Any
    parent_dict: dict = field(default_factory=dict)
    max_revisions: int = 2
