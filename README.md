# PubMed AI — A Chain-of-Verification QA Agent

**TL;DR:** Learned LangGraph (StateGraph, nodes, compiled graphs) and LangChain (prompt chains, structured output, vector stores) by building a Chain-of-Verification QA agent over PubMedQA. Sped up answer generation from **37 minutes to ~1m35s for 100 questions** by swapping a sequential loop for concurrent `graph.batch_as_completed()`. Evaluated the result with ragas — faithfulness came out high (0.88), meaning the agent mostly isn't hallucinating relative to what it retrieves, but context recall and factual correctness are lower, pointing at retrieval as the next thing to improve.

Building on my RAG experience, this project consists of a retrieval-augmented question-answering agent over the [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) dataset. Instead of answering in one shot, the agent drafts an answer, extracts the individual factual claims it made, checks each claim against the retrieved source abstracts, and revises the answer if anything doesn't hold up. This is the **Chain-of-Verification (CoVE)** pattern.

## Setup and usage

```bash
uv sync --extra dev          # or: pip install -e ".[dev]"
cp .env.example .env         # then fill in OPENAI_API_KEY and HF_TOKEN
pubmed-cove --question "Does vitamin D supplementation reduce the risk of fractures?"
# equivalent: python -m pubmed_cove --question "..."
```

Models, retrieval `k`, `sample_size`, and storage paths are configurable via environment variables or `.env` (see `.env.example` and `src/pubmed_cove/config.py`). The first run downloads the dataset and builds the Chroma index under `data/chroma_store`.

## Architecture

```
question
   │
   ▼
┌─────────┐    ┌────────────────┐    ┌───────────────┐  any claim failed   ┌───────────────┐
│  draft  │───▶│ extract_claims │───▶│ verify_claims │────────────────────▶│ revise_answer │
└─────────┘    └───────▲────────┘    └───────┬───────┘  and iteration <    └───────┬───────┘
     │                 │                     │          max_revisions              │
     │                 └─────────────────────┼─────────────────────────────────────┘
     │                    re-extract + re-verify the revised answer
     │                                       │ all claims passed (or cap reached)
     │                                       ▼
     └── retrieves top-k child chunks      final_answer
         from a Chroma vector store;
         verify looks up their parent abstracts
```

- **`src/pubmed_cove/ingest.py`** — loads PubMedQA abstracts from Hugging Face and uses **child-parent chunking**: each abstract section (child) is embedded with `OpenAIEmbeddings` and stored in a **Chroma** vector store persisted to `data/chroma_store`, with the abstract's `pubid` in its metadata, while the full abstracts (parents) are kept in a `parent_dict` keyed by PMID and saved next to the index as JSON. The collection name and parent file include `sample_size`, so changing it builds a fresh index. On later runs with the same `sample_size` the cache is checked first, so neither the dataset download nor re-embedding happens.
- **`src/pubmed_cove/graph.py`** — builds the LLM clients once, wires the nodes into a `langgraph.StateGraph` with a conditional revise loop, and compiles it into a runnable agent.
- **`src/pubmed_cove/dependencies.py`** — the `Dependencies` dataclass (LLMs, retriever, parent dict, revision cap) that is injected into every node.
- **`src/pubmed_cove/nodes.py`** — the actual logic for each step (draft, extract claims, verify claims, revise) and the routing function.
- **`src/pubmed_cove/prompts.py`** — all prompt templates.
- **`src/pubmed_cove/state.py`** — the `AgentState` TypedDict that flows through the graph, plus the typed `SingleClaimAudit` model.
- **`src/pubmed_cove/config.py`** — `Settings` (models, `k`, `sample_size`, paths, timeouts, `max_revisions`) loaded from env vars / `.env`.
- **`tests/`** — pytest suite using fake LLMs and a stub retriever (no API keys or network needed). Run with `uv run pytest`.
- **`eval.py`** — runs the agent over N PubMedQA questions and scores it with [ragas](https://github.com/explodinggradients/ragas). *Note: this script is not currently in the repo, so the numbers below can't be reproduced from it yet.*

## The CoVE pattern, node by node

1. **`draft_node`** — retrieves the top-k (default 3) most relevant child chunks for the question and asks an LLM to draft an answer grounded in them. If nothing is retrieved, it returns an "insufficient evidence" answer without calling the LLM.
2. **`extract_claims_node`** — asks a second LLM call to break that draft into a list of discrete, self-contained factual claims.
3. **`verify_claims`** — checks *each* claim against the full parent abstracts (looked up via the retrieved chunks' `pubid` metadata and deduplicated) and labels it supported or unsupported, with an explanation.
4. **`revise_node`** — if every claim passed, the draft ships as-is. If any claim failed, an editor pass rewrites the answer, drops the unsupported claims, and adds PMID citations. The revised answer then goes back through claim extraction and verification, up to `max_revisions` times (default 2); after that the latest answer is returned.

The point of splitting this into four LLM calls instead of one is that it's much easier (and more reliable) to fact-check a single, isolated claim than to judge whether an entire paragraph is "basically correct." It trades latency for a real reduction in hallucination.

## Evaluation

`eval.py` runs the agent over a batch of PubMedQA questions and scores the results with three ragas metrics. Latest run (100 samples):

| Metric | Score | What it actually measures |
|---|---|---|
| `context_recall` | 0.52 | Did retrieval fetch the right documents? Ragas breaks the *reference* (ground-truth) answer into individual statements and checks how many are traceable back to the retrieved context. Low score → the retriever isn't pulling in the abstracts the question actually needs. |
| `faithfulness` | 0.88 | Is the generated answer grounded in what was retrieved, or hallucinated? Ragas breaks the *generated* answer into claims and checks what fraction are supported by the retrieved context (not the reference). |
| `factual_correctness` (F1) | 0.39 | Does the final answer match the ground-truth answer? Precision/recall over claims, compared directly against the reference — independent of what was retrieved. |

Reading these together: faithfulness is high (the agent isn't inventing things relative to its sources), but context recall and factual correctness are the weak points — the retriever often isn't surfacing the one abstract that actually contains the answer, out of only 100 indexed abstracts, k=3 retrieved per question. That's the next thing worth improving, not the generation/verification loop itself.

## What I learned building this

**That an "agent" is just a graph of plain functions over shared state.** LangGraph's `StateGraph` is less magical than it sounds: you define a `TypedDict` schema (`AgentState`), write ordinary Python functions that take that state in and return a partial dict of updates, wire them together with `add_node`/`add_edge`, and `compile()` the whole thing into a runnable. There's no hidden orchestration — `set_entry_point` + edges *are* the control flow.

**Passing extra dependencies into nodes.** Node functions only receive `state` from the graph, so anything else a node needs (LLM clients, the retriever, the parent-abstract dict) lives in a `Dependencies` dataclass that is bound to each node with `functools.partial` at graph-build time, rather than threaded through the state dict. Because the clients are built once and injected, tests can pass fakes instead of real models.

**LangChain's composition model.** `prompt | llm` chains, and `llm.with_structured_output(SomePydanticModel)` for getting back typed objects (`ClaimsList`, `AuditResultList`) instead of parsing raw text — this is what makes `extract_claims_node` and `verify_claims` reliable enough to feed into the next step programmatically.

**Vector stores are swappable behind one interface.** Moving from `InMemoryVectorStore` to `Chroma` for persistence required zero changes to `draft_node` — both expose the same retriever interface, so the retrieval logic never needed to know which backend it was talking to.
