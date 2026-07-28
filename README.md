# PubMed AI — A Chain-of-Verification QA Agent

**TL;DR:** Learned LangGraph (StateGraph, nodes, compiled graphs) and LangChain (prompt chains, structured output, vector stores) by building a Chain-of-Verification QA agent over PubMedQA. Sped up answer generation from **37 minutes to ~1m35s for 100 questions** by swapping a sequential loop for concurrent `graph.batch_as_completed()`. Evaluated the result with ragas — faithfulness came out high (0.88), meaning the agent mostly isn't hallucinating relative to what it retrieves, but context recall and factual correctness are lower, pointing at retrieval as the next thing to improve.

Building on my RAG experience, this project consists of a retrieval-augmented question-answering agent over the [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) dataset. Instead of answering in one shot, the agent drafts an answer, extracts the individual factual claims it made, checks each claim against the retrieved source abstracts, and revises the answer if anything doesn't hold up. This is the **Chain-of-Verification (CoVE)** pattern.

## Architecture

```
question
   │
   ▼
┌─────────┐    ┌────────────────┐    ┌───────────────┐    ┌───────────────┐
│  draft  │───▶│ extract_claims │───▶│ verify_claims  │───▶│ revise_answer │───▶ final_answer
└─────────┘    └────────────────┘    └───────────────┘    └───────────────┘
     │                                        ▲
     └── retrieves top-k abstracts from ──────┘
              a Chroma vector store
```

- **`src/ingest.py`** — loads PubMedQA abstracts from Hugging Face, embeds them with `OpenAIEmbeddings`, and stores them in a **Chroma** vector store persisted to `data/chroma_store`. On later runs it detects the existing collection and skips re-embedding entirely.
- **`src/graph.py`** — wires the four nodes into a `langgraph.StateGraph` and compiles it into a runnable agent.
- **`src/nodes.py`** — the actual logic for each step (draft, extract claims, verify claims, revise).
- **`src/state.py`** — the `AgentState` TypedDict that flows through the graph (question, retrieved docs, draft, claims, verified claims, final answer).
- **`eval.py`** — runs the agent over N PubMedQA questions and scores it with [ragas](https://github.com/explodinggradients/ragas).

## The CoVE pattern, node by node

1. **`draft_node`** — retrieves the top-3 most relevant abstracts for the question and asks an LLM to draft an answer grounded in them.
2. **`extract_claims_node`** — asks a second LLM call to break that draft into a list of discrete, self-contained factual claims.
3. **`verify_claims`** — checks *each* claim against the retrieved abstracts and labels it supported or unsupported, with an explanation.
4. **`revise_node`** — if every claim passed, the draft ships as-is. If any claim failed, an editor pass rewrites the answer, drops the unsupported claims, and adds PMID citations.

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

**Passing extra dependencies into nodes.** Node functions only receive `state` from the graph, so anything else a node needs (the vector store, the API key) gets bound in with a `lambda: draft_node(state=state, vector_store=vector_store, ...)` at graph-build time, rather than threaded through the state dict.

**LangChain's composition model.** `prompt | llm` chains, and `llm.with_structured_output(SomePydanticModel)` for getting back typed objects (`ClaimsList`, `AuditResultList`) instead of parsing raw text — this is what makes `extract_claims_node` and `verify_claims` reliable enough to feed into the next step programmatically.

**Vector stores are swappable behind one interface.** Moving from `InMemoryVectorStore` to `Chroma` for persistence required zero changes to `draft_node` — both expose the same `similarity_search()` method, so the retrieval logic never needed to know which backend it was talking to.

**Concurrency is a tool for I/O-bound work, not just CPU work.** The instinct to reach for threads was initially unclear given Python's GIL, but LLM calls spend almost all their time waiting on network responses — so a thread pool (`batch_as_completed`) genuinely overlaps that waiting time instead of fighting the GIL, which is why the generation phase dropped from 37 minutes to under 2.

**Evaluation is its own system with its own failure modes.** `ragas.evaluate()` isn't a free correctness check — it's dozens to hundreds of additional LLM calls with their own concurrency limits, retries, and rate-limit timeouts, which is why it can take longer than generating the answers it's scoring in the first place.
