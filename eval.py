# --- Quick fix for ragas top-level import bug ---
import sys, types
dummy_vertex = types.ModuleType("langchain_community.chat_models.vertexai")
dummy_vertex.ChatVertexAI = type("ChatVertexAI", (object,), {})
sys.modules["langchain_community.chat_models.vertexai"] = dummy_vertex
# ------------------------------------------------

from datasets import load_dataset
from src.tools import HF_TOKEN
from ragas import EvaluationDataset, evaluate
from ragas.metrics import LLMContextRecall, Faithfulness, FactualCorrectness
from tqdm import tqdm

def eval_loop(graph, num_samples: int = 100, max_concurrency: int = 10):
    dataset = load_dataset(
        "qiaojin/PubMedQA",
        "pqa_labeled",
        split=f"train[:{num_samples}]",
        token=HF_TOKEN
    )

    questions = [item["question"] for item in dataset]
    # In PubMedQA, 'long_answer' is the ground truth paragraph summary
    ground_truths = [
        " ".join(item["long_answer"]) if isinstance(item["long_answer"], list) else item["long_answer"]
        for item in dataset
    ]

    # Run questions concurrently instead of one graph.invoke() at a time
    inputs = [{"question": q} for q in questions]
    states = [None] * len(inputs)
    for i, state in tqdm(
        graph.batch_as_completed(inputs, config={"max_concurrency": max_concurrency}),
        total=len(inputs),
        desc="Generating answers",
    ):
        states[i] = state

    eval_records = []
    for question, ground_truth, state in zip(questions, ground_truths, states):
        bot_answer = state.get("final_answer") or state.get("draft_answer")
        retrieved_texts = [doc.page_content for doc in state.get("context_docs", [])]

        eval_records.append({
            "user_input": question,
            "response": bot_answer,
            "retrieved_contexts": retrieved_texts,
            "reference": ground_truth,
        })

    eval_dataset = EvaluationDataset.from_list(eval_records)
    results = evaluate(dataset=eval_dataset, metrics=[LLMContextRecall(), Faithfulness(), FactualCorrectness()])

    print(results)
    return results
