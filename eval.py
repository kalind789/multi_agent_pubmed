# test_eval.py
from datasets import load_dataset
from src.tools import HF_TOKEN
from src.graph import build_cove_draft
import pandas as pd
from ragas import EvaluationDataset, evaluate
from ragas.metrics import LLMContextRecall, Faithfulness, FactualCorrectness

def eval_loop(graph):
    # 1. Load just 3 samples from the dataset
    dataset = load_dataset(
        "qiaojin/PubMedQA", 
        "pqa_labeled", 
        split="train[:3]", 
        token=HF_TOKEN
    )

    questions = []
    responses = []
    contexts = []
    ground_truths = []

    # 2. Inspect what each item actually contains
    for i, item in enumerate(dataset, 1):
        print(f"\n--- SAMPLE {i} ---")
        print("QUESTION:", item["question"])
        
        # In PubMedQA, 'long_answer' is the ground truth paragraph summary
        q = item['question']
        ground_truth = " ".join(item["long_answer"]) if isinstance(item["long_answer"], list) else item["long_answer"]
        print("GROUND TRUTH ANSWER:", ground_truth[:150] + "...")

        state = graph.invoke({"question": q})
        bot_answer = state.get('final_answer') or state.get('draft_answer')
        retrieved_texts = [doc.page_content for doc in state.get("context_docs", [])]
        print("CHATBOT ANSWER:", bot_answer)

        questions.append(q)
        ground_truths.append(ground_truth)
        responses.append(bot_answer)
        contexts.append(retrieved_texts)

    # Make into a dict for ragas
    eval_dict = {
        'user_input': questions,
        'response': responses,
        'retrieved_contexts': contexts,
        'reference': ground_truths
    }

    eval_dataset = EvaluationDataset.from_dict(eval_dict)
    results = evaluate(dataset=eval_dataset, metrics=[LLMContextRecall(), Faithfulness(), FactualCorrectness()])

    return results
