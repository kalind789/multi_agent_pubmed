from src.ingest import load_data_and_store
from src.graph import build_cove_draft
from src.tools import OPENAI_API_KEY, HF_TOKEN
from eval import eval_loop

if __name__ == "__main__":
    vector_store = load_data_and_store(hf_token=HF_TOKEN)

    app = build_cove_draft(vector_store=vector_store, openai_api_key=OPENAI_API_KEY)
    eval_results = eval_loop(app)
    print(eval_results)