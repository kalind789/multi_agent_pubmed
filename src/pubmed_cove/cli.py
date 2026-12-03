import argparse

from .config import get_settings
from .graph import build_cove_draft
from .ingest import load_data_and_store

DEFAULT_QUESTION = "Does vitamin D supplementation reduce the risk of fractures?"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="pubmed-cove",
        description="Answer a medical question over PubMedQA with a Chain-of-Verification agent.",
    )
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="Question to answer.")
    args = parser.parse_args(argv)

    settings = get_settings()
    openai_api_key, hf_token = settings.require_keys()

    vector_store, parent_dict = load_data_and_store(hf_token=hf_token)
    app = build_cove_draft(
        vector_store=vector_store,
        openai_api_key=openai_api_key,
        parent_dict=parent_dict,
    )

    result = app.invoke({"question": args.question})

    print("Question:", args.question)
    print("\nDraft answer:\n", result["draft_answer"])
    print("\nFinal answer:\n", result["final_answer"])


if __name__ == "__main__":
    main()
