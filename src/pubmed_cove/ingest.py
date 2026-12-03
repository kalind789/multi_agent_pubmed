import json
import os

from datasets import load_dataset
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from .config import get_settings


def load_data_and_store(
    hf_token: str,
    dataset: str | None = None,
    sample_size: int | None = None,
    persist_directory: str | None = None,
    collection_name: str | None = None,
):
    """Load the pubmed dataset from huggingface and store it in a Chroma vector store.

    Child-parent chunking: each abstract section (child) is embedded in Chroma with the
    abstract's `pubid` in its metadata; the full abstract (parent) is kept in `parent_dict`
    keyed by str(pubid).

    Chroma persists to `persist_directory`. The collection name and parent file include
    `sample_size`, so changing it builds a fresh index instead of reusing a stale one. On a
    warm cache neither the dataset download nor re-embedding happens.

    Returns (vector_store, parent_dict).
    """
    settings = get_settings()
    dataset = dataset or settings.dataset
    sample_size = sample_size if sample_size is not None else settings.sample_size
    persist_directory = persist_directory or settings.persist_directory
    collection_name = collection_name or settings.collection_name
    embeddings = OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)  # type: ignore[arg-type]

    # sample_size is part of the cache key
    collection_name = f"{collection_name}_{sample_size}"
    os.makedirs(persist_directory, exist_ok=True)
    parent_path = os.path.join(persist_directory, f"parent_dict_{sample_size}.json")

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )

    # Warm cache: return before touching the dataset
    if vector_store._collection.count() > 0 and os.path.exists(parent_path):
        with open(parent_path) as f:
            return vector_store, json.load(f)

    pubmed_dataset = load_dataset(
        dataset, settings.dataset_config, split=f"train[:{sample_size}]", token=hf_token
    )

    parent_dict = {}
    documents = []
    for record in pubmed_dataset:
        abstract_id = record["pubid"]
        parent_dict[str(abstract_id)] = {"content": " ".join(record["context"]["contexts"])}

        for context, label in zip(
            record["context"]["contexts"], record["context"]["labels"], strict=False
        ):
            documents.append(
                Document(
                    page_content=context,
                    metadata={"pubid": abstract_id, "label": label},
                )
            )

    # Only embed if the collection is empty (parent file may have been missing)
    if vector_store._collection.count() == 0:
        vector_store.add_documents(documents)

    with open(parent_path, "w") as f:
        json.dump(parent_dict, f)
    return vector_store, parent_dict
