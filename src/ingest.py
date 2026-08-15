from datasets import load_dataset
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

def load_data_and_store(
        hf_token: str,
        dataset: str="qiaojin/PubMedQA",
        sample_size: int=100,
        persist_directory: str="data/chroma_store",
        collection_name: str="pubmed_abstracts"):
    """ Load the pubmed dataset from huggingface and store it in a Chroma vector store.

    Chroma persists to `persist_directory` on disk. If a collection already exists
    there, it is reused instead of re-embedding the dataset.
    """
    # Initialize the OpenAIEmbeddings model
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )

    parent_dict = {}
    pubmed_dataset = load_dataset(dataset, "pqa_labeled", split=f"train[:{sample_size}]", token=hf_token)

    for i, record in enumerate(pubmed_dataset):
        pubid = record['pubid']
        parent_dict[pubid] = {"content": " ".join(record['context']['contexts'])}

    if vector_store._collection.count() > 0:
        return vector_store, parent_dict


    # Load documents i.e. Abstracts
    documents = []
    for i, record in enumerate(pubmed_dataset):
        # Load the whole abstract as one string, then save it along with metadata
        abstract_id = record['pubid']

        for context, label in zip(record['context']['contexts'], record['context']['labels']):
            document = Document(
                page_content=context,
                metadata={
                    "pubid":abstract_id,
                    "label": label,
                }
            )
            documents.append(document)

    # Add the needed data into the vector_store (Chroma auto-persists to disk)
    vector_store.add_documents(documents)
    return vector_store, parent_dict