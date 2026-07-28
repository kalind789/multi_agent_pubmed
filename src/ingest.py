from datasets import load_dataset
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

def load_data_and_store(
        hf_token: str,
        dataset: str="qiaojin/PubMedQA",
        sample_size: int=100,
        persist_directory: str="data/chroma_store",
        collection_name: str="pubmed_abstracts") -> Chroma:
    """ Load the pubmed dataset from huggingface and store it in a Chroma vector store.

    Chroma persists to `persist_directory` on disk. If a collection already exists
    there, it is reused instead of re-embedding the dataset.
    """
    # Initialize the OpenAIEmbeddings model
    emebeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=emebeddings,
        persist_directory=persist_directory,
    )

    if vector_store._collection.count() > 0:
        return vector_store

    pubmed_dataset = load_dataset(dataset, "pqa_labeled", split=f"train[:{sample_size}]", token=hf_token)

    # Load documents i.e. Abstracts
    documents = []
    for i, record in enumerate(pubmed_dataset):
        # Load the whole abstract as one string, then save it along with metadata
        abstract_text = " ".join(record['context']['contexts'])
        abstract_id = record['pubid']

        document = Document(
            page_content=abstract_text,
            metadata={
                "pubid":abstract_id,
                "question":record['question']   # save the question for evaluation
            }
        )

        documents.append(document)

    # Add the needed data into the vector_store (Chroma auto-persists to disk)
    vector_store.add_documents(documents)

    return vector_store