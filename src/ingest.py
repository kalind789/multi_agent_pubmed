from datasets import load_dataset
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

def load_data_and_store(
        hf_token: str,
        dataset: str="qiaojin/PubMedQA", 
        sample_size: int=100) -> InMemoryVectorStore:
    """ Load the pubmed dataset from huggingface and store it in a vector store """
    pubmed_dataset = load_dataset(dataset, "pqa_labeled", split=f"train[:{sample_size}]", token=hf_token)
    print(pubmed_dataset)

    record = pubmed_dataset[0]
    # print(record['context']['contexts'][0])

    # Initialize the OpenAIEmbeddings model
    emebeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Init the vectorstore with OpenAIEmbeddings
    vector_store = InMemoryVectorStore(emebeddings)

    # Load documents i.e. Abstracts
    documents = []
    for i, record in enumerate(pubmed_dataset):
        if (i+1)%25 == 0:
            print(f"Working on abstract {i+1}/{len(pubmed_dataset)}")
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

    # Add the needed data into the vector_store
    vector_store.add_documents(documents)
    print(f"Successfully loaded {len(documents)} into the vectorstore.")

    return vector_store

if __name__ == "__main__":
    store = load_data_and_store()

    results = store.similarity_search("mitochondria cell death", k=1)
    print(results[0].metadata['pubid'])
    print(results[0].page_content[:100])