from langchain.openai import ChatOpenAI
from langchain.core import ChatPromptTemplate
from state import AgentState
from langchain.core import InMemoryVectorStore
from tools import openai_api_key


def draft_node(state: AgentState, vector_store: InMemoryVectorStore):
    """ Based on the user's quesiton, have an agent draft an answer """

    # extract the user's question
    question = state['question']
    
    # Get the correspoinding documents from the vector_store
    result = vector_store.similarity_search(question, k=3)

    # format the context in a way that the agent can undestand easily
    formatted_context = ""
    for doc in result:
        id = doc.metadata['pubid']
        content = doc.page_content
        formatted_context += f"[PMID: {id}]\n{content}\n\n"

    system_message = f""" 
                        You are a helpful AI bot that specializes in medical NLP. You are responsible for generating an answer for the user's question based on context provided via
                        the source data. When you draft your answer be sure to state your answer clearly and concisely. Additionally, your answers should be grounded in the context provided
                        to you and NOT outside sources.

                        Here is the context provided: \n\n {formatted_context}
                    """
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("human", "{question}"),
        ]
    ) 

    llm = ChatOpenAI(api_key=openai_api_key, model="gpt-4o-mini", temperature=0)
    chain = prompt | llm
    response = chain.invoke({
        "context": formatted_context,
        "question": question
    })

    return {
        "context_docs": result,
        "draft_answer": response.content
    }