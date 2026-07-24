from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from .state import AgentState
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel
from typing import List
from pydantic import Field

def draft_node(
        state: AgentState, 
        vector_store: InMemoryVectorStore,
        openai_api_key: str
        ):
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

class ClaimsList(BaseModel):
    claims: List[str] = Field(
        description="A list of factual claims made in the agent's draft."
    )

def extract_claims_node(
        state: AgentState, 
        openai_api_key: str):
    """ From the agent's draft we will make claims """
    draft_answer = state['draft_answer']

    system_prompt = f""" 
                        You are a helpful AI assistant that is responsible for extracting claims made in a body of text. 
                        Your job is to take a text input, find claims that the text is making, and separate them into a list of self-contained claims.

                        Here is the draft: \n\n {draft_answer}
                    """
    
    llm = ChatOpenAI(api_key=openai_api_key, model='gpt-4o', temperature=0)
    claims = llm.with_structured_output(ClaimsList)

    prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
            ]
    ) 
    
    chain = prompt | claims
    response = chain.invoke({
        "draft_answer": draft_answer
    })

    return {
        "claims": response.claims
    }