from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from .state import AgentState
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel
from typing import List
from pydantic import Field
from .state import AgentState

def reformat_context(context_docs):
    formatted_context = ""
    for doc in context_docs:
        pmid = doc.metadata.get("pubid")
        formatted_context += f"[PMID: {pmid}] \n{doc.page_content}\n\n"

    return formatted_context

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
    formatted_context = reformat_context(result)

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
    claims: List[str]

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

class SingleClaimAudit(BaseModel):
    claim: str
    is_supported: bool
    explanation: str

class AuditResultList(BaseModel):
    audits: List[SingleClaimAudit]

def verify_claims(state: AgentState, openai_api_key):
    claims = state["claims"]
    context_docs = state["context_docs"]
    formatted_context = reformat_context(context_docs)

    system_prompt = (
    "You are a strict medical fact-checker.\n"
    "Compare each claim in the provided list against the source context below.\n"
    "For EVERY claim, determine if it is explicitly supported by the context.\n\n"
    "Source Context:\n{context}\n\n"
    "Claims to Audit:\n{claims}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt)
    ])

    llm = ChatOpenAI(api_key=openai_api_key, model="gpt-4o-mini", temperature=0)

    structured_llm = llm.with_structured_output(AuditResultList)

    chain = prompt | structured_llm

    response = chain.invoke({
    "context": formatted_context,
    "claims": state['claims']
    })

    # Make each audited claim into a dict
    audit_dicts = [audit.model_dump() for audit in response.audits]

    return {
        "verified_claims": audit_dicts
    }

def revise_node(state, openai_api_key):
    question = state['question']
    draft_answer = state['draft_answer']
    context = state['context_docs']
    verified_claims = state['verified_claims']

    # Check if there any any claims that failed
    has_failed_claims = any(not audit['is_supported'] for audit in verified_claims)

    # Reformat the context into one string
    formatted_context = reformat_context(context)

    # If all claims have passed, we can safely return the draft_answer
    if not has_failed_claims:
        return {
            "final_answer": draft_answer
        }

    system_prompt = """
        You are a strict medical editor that does not allow any errors or misinformation.
        You are given a draft answer to a question by a fellow agent.
        You are also given the claims that the agent made within that draft which have been checked to either be true or false.
        Your task is to:
        1. Review the draft answers that are true from the audit.
        2. Make changes to or remove any of the claims that are not True.
        3. Ensure the response is clear, concise, and fully grounded.
        4. Include the pub-med ID citations for each claim/assertion. 

        "Source Context": \n{context}\n\n
        "Draft": \n{draft}\n\n
        "Audits": \n{audits}\n
        """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}"),
    ])

    llm = ChatOpenAI(api_key=openai_api_key, model="gpt-4o-mini", temperature=0)
    chain = prompt | llm

    response = chain.invoke({
        "context": formatted_context,
        "draft": draft_answer,
        "audits": verified_claims,
        "question": question
    })

    return{
        "final_answer": response.content
    }