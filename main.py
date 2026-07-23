from src.ingest import load_data_and_store
from src.state import AgentState
from src.nodes import draft_node, extract_claims_node
from src.tools import OPENAI_API_KEY, HF_TOKEN

if __name__ == "__main__":
    vector_store = load_data_and_store(hf_token=HF_TOKEN)
    state = AgentState(openai_api_key=OPENAI_API_KEY)
    state['question'] = "Does the mitochondria cause cell death?"
    draft = draft_node(state=state, vector_store=vector_store, openai_api_key=OPENAI_API_KEY)
    # print(draft['context_docs'][0])
    print('\n' + draft['draft_answer'])
    state['draft_answer'] = draft['draft_answer']

    claims = extract_claims_node(state=state, openai_api_key=OPENAI_API_KEY)
    print('\n' + claims['claims'])