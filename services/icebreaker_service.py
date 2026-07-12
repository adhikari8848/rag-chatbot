import json
import logging
from typing import Dict, Any, List

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import PromptTemplate
from llama_index.embeddings.langchain import LangchainEmbedding
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from llama_index.llms.langchain import LangChainLLM

from services.llm_service import get_llm

logger = logging.getLogger(__name__)

CHUNK_SIZE = 500
SIMILARITY_TOP_K = 5

USER_QUESTION_TEMPLATE = """
You are an AI assistant that provides detailed answers to questions based on the provided context.

Context information is below:

{context_str}

Question: {query_str}

Answer in full details, using only the information provided in the context. If the answer is not available in the context, say "I don't know. The information is not available on the LinkedIn page."
"""

def split_profile_data(profile_data: Dict[str, Any]) -> List:
    profile_json = json.dumps(profile_data)
    document = Document(text=profile_json)
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE)
    nodes = splitter.get_nodes_from_documents([document])
    return nodes

def get_icebreaker_index(profile_data: Dict[str, Any]) -> VectorStoreIndex:
    nodes = split_profile_data(profile_data)
    
    # Use LangChain's Google GenAI Embeddings wrapped for LlamaIndex
    lc_embed_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    embed_model = LangchainEmbedding(lc_embed_model)
    
    index = VectorStoreIndex(nodes=nodes, embed_model=embed_model)
    return index

def process_icebreaker_query(profile_data: Dict[str, Any], query: str, provider: str, model_name: str) -> str:
    """Answers a question about the LinkedIn profile."""
    try:
        index = get_icebreaker_index(profile_data)
        
        # Get the LangChain LLM and wrap it for LlamaIndex
        lc_llm = get_llm(provider, model_name)
        llm = LangChainLLM(llm=lc_llm)
        
        question_prompt = PromptTemplate(template=USER_QUESTION_TEMPLATE)
        
        query_engine = index.as_query_engine(
            similarity_top_k=SIMILARITY_TOP_K,
            llm=llm,
            text_qa_template=question_prompt
        )
        
        response = query_engine.query(query)
        return str(response)
    except Exception as e:
        logger.error(f"Error in process_icebreaker_query: {e}")
        raise
