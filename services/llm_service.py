import logging
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_xai import ChatXAI

logger = logging.getLogger(__name__)

def get_llm(model_provider: str, model_name: str):
    """Initializes the LLM based on the selected provider and model."""
    try:
        if model_provider == "Google":
            return ChatGoogleGenerativeAI(model=model_name, temperature=0.5, max_tokens=2560)
        elif model_provider == "OpenAI":
            return ChatOpenAI(model=model_name, temperature=0.5, max_completion_tokens=256)
        elif model_provider == "Groq":
            return ChatGroq(model=model_name, temperature=0.5, max_tokens=256)
        elif model_provider == "xAI":
            return ChatXAI(model=model_name, temperature=0.5, max_tokens=256)
        else:
            raise ValueError("Unsupported provider")
    finally:
        logger.info(f"Created LLM model: {model_name} from provider: {model_provider}")
