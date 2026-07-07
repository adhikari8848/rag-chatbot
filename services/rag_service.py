from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from services.llm_service import get_llm

def process_pdf_and_query(file_path: str, query: str, provider: str, model_name: str):
    """Loads a PDF, splits text, creates a vector DB, and retrieves an answer using the dynamically selected LLM."""
    # 1. Load Document
    loader = PyPDFLoader(file_path)
    loaded_document = loader.load()

    # 2. Split Text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50,
        length_function=len,
    )
    chunks = text_splitter.split_documents(loaded_document)

    # 3. Embeddings & Vector Store
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectordb = Chroma.from_documents(chunks, embedding_model)
    retriever = vectordb.as_retriever()

    # 4. Initialize LLM for RAG dynamically based on user selection
    llm = get_llm(provider, model_name)

    # 5. Create and execute QA Chain
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
    )
    response = qa.invoke(query)
    return response["result"]
