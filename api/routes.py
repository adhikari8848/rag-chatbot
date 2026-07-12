import os
import shutil
from tempfile import NamedTemporaryFile
from fastapi import APIRouter, File, UploadFile, Form, HTTPException

from schemas.chat import ChatRequest, IcebreakerRequest
from services.llm_service import get_llm
from services.rag_service import process_pdf_and_query
from services.linkedin_service import extract_linkedin_profile
from services.icebreaker_service import process_icebreaker_query

router = APIRouter()

@router.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Standard chat endpoint allowing model selection across different providers.
    """
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
        
    try:
        llm = get_llm(request.provider, request.model_name)
        generated_response = llm.invoke(request.prompt)
        return {"response": generated_response.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/rag_chat")
async def rag_chat_endpoint(
    provider: str = Form(...),
    model_name: str = Form(...),
    query: str = Form(...),
    file: UploadFile = File(...)
):
    """
    RAG chat endpoint. Upload a PDF file, provide a query, and specify the LLM to get an answer.
    """
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        
    temp_file_path = ""
    try:
        # Save uploaded file to a temporary location
        with NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_file_path = temp_file.name

        # Process the PDF and get the answer
        result = process_pdf_and_query(temp_file_path, query, provider, model_name)
        return {"response": result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up temporary file so we don't clutter the disk
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@router.post("/icebreaker_chat")
async def icebreaker_chat_endpoint(request: IcebreakerRequest):
    """
    RAG chat endpoint for LinkedIn profile. Provide a URL (or empty for mock) and a query.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
        
    try:
        mock = not bool(request.url.strip())
        profile_data = extract_linkedin_profile(request.url, mock=mock)
        result = process_icebreaker_query(profile_data, request.query, request.provider, request.model_name)
        return {"response": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

