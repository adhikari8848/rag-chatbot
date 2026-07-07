# Multi-Model & RAG Chatbot API

This project provides a unified, modular FastAPI backend that exposes two main capabilities:
1. **Multi-Model Chat**: A standard endpoint to interact with multiple Large Language Models (LLMs) across different providers (Google, OpenAI, Groq, xAI).
2. **RAG Chat (PDF)**: A Retrieval-Augmented Generation (RAG) endpoint that allows you to upload a PDF document and ask questions about its content.

## 📂 Project Structure

```text
module-2-gradio/
├── main.py              # Entry point for the FastAPI server
├── frontend/            # Gradio Web Interfaces
│   ├── __init__.py
│   └── chat_ui.py       # Unified UI integrating Standard & RAG Chat
├── api/
│   ├── __init__.py
│   └── routes.py        # Defines the `/chat` and `/rag_chat` API endpoints
├── services/
│   ├── __init__.py
│   ├── llm_service.py   # Business logic for initializing standard LLMs
│   └── rag_service.py   # Business logic for loading PDFs, embeddings, Chroma DB, and QA Chains
├── schemas/
│   ├── __init__.py
│   └── chat.py          # Pydantic models for request validation
├── .env                 # Environment variables containing your API keys
├── requirements.txt     # Python dependencies
└── README.md            # This documentation file
```

## 🛠️ Prerequisites & Setup

1. **Environment Variables (`.env`)**
   Ensure you have a `.env` file in the root directory containing the necessary API keys for the providers you intend to use. For example:
   ```env
   GOOGLE_API_KEY=your_google_api_key
   OPENAI_API_KEY=your_openai_api_key
   GROQ_API_KEY=your_groq_api_key
   XAI_API_KEY=your_xai_api_key
   ```

2. **Install Dependencies (Using `uv`)**
   This project uses `uv` for lightning-fast package management. Install the required Python packages by syncing the environment:
   ```bash
   uv sync
   ```
   *If you need to update the dependencies, you can compile them from `pyproject.toml`:*
   ```bash
   uv pip compile pyproject.toml -o requirements.txt
   ```

## 🚀 Running the Application

You can start the FastAPI server locally using `uv run`:

```bash
uv run uvicorn main:app --reload
```
*Alternatively, you can simply run `uv run python main.py`.*

The server will start on `http://127.0.0.1:8000`.

## 📖 How to Use

### Gradio Web Interfaces (UI)
If you prefer a visual interface, we have mounted a unified Gradio web application directly onto the FastAPI server! This single cohesive interface allows you to chat using any model, and optionally upload a PDF to seamlessly perform Retrieval-Augmented Generation (RAG).
Once the server is running, you can access the UI at the root URL:
👉 **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)**

### API Documentation (Swagger UI)

FastAPI provides an automatic, interactive API documentation interface (Swagger UI) for programmatic access. 
Once the server is running, navigate to:

👉 **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**

From there, you can easily test both endpoints directly from your browser.

### Endpoints Overview

#### 1. Standard Chat: `POST /chat`
Sends a prompt to a specified LLM provider.
- **Content-Type:** `application/json`
- **Request Body Example:**
  ```json
  {
    "provider": "Google",
    "model_name": "gemini-2.5-flash",
    "prompt": "What is the capital of France?"
  }
  ```

#### 2. RAG Chat: `POST /rag_chat`
Uploads a PDF and asks a question based on its contents using your dynamically selected LLM.
- **Content-Type:** `multipart/form-data`
- **Form Data Fields:**
  - `provider` (text): The LLM provider (e.g., "Google")
  - `model_name` (text): The LLM model name (e.g., "gemini-2.5-flash")
  - `query` (text): Your question (e.g., "What is the main topic of this document?").
  - `file` (file): The `.pdf` file you are uploading.
