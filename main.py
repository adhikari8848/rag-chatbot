from fastapi import FastAPI
from dotenv import load_dotenv
import gradio as gr

from api.routes import router as api_router
from frontend.chat_ui import create_chat_interface

# Load environment variables
load_dotenv()

# Initialize FastAPI application
app = FastAPI(
    title="Multi-Model & RAG Chatbot API with UI",
    description="A unified modular API for standard multi-model chat and RAG (PDF) based chat, alongside a unified Gradio web interface.",
    version="1.3.0"
)

# Include the REST API router
app.include_router(api_router)

# Mount Chat Interface Application at root
chat_interface = create_chat_interface()
app = gr.mount_gradio_app(app, chat_interface, path="/")

def main():
    import uvicorn
    # Entry point to run the app directly for testing
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)

if __name__ == "__main__":
    main()
