import gradio as gr
from typing import Any, Callable, cast

from services.llm_service import get_llm
from services.rag_service import process_pdf_and_query

providers = {
    "Google": ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
    "OpenAI": ["gpt-4o-mini", "gpt-4o"],
    "Groq": ["llama-3.3-70b-versatile", "mixtral-8x7b-32768"],
    "xAI": ["grok-2-latest", "grok-beta"]
}

RagProcessor = Callable[[str, str, str, str], str]
process_pdf_and_query_typed = cast(RagProcessor, process_pdf_and_query)

def update_models(provider: str):
    return gr.Dropdown(choices=providers[provider], value=providers[provider][0])

def handle_query(provider: str, model_name: str, file: Any, prompt_txt: str):
    if not prompt_txt.strip():
        return "Please enter a question."
        
    try:
        if file is not None:
            # We have a file, perform RAG
            file_path = file if isinstance(file, str) else file.name
            return process_pdf_and_query_typed(file_path, prompt_txt, provider, model_name)
        else:
            # No file, perform standard LLM chat
            llm = get_llm(provider, model_name)
            generated_response = llm.invoke(prompt_txt)
            return generated_response.content
    except Exception as e:
        return f"Error: {str(e)}"

def create_chat_interface():
    with gr.Blocks(title="AI Assistant with RAG") as app:
        gr.Markdown("# AI Assistant with RAG")
        gr.Markdown("Select a provider and model. If you upload a PDF, the assistant will answer based on the document. Otherwise, it will function as a standard chat.")
        
        with gr.Row():
            provider_dropdown = gr.Dropdown(choices=list(providers.keys()), value="Google", label="Provider")
            model_dropdown = gr.Dropdown(choices=providers["Google"], value=providers["Google"][0], label="Model")
            
        provider_dropdown.change(fn=update_models, inputs=provider_dropdown, outputs=model_dropdown)
        
        file_upload = gr.File(label="Upload PDF File (Optional for RAG)", file_count="single", file_types=['.pdf'], type="filepath")
        
        input_text = gr.Textbox(label="Input Query", lines=2, placeholder="Type your question here...")
        output_text = gr.Textbox(label="Output")
        
        submit_btn = gr.Button("Submit")
        submit_btn.click(
            fn=handle_query, 
            inputs=[provider_dropdown, model_dropdown, file_upload, input_text], 
            outputs=output_text
        )
                
    return app
