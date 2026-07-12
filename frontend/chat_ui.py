import gradio as gr
from typing import Any

from services.llm_service import get_llm
from services.rag_service import process_pdf_and_query
from services.linkedin_service import extract_linkedin_profile
from services.icebreaker_service import process_icebreaker_query

providers = {
    "Google": ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
    "OpenAI": ["gpt-4o-mini", "gpt-4o"],
    "Groq": ["llama-3.3-70b-versatile", "mixtral-8x7b-32768"],
    "xAI": ["grok-2-latest", "grok-beta"]
}

def update_models(provider: str):
    return gr.Dropdown(choices=providers[provider], value=providers[provider][0])

def handle_query(provider: str, model_name: str, file: Any, prompt_txt: str):
    if not prompt_txt.strip():
        return "Please enter a question."
        
    try:
        if file is not None:
            # We have a file, perform RAG
            file_path = file if isinstance(file, str) else file.name
            return process_pdf_and_query(file_path, prompt_txt, provider, model_name)
        else:
            # No file, perform standard LLM chat
            llm = get_llm(provider, model_name)
            generated_response = llm.invoke(prompt_txt)
            return generated_response.content
    except Exception as e:
        return f"Error: {str(e)}"

def handle_icebreaker_query(provider: str, model_name: str, url: str, prompt_txt: str):
    if not prompt_txt.strip():
        return "Please enter a question."
        
    try:
        mock = not bool(url.strip())
        profile_data = extract_linkedin_profile(url, mock=mock)
        return process_icebreaker_query(profile_data, prompt_txt, provider, model_name)
    except Exception as e:
        return f"Error: {str(e)}"

def create_chat_interface():
    with gr.Blocks(title="AI Assistant with RAG") as app:
        gr.Markdown("# AI Assistant with RAG")
        gr.Markdown("Select a provider and model, then choose your interaction mode.")
        
        with gr.Row():
            provider_dropdown = gr.Dropdown(choices=list(providers.keys()), value="Google", label="Provider")
            model_dropdown = gr.Dropdown(choices=providers["Google"], value=providers["Google"][0], label="Model")
            
        provider_dropdown.change(fn=update_models, inputs=provider_dropdown, outputs=model_dropdown)
        
        with gr.Tabs():
            with gr.TabItem("Standard & PDF RAG"):
                file_upload = gr.File(label="Upload PDF File (Optional for RAG)", file_count="single", file_types=['.pdf'], type="filepath")
                input_text = gr.Textbox(label="Input Query", lines=2, placeholder="Type your question here...")
                output_text = gr.Textbox(label="Output")
                submit_btn = gr.Button("Submit")
                
                submit_btn.click(
                    fn=handle_query, 
                    inputs=[provider_dropdown, model_dropdown, file_upload, input_text], 
                    outputs=output_text
                )
                
            with gr.TabItem("Icebreaker (LinkedIn RAG)"):
                gr.Markdown("Analyze a LinkedIn profile. Leave the URL blank to use mock data.")
                url_input = gr.Textbox(label="LinkedIn URL (leave empty for mock)", placeholder="https://www.linkedin.com/in/...")
                ice_input_text = gr.Textbox(label="Input Query", lines=2, placeholder="e.g. What is this person's current role?")
                ice_output_text = gr.Textbox(label="Output")
                ice_submit_btn = gr.Button("Submit")
                
                ice_submit_btn.click(
                    fn=handle_icebreaker_query,
                    inputs=[provider_dropdown, model_dropdown, url_input, ice_input_text],
                    outputs=ice_output_text
                )
                
    return app
