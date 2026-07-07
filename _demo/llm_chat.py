# Import necessary packages
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_xai import ChatXAI
import gradio as gr

# Load environment variables
load_dotenv()

# Function to initialize the selected model
def get_llm(model_provider, model_name):
    if model_provider == "Google":
        result = ChatGoogleGenerativeAI(model=model_name, temperature=0.5, max_tokens=2560)
        print(f"Using Google model: {model_name}")
        return result
    elif model_provider == "OpenAI":
        return ChatOpenAI(model=model_name, temperature=0.5, max_completion_tokens=256)
    elif model_provider == "Groq":
        return ChatGroq(model=model_name, temperature=0.5, max_tokens=256)
    elif model_provider == "xAI":
        return ChatXAI(model=model_name, temperature=0.5, max_tokens=256)
    else:
        raise ValueError("Unsupported provider")

# Function to generate a response from the model
def generate_response(provider, model_name, prompt_txt):
    try:
        if not prompt_txt.strip():
            return "Please enter a question."
        llm = get_llm(provider, model_name)
        generated_response = llm.invoke(prompt_txt)
        return generated_response.content
    except Exception as e:
        return f"Error: {str(e)}"

# Dropdown options
providers = {
    "Google": ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
    "OpenAI": ["gpt-4o-mini", "gpt-4o"],
    "Groq": ["llama-3.3-70b-versatile", "mixtral-8x7b-32768"],
    "xAI": ["grok-2-latest", "grok-beta"]
}

def update_models(provider):
    return gr.Dropdown(choices=providers[provider], value=providers[provider][0])

with gr.Blocks() as chat_application:
    gr.Markdown("# Multi-Model Chatbot")
    gr.Markdown("Ask any question and the chatbot will try to answer using the selected model from your `.env` configuration.")
    
    with gr.Row():
        provider_dropdown = gr.Dropdown(choices=list(providers.keys()), value="Google", label="Provider")
        model_dropdown = gr.Dropdown(choices=providers["Google"], value=providers["Google"][0], label="Model")
        
    provider_dropdown.change(fn=update_models, inputs=provider_dropdown, outputs=model_dropdown)
    
    input_text = gr.Textbox(label="Input", lines=2, placeholder="Type your question here...")
    output_text = gr.Textbox(label="Output")
    
    submit_btn = gr.Button("Submit")
    submit_btn.click(
        fn=generate_response, 
        inputs=[provider_dropdown, model_dropdown, input_text], 
        outputs=output_text
    )

# Launch the app
if __name__ == "__main__":
    chat_application.launch(server_name="127.0.0.1", server_port=7860)
