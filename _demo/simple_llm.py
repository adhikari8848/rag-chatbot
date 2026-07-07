# Import the necessary packages
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env file
load_dotenv()

# Specify the model settings
model_id = 'gemini-2.5-flash' # Specify Gemini model

# Wrap up the model into ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(
    model=model_id,
    temperature=0.5,
    max_tokens=256,
)

# Get the query from the user input
query = input("Please enter your query: ")

# Print the generated response
print(llm.invoke(query).content)
