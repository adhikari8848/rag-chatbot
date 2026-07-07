from pydantic import BaseModel

class ChatRequest(BaseModel):
    provider: str
    model_name: str
    prompt: str
