from typing import TypedDict, Annotated
from langchain_core.messages import AnyMessage
from pydantic import BaseModel
from operator import add
class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add]


# 2. FastAPI HTTP request & response schemas
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str