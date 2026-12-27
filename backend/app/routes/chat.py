from fastapi import APIRouter
from langchain_core.messages import HumanMessage
from ..schemas.chat_schema import ChatRequest, ChatResponse
from ..services.llm_service import invoke_chain
from ..services.retriever import get_retriever


router=APIRouter(
    prefix='/chat',
    tags=['Chat']
)


@router.post("/ask", response_model=ChatResponse)
def ask_question(request: ChatRequest):
    retriever = get_retriever()

    response = invoke_chain(retriever).invoke(request.message)

    return ChatResponse(reply=response)
