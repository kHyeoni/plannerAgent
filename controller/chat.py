import uuid
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from service.chat_agent import process_chat

router = APIRouter(prefix="/chat", tags=["chat"])

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None

class ChatResponse(BaseModel):
    response: str
    session_id: str


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """개인 비서 AI Agent와 대화합니다.

    - **message**: 사용자 메시지 (예: "오늘 1시에 서울역 갈거야")
    - **session_id**: 대화 세션 ID (생략 시 자동 생성, 연속 대화 시 동일 ID 사용)
    """
    session_id = request.session_id or str(uuid.uuid4())
    try:
        response = await process_chat(session_id, request.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return ChatResponse(response=response, session_id=session_id)
