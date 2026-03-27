from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from config import config

SYSTEM_PROMPT = """
날씨, 일정, 활동 등을 참고해 도움이 될 만한 준비물이나 팁을 제안하세요.
필요하다면 중요한 요소를 스스로 판단해 포함하세요.

한국어로 자연스럽게 답변하세요.
필요하면 간결하게 정리해도 좋습니다."""


def get_advice_llm():
    return ChatOpenAI(
        model="gpt-4o-mini", 
        api_key=config.OPENAI_API_KEY
    )
