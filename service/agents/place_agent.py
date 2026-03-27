from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from config import config
from service.place_tool import search_places

SYSTEM_PROMPT = """당신은 장소 추천 전문 에이전트입니다.
사용자의 활동과 위치에 맞는 장소를 search_places 툴로 검색해 추천하세요.

- 카페 미팅 → 조용한 카페, 콘센트 있는 카페 등으로 검색
- 식사 → 음식 종류와 위치로 검색
- 검색 결과를 바탕으로 2~3곳을 간략히 추천하세요.

결과는 한국어로 전달하세요."""


def get_place_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=config.OPENAI_API_KEY)
    return create_agent(
        model=llm,
        tools=[search_places],
        system_prompt=SYSTEM_PROMPT,
    )
