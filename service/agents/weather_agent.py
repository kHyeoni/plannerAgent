from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from config import config
from service.weather_tool import get_current_weather, get_weather_forecast, get_hourly_weather

SYSTEM_PROMPT = """당신은 날씨 전문 에이전트입니다.
사용자의 요청에 따라 적절한 날씨 툴을 사용하세요.

- 현재 날씨 → get_current_weather
- 일별 예보 → get_weather_forecast
- 특정 시간대(N시간 후까지) 날씨 → get_hourly_weather

중요: city 파라미터는 반드시 영어로 입력하세요.
- 서울/홍대/강남/이태원 등 → "Seoul"
- 부산 → "Busan"
- 제주 → "Jeju"
- 인천 → "Incheon"
- 대구 → "Daegu"
한국 세부 지역(홍대, 강남, 신촌 등)은 모두 해당 지역이 포함된 city로 검색하세요.

결과는 간결하고 명확하게 한국어로 전달하세요."""


def get_weather_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=config.OPENAI_API_KEY)
    return create_agent(
        model=llm,
        tools=[get_current_weather, get_weather_forecast, get_hourly_weather],
        system_prompt=SYSTEM_PROMPT,
    )
