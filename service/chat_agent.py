from langchain_openai import ChatOpenAI
from typing import Annotated, Literal
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from config import config
from service.agents.weather_agent import get_weather_agent
from service.agents.place_agent import get_place_agent
from service.agents.advice_agent import get_advice_llm
from datetime import date, datetime


# 일정 항목 구조
class ScheduleItem(BaseModel):
    date: str = Field(default="", description="일정 날짜 (YYYY-MM-DD 형식, 오늘이면 오늘 날짜)")
    time: str = Field(default="", description="일정 시간 범위 (HH:MM~HH:MM 또는 HH:MM)")
    location: str = Field(default="", description="장소")
    purpose: str = Field(default="", description="목적 또는 용무")
    companions: str = Field(default="", description="동반자 (없으면 빈 문자열)")

class ScheduleList(BaseModel):
    items: list[ScheduleItem] = Field(default_factory=list, description="오늘의 일정 목록 (시간순)")


# state
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    plan: str           # 사용자가 말한 오늘의 예정
    schedule_summary: list[dict]  # summary_node가 정리한 누적 일정 (ScheduleItem 직렬화)
    weather_confirmed: str          # 과거 일정의 확정 날씨 (한번 저장 후 불변)
    weather_confirmed_for: list[dict]  # 확정 날씨 조회가 완료된 과거 일정 항목
    weather_forecast: str           # 이번 대화 턴의 예보 날씨 (매 턴 리셋 후 재조회)
    weather_queried_for: list[dict] # 이번 그래프 실행 내 조회 완료된 항목 (이중 조회 방지)
    place_result: str
    place_queried_for: list[dict]   # 장소를 조회할 당시의 schedule_summary 스냅샷
    next: str           # supervisor가 결정한 다음 노드

# prompt
SUMMARY_PROMPT = """당신은 대화 내역에서 사용자가 언급한 오늘의 일정을 정리하고 확정하는 역할입니다.
오늘 날짜: {today}

## 기존에 정리된 일정
{existing_schedule}

## 지시사항
1. 대화 내역 전체에서 일정 관련 정보(시간, 장소, 목적, 소요시간, 동반자 등)를 추출하세요.
2. 새로운 정보가 기존 일정을 보완하면 (예: "2시간 동안 있을거야" → 종료 시간 추가) 해당 항목을 업데이트하세요.
3. 시간 범위를 알 수 있으면 time 필드에 "HH:MM~HH:MM" 형식으로 표기하세요.
4. 대화에서 확정된 정보만 포함하고, 미정 사항은 빈 문자열로 두세요.
5. 일정 정보가 전혀 없으면 items를 빈 배열로 반환하세요.
6. items는 반드시 date → time 기준으로 오름차순 정렬하세요. 사용자가 역순으로 말했더라도 결과는 시간 순서대로 정렬해야 합니다."""

PLAN_PROMPT = """사용자의 메시지와 현재까지 수집된 정보를 분석해서 다음 작업을 결정하세요.

{schedule_context}

{collected_context}

다음 중 하나를 결정하세요:
- "weather": 일정에 위치/시간 정보가 있고 아직 날씨 정보가 없는 경우
- "place": 일정에 미정인 장소(카페, 식당 등)가 있고 아직 장소 정보가 없는 경우
- "advice": 수집된 정보로 충분히 조언 가능하거나, 더 조회할 정보가 없는 경우
- "end": 일정/날씨/장소와 무관한 단순 대화

이미 수집된 정보는 다시 요청하지 마세요.
반드시 JSON 형식으로만 답하세요: {{"next": "weather"}}"""

def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=temperature,
        api_key=config.OPENAI_API_KEY,
    )

# plan
def _schedule_sig(item: dict) -> str:
    """일정 항목의 고유 식별자: date|time|location"""
    return f"{item.get('date', '')}|{item.get('time', '')}|{item.get('location', '')}"

def _is_past_item(item: dict) -> bool:
    """일정의 날짜+시작 시간이 현재 시각 이전이면 True (날씨 확정 가능)"""
    try:
        date_str = item.get("date", "")
        time_str = (item.get("time", "") or "").split("~")[0].strip()
        if date_str and time_str:
            dt = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M")
            return dt < datetime.now()
    except Exception:
        pass
    return False

def _has_uncovered_items(current: list[dict], queried: list[dict]) -> bool:
    """현재 일정 중 이전 조회에 포함되지 않은 항목(date/time/location이 있는)이 있으면 True"""
    queried_sigs = {_schedule_sig(i) for i in queried}
    return any(
        _schedule_sig(i) not in queried_sigs
        for i in current
        if i.get("location") or i.get("time")
    )

def plan_node(state: AgentState) -> AgentState:
    import json

    llm = get_llm() # temp: 0, openai
    user_message = state["messages"][-1].content # 마지막 Human Message

    current_schedule = state.get("schedule_summary", [])

    # 날씨: weather_queried_for에는 확정 항목(summary_node에서 주입)과 이번 턴 조회 항목이 있음
    # 모든 일정 항목이 커버되면 재조회 불필요
    has_weather = not _has_uncovered_items(current_schedule, state.get("weather_queried_for", []))

    # 장소: 새 일정 항목이 생기면 재조회
    place_result_exists = bool(state.get("place_result"))
    place_has_new = _has_uncovered_items(current_schedule, state.get("place_queried_for", []))
    has_place = place_result_exists and not place_has_new

    schedule_context = ""
    if state.get("schedule_summary"):
        items = state["schedule_summary"]
        lines = []
        for item in items:
            parts = []
            if item.get("date"):
                parts.append(item["date"])
            if item.get("time"):
                parts.append(item["time"])
            if item.get("location"):
                parts.append(item["location"])
            if item.get("purpose"):
                parts.append(item["purpose"])
            if item.get("companions"):
                parts.append(f"동반자: {item['companions']}")
            lines.append(" / ".join(parts))
        schedule_context = "정리된 오늘 일정:\n" + "\n".join(f"- {l}" for l in lines)
        print(schedule_context)  # 디버깅용 출력

    collected_parts = []
    if has_weather:
        weather_info = (state.get("weather_confirmed") or "") + (state.get("weather_forecast") or "")
        if weather_info.strip():
            collected_parts.append(f"- 날씨: 수집 완료 ({weather_info.strip()[:100]}...)")
    if has_place:
        collected_parts.append(f"- 장소: 수집 완료 ({state['place_result'][:100]}...)")
    collected_context = "수집된 정보:\n" + "\n".join(collected_parts) if collected_parts else "수집된 정보: 없음"

    messages = [SystemMessage(content=PLAN_PROMPT.format(
        schedule_context=schedule_context,
        collected_context=collected_context,
    ))]
    messages.append(HumanMessage(content=user_message))
    response = llm.invoke(messages)

    try:
        content = response.content.strip()
        # JSON 코드블록 제거
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        result = json.loads(content.strip())
        next_node = result.get("next", "end")
    except Exception:
        next_node = "end"

    # 이미 수집된 정보를 다시 요청하는 경우 코드 레벨에서 보정
    if next_node == "weather" and has_weather:
        next_node = "place" if not has_place else "advice"
    if next_node == "place" and has_place:
        next_node = "advice"

    print(f"plan 결정: {next_node}")  # 디버깅용 출력
    return {"next": next_node, "plan": user_message}


def choose_agent(state: AgentState) -> Literal["weather", "place", "advice", "end"]:
    return state.get("next", "end")


# tool agent nodes
async def weather_node(state: AgentState) -> AgentState:
    agent = get_weather_agent()

    # schedule_summary 기반으로 명시적인 날씨 조회 요청 생성
    current_schedule = state.get("schedule_summary", [])
    schedule_lines = []
    for item in current_schedule:
        parts = []
        if item.get("date"):
            parts.append(item["date"])
        if item.get("time"):
            parts.append(item["time"])
        if item.get("location"):
            parts.append(item["location"])
        if item.get("purpose"):
            parts.append(item["purpose"])
        if parts:
            schedule_lines.append("- " + " / ".join(parts))

    if schedule_lines:
        query = f"다음 일정에 맞는 날씨를 조회해주세요:\n" + "\n".join(schedule_lines)
    else:
        query = state["messages"][-1].content

    result = await agent.ainvoke({"messages": [HumanMessage(content=query)]})
    new_weather = result["messages"][-1].content

    current_schedule = state.get("schedule_summary", [])

    # 과거 일정(확정) 처리: 아직 confirmed_for에 없는 항목만 추가
    existing_confirmed_for = state.get("weather_confirmed_for", [])
    existing_confirmed_sigs = {_schedule_sig(i) for i in existing_confirmed_for}
    newly_confirmed = [
        i for i in current_schedule
        if _is_past_item(i) and _schedule_sig(i) not in existing_confirmed_sigs
    ]
    if newly_confirmed:
        existing_confirmed = state.get("weather_confirmed", "")
        accumulated_confirmed = f"{existing_confirmed}\n\n{new_weather}".strip() if existing_confirmed else new_weather
        all_confirmed_for = existing_confirmed_for + newly_confirmed
    else:
        accumulated_confirmed = state.get("weather_confirmed", "")
        all_confirmed_for = existing_confirmed_for

    print(f"weather_node - accumulated_confirmed: {accumulated_confirmed}")  # 디버깅용 출력
    print(f"weather_node - all_confirmed_for: {all_confirmed_for}")  # 디버깅용 출력
    print(f"weather_node - new_weather: {new_weather}")  # 디버깅용 출력
    print(f"weather_node - current_schedule: {current_schedule}")  # 디버깅용 출력
    
    return {
        "weather_confirmed": accumulated_confirmed,
        "weather_confirmed_for": all_confirmed_for,
        "weather_forecast": new_weather,          # 예보는 이번 턴 결과로 교체
        "weather_queried_for": current_schedule,  # 모든 현재 항목을 조회 완료로 표시
    }


async def place_node(state: AgentState) -> AgentState:
    agent = get_place_agent()

    # schedule_summary 기반으로 명시적인 장소 추천 요청 생성
    current_schedule = state.get("schedule_summary", [])
    schedule_lines = []
    for item in current_schedule:
        parts = []
        if item.get("date"):
            parts.append(item["date"])
        if item.get("time"):
            parts.append(item["time"])
        if item.get("location"):
            parts.append(item["location"])
        if item.get("purpose"):
            parts.append(item["purpose"])
        if parts:
            schedule_lines.append("- " + " / ".join(parts))

    if schedule_lines:
        query = f"다음 일정에 맞는 장소를 추천해주세요:\n" + "\n".join(schedule_lines)
    else:
        query = state["messages"][-1].content

    result = await agent.ainvoke({"messages": [HumanMessage(content=query)]})
    new_place = result["messages"][-1].content
    # 기존 결과에 누적
    existing = state.get("place_result", "")
    accumulated = f"{existing}\n\n{new_place}".strip() if existing else new_place
    return {
        "place_result": accumulated,
        "place_queried_for": state.get("schedule_summary", []),
    }


async def advice_node(state: AgentState) -> AgentState:
    llm = get_advice_llm()

    history = "\n".join(
        f"{'사용자' if isinstance(m, HumanMessage) else '어시스턴트'}: {m.content}"
        for m in state["messages"]
    )
    context_parts = [f"대화 내역:\n{history}"]
    weather_parts = []
    if state.get("weather_confirmed"):
        weather_parts.append(f"[확정 날씨]\n{state['weather_confirmed']}")
    if state.get("weather_forecast"):
        weather_parts.append(f"[예보 날씨]\n{state['weather_forecast']}")
    if weather_parts:
        context_parts.append("날씨 정보:\n" + "\n\n".join(weather_parts))
    if state.get("place_result"):
        context_parts.append(f"장소 정보:\n{state['place_result']}")

    context = "\n\n".join(context_parts)
    advice_prompt = f"다음 정보를 바탕으로 외출 준비 조언을 해주세요.\n\n{context}"

    response = await llm.ainvoke([SystemMessage(content=advice_prompt)])
    final_message = response.content

    return {
        "messages": [AIMessage(content=final_message)],
        "next": "end",
    }


async def summary_node(state: AgentState) -> AgentState:
    """대화 내역에서 사용자가 말한 일정을 추출 및 병합하여 schedule_summary에 저장"""
    llm = get_llm(temperature=0.0).with_structured_output(ScheduleList)

    history = "\n".join(
        f"{'사용자' if isinstance(m, HumanMessage) else '어시스턴트'}: {m.content}"
        for m in state["messages"]
    )

    existing = state.get("schedule_summary") or []
    if existing:
        existing_text = "\n".join(
            f"- {item.get('date', '')} {item.get('time', '')} {item.get('location', '')} / {item.get('purpose', '')} / 동반자: {item.get('companions', '')}".strip()
            for item in existing
        )
    else:
        existing_text = "(없음)"

    system_prompt = SUMMARY_PROMPT.format(
        today=date.today().strftime("%Y-%m-%d"),
        existing_schedule=existing_text,
    )

    result: ScheduleList = await llm.ainvoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"대화 내역:\n{history}"),
    ])
    sorted_items = sorted(
        result.items,
        key=lambda x: (x.date or "9999-99-99", x.time or "99:99"),
    )
    # 확정된 과거 일정 항목은 weather_queried_for에 미리 주입 → plan이 재조회 방지
    # 미래 일정은 포함 안 함 → plan이 예보 재조회 트리거
    confirmed_for = state.get("weather_confirmed_for", [])
    return {
        "schedule_summary": [item.model_dump() for item in sorted_items],
        "weather_forecast": "",               # 예보는 매 턴 리셋
        "weather_queried_for": list(confirmed_for),  # 확정 항목은 "이미 조회됨"으로 설정
    }


async def end_node(state: AgentState) -> AgentState:
    """단순 대화 처리 - LLM이 직접 답변"""
    llm = get_llm(temperature=0.3)
    response = await llm.ainvoke(
        [HumanMessage(content=state["messages"][-1].content)]
    )
    return {
        "messages": [AIMessage(content=response.content)],
    }


# agent
_agent = None
_memory = MemorySaver()

def _build_agent():
    agent_builder = StateGraph(AgentState)

    agent_builder.add_node("summary", summary_node)
    agent_builder.add_node("plan", plan_node)
    agent_builder.add_node("weather", weather_node)
    agent_builder.add_node("place", place_node)
    agent_builder.add_node("advice", advice_node)
    agent_builder.add_node("end_chat", end_node)

    agent_builder.set_entry_point("summary")
    agent_builder.add_edge("summary", "plan")
    agent_builder.add_conditional_edges(
        "plan",
        choose_agent,
        {
            "weather": "weather",
            "place": "place",
            "advice": "advice",
            "end": "end_chat",
        },
    )
    agent_builder.add_edge("weather", "plan")  # 조회 후 plan으로 루프백
    agent_builder.add_edge("place", "plan")    # 조회 후 plan으로 루프백
    agent_builder.add_edge("advice", END)
    agent_builder.add_edge("end_chat", END)

    return agent_builder.compile(checkpointer=_memory)


def _get_agent():
    global _agent
    if _agent is None:
        _agent = _build_agent()
    return _agent

# callable services
async def process_chat(session_id: str, message: str) -> str:
    agent = _get_agent()
    cfg = {"configurable": {"thread_id": session_id}}
    result = await agent.ainvoke(
        {
            "messages": [HumanMessage(content=message)],
        }, cfg)

    # 디버깅용: 전체 메시지 로그 출력
    for m in result["messages"]:
        m.pretty_print()

    # 마지막 AI 메시지만 response에 포함
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage):
            return msg.content
    return "죄송합니다, 응답을 생성하지 못했습니다."
