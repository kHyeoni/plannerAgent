import httpx
from datetime import datetime, timezone
from langchain_core.tools import tool

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WMO_CODE_MAP = {
    0: "맑음",
    1: "대체로 맑음",
    2: "구름 조금",
    3: "흐림",
    45: "안개",
    48: "서리 안개",
    51: "가벼운 이슬비",
    53: "보통 이슬비",
    55: "심한 이슬비",
    61: "가벼운 비",
    63: "보통 비",
    65: "강한 비",
    71: "가벼운 눈",
    73: "보통 눈",
    75: "강한 눈",
    77: "싸락눈",
    80: "약한 소나기",
    81: "보통 소나기",
    82: "강한 소나기",
    85: "약한 눈소나기",
    86: "강한 눈소나기",
    95: "뇌우",
    96: "약한 우박을 동반한 뇌우",
    99: "강한 우박을 동반한 뇌우",
}


async def _geocode(city: str) -> tuple[float, float, str]:
    """도시 이름을 위도/경도로 변환합니다."""
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            GEOCODING_URL,
            params={"name": city, "count": 1, "language": "ko", "format": "json"},
        )
        resp.raise_for_status()
        data = resp.json()

    if not data.get("results"):
        raise ValueError(f"'{city}' 위치를 찾을 수 없습니다.")

    result = data["results"][0]
    return result["latitude"], result["longitude"], result["name"]


@tool
async def get_current_weather(city: str) -> str:
    """특정 도시의 현재 날씨를 조회합니다.

    Args:
        city: 날씨를 조회할 도시 이름 (예: 서울, 부산, 제주, Tokyo)
    """
    try:
        lat, lon, name = await _geocode(city)
    except ValueError as e:
        return str(e)

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m,apparent_temperature",
                "timezone": "auto",
            },
        )
        resp.raise_for_status()
        data = resp.json()

    current = data["current"]
    code = current.get("weather_code", 0)
    condition = WMO_CODE_MAP.get(code, "알 수 없음")

    return (
        f"[{name} 현재 날씨]\n"
        f"- 날씨: {condition}\n"
        f"- 기온: {current['temperature_2m']}°C (체감 {current['apparent_temperature']}°C)\n"
        f"- 습도: {current['relative_humidity_2m']}%\n"
        f"- 풍속: {current['wind_speed_10m']} km/h"
    )


@tool
async def get_weather_forecast(city: str, days: int = 3) -> str:
    """특정 도시의 날씨 예보를 조회합니다.

    Args:
        city: 날씨를 조회할 도시 이름 (예: 서울, 부산, 제주, Tokyo)
        days: 예보 일수 (1~7일, 기본값 3일)
    """
    days = max(1, min(days, 7))

    try:
        lat, lon, name = await _geocode(city)
    except ValueError as e:
        return str(e)

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max",
                "timezone": "auto",
                "forecast_days": days,
            },
        )
        resp.raise_for_status()
        data = resp.json()

    daily = data["daily"]
    lines = [f"[{name} {days}일 예보]"]

    for i in range(days):
        date = daily["time"][i]
        code = daily["weather_code"][i]
        condition = WMO_CODE_MAP.get(code, "알 수 없음")
        t_max = daily["temperature_2m_max"][i]
        t_min = daily["temperature_2m_min"][i]
        rain_prob = daily["precipitation_probability_max"][i]
        wind = daily["wind_speed_10m_max"][i]

        lines.append(
            f"\n{date}\n"
            f"  - 날씨: {condition}\n"
            f"  - 기온: 최저 {t_min}°C / 최고 {t_max}°C\n"
            f"  - 강수 확률: {rain_prob}%\n"
            f"  - 최대 풍속: {wind} km/h"
        )

    return "\n".join(lines)


@tool
async def get_hourly_weather(city: str, hours: int = 3) -> str:
    """특정 도시의 지금부터 N시간 동안의 시간대별 날씨를 조회합니다.

    Args:
        city: 날씨를 조회할 도시 이름 (예: 서울, 부산, 제주, Tokyo)
        hours: 조회할 시간 수 (1~12, 기본값 3)
    """
    hours = max(1, min(hours, 12))

    try:
        lat, lon, name = await _geocode(city)
    except ValueError as e:
        return str(e)

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,weather_code,precipitation_probability,wind_speed_10m,apparent_temperature",
                "timezone": "auto",
                "forecast_days": 2,
            },
        )
        resp.raise_for_status()
        data = resp.json()

    hourly = data["hourly"]
    now = datetime.now(timezone.utc)

    times = hourly["time"]
    tz_offset = int(data.get("utcOffsetSeconds", 0))

    # 현재 로컬 시각(naive)과 가장 가까운 인덱스 찾기
    local_now = datetime.utcfromtimestamp(now.timestamp() + tz_offset).replace(minute=0, second=0, microsecond=0)
    start_idx = 0
    for i, t in enumerate(times):
        dt = datetime.fromisoformat(t)  # Open-Meteo는 로컬 시간(naive) 반환
        if dt >= local_now:
            start_idx = i
            break

    lines = [f"[{name} 향후 {hours}시간 날씨]"]
    for i in range(start_idx, min(start_idx + hours, len(times))):
        t = times[i]
        code = hourly["weather_code"][i]
        condition = WMO_CODE_MAP.get(code, "알 수 없음")
        temp = hourly["temperature_2m"][i]
        apparent = hourly["apparent_temperature"][i]
        rain_prob = hourly["precipitation_probability"][i]
        wind = hourly["wind_speed_10m"][i]

        lines.append(
            f"\n{t}\n"
            f"  - 날씨: {condition}\n"
            f"  - 기온: {temp}°C (체감 {apparent}°C)\n"
            f"  - 강수 확률: {rain_prob}%\n"
            f"  - 풍속: {wind} km/h"
        )

    return "\n".join(lines)
