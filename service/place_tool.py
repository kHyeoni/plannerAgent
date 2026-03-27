import httpx
from langchain_core.tools import tool
from config import config

KAKAO_LOCAL_URL = "https://dapi.kakao.com/v2/local/search/keyword.json"


@tool
async def search_places(query: str, location: str = "", radius: int = 1000) -> str:
    """키워드로 장소를 검색합니다.

    Args:
        query: 검색 키워드 (예: "카페", "스타벅스", "조용한 카페")
        location: 중심 지역명 (예: "서울역", "강남역"). 비어있으면 키워드만으로 검색
        radius: 검색 반경 미터 (기본 1000m)
    """
    search_query = f"{location} {query}".strip() if location else query

    headers = {"Authorization": f"KakaoAK {config.KAKAO_API_KEY}"}
    params = {
        "query": search_query,
        "size": 5,
    }

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(KAKAO_LOCAL_URL, headers=headers, params=params)
        resp.raise_for_status()
        data = resp.json()

    documents = data.get("documents", [])
    if not documents:
        return f"'{search_query}' 검색 결과가 없습니다."

    lines = [f"[{search_query} 검색 결과]"]
    for i, place in enumerate(documents, 1):
        name = place.get("place_name", "")
        address = place.get("road_address_name") or place.get("address_name", "")
        category = place.get("category_name", "")
        phone = place.get("phone", "")
        distance = place.get("distance", "")

        line = f"\n{i}. {name}"
        if category:
            line += f" ({category.split(' > ')[-1]})"
        if address:
            line += f"\n   주소: {address}"
        if phone:
            line += f"\n   전화: {phone}"
        if distance:
            line += f"\n   거리: {distance}m"
        lines.append(line)

    return "\n".join(lines)
