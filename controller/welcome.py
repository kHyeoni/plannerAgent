from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter(
    tags=["welcome"]
)

@router.get("/")
def welcome():
    """Welcome 페이지를 반환합니다.
    """
    return FileResponse("static/index.html")