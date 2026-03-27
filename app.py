from fastapi import FastAPI
from controller import chat, welcome
from fastapi.staticfiles import StaticFiles

app = FastAPI(
    title="개인 일정 비서 AI Agent API"
)

app.mount("/static", StaticFiles(directory="static"), name="static")
app.include_router(chat.router)
app.include_router(welcome.router)