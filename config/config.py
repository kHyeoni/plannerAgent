import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

PORT = int(os.getenv("PORT", "8088"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
KAKAO_API_KEY = os.getenv("KAKAO_API_KEY", "")
PUBLIC_DATA_KEY = os.getenv("PUBLIC_DATA_KEY", "")

print("PORT:", PORT)
OPENAI_API_KEY if OPENAI_API_KEY else print("OPENAI_API_KEY: 설정되지 않음")
GOOGLE_API_KEY if GOOGLE_API_KEY else print("GOOGLE_API_KEY: 설정되지 않음")
KAKAO_API_KEY if KAKAO_API_KEY else print("KAKAO_API_KEY: 설정되지 않음")
PUBLIC_DATA_KEY if PUBLIC_DATA_KEY else print("PUBLIC_DATA_KEY: 설정되지 않음")