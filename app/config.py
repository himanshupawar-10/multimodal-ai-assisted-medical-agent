from functools import lru_cache
from pydantic import BaseModel
import os
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseModel):
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model_name: str = os.getenv("GEMINI_MODEL_NAME", "gemini-1.5-pro")
    app_env: str = os.getenv("APP_ENV", "dev")

@lru_cache
def get_settings() -> Settings:
    s = Settings()
    if not s.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY not set. Put it in .env")
    return s
