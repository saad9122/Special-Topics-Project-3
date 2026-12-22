from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_model: str = "nvidia/nemotron-3.5-super-vl:free"
    checkpointer: Literal["postgres", "redis"] = "redis"
    database_url: SecretStr = SecretStr("")
    redis_url: SecretStr = SecretStr("redis://localhost:6380")
    store_path: Path = BACKEND_DIR / "data" / "store.db"
    table_prefix: str = "desk_"  # for the shop's tables in Neon
    app_password: SecretStr = SecretStr("")
    demo_model: bool = False  # use the scripted model instead of OpenRouter
    max_steps: int = 8


settings = Settings()
