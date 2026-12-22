from langchain_openrouter import ChatOpenRouter

from app.config import settings


def make_llm(model: str | None = None) -> ChatOpenRouter:
    key = settings.openrouter_api_key.get_secret_value()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is empty. Add it to backend/.env.")
    return ChatOpenRouter(
        model=model or settings.openrouter_model,
        api_key=key,
        temperature=0,
        max_tokens=4000,
        max_retries=2,
    )
