from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str
    ollama_base_url: str = "http://ollama:11434"
    ollama_model: str = "gemma4"
    ollama_thinking: bool = True  # set False to suppress <think> blocks on capable models
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
