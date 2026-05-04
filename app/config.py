from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str
    ollama_base_url: str = "http://ollama:11434"
    ollama_model: str = "gemma4:e4b"
    ollama_research_model: str | None = None  # falls back to ollama_model when unset
    ollama_evaluator_model: str | None = None  # falls back to ollama_model when unset
    ollama_position_model: str = "gemma3:1b"
    research_arguments_per_side: int = 8
    ollama_thinking: bool = True  # set False to suppress <think> blocks on capable models
    ollama_num_gpu: int | None = None  # explicit GPU layer count; if unset, Ollama decides
    ollama_num_thread: int | None = None  # explicit CPU thread count; if unset, Ollama decides
    ollama_num_ctx: int | None = None  # KV-cache size; set to 4096 for small models to avoid OOM
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
