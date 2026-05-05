from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str | None = None
    ollama_base_url: str = "http://ollama:11434"
    ollama_model: str | None = None
    ollama_research_model: str | None = None  # falls back to ollama_model when unset
    ollama_evaluator_model: str | None = None  # falls back to ollama_model when unset
    ollama_summarizer_model: str | None = None  # falls back to ollama_model when unset
    ollama_position_model: str | None = None  # falls back to ollama_model when unset
    ollama_coach_model: str | None = None  # falls back to ollama_model when unset
    ollama_opponent_model: str | None = None  # falls back to ollama_model when unset
    research_arguments_per_side: int = 8
    ollama_thinking: bool = (
        True  # set False to suppress <think> blocks on capable models
    )
    # Per-agent thinking overrides; when None the global ollama_thinking is used
    ollama_thinking_researcher: bool | None = None
    ollama_thinking_evaluator: bool | None = None
    ollama_thinking_summarizer: bool | None = False
    ollama_thinking_coach: bool | None = None
    ollama_thinking_opponent: bool | None = None
    ollama_thinking_position: bool | None = None
    ollama_num_gpu: int | None = (
        None  # explicit GPU layer count; if unset, Ollama decides
    )
    ollama_num_thread: int | None = (
        None  # explicit CPU thread count; if unset, Ollama decides
    )
    ollama_num_ctx: int | None = (
        None  # KV-cache size; set to 4096 for small models to avoid OOM
    )
    ollama_kv_cache_type: str | None = "q8_0"  # per-request KV cache quantization
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
