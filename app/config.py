from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str
    ollama_base_url: str = "http://ollama:11434"
    ollama_model: str = "gemma4:e4b"
    ollama_position_model: str = "gemma3:1b"
    ollama_thinking: bool = True  # set False to suppress <think> blocks on capable models
    ollama_num_gpu: int | None = None  # explicit GPU layer count; if unset, Ollama decides
    ollama_num_thread: int | None = None  # explicit CPU thread count; if unset, Ollama decides
    ollama_num_ctx: int | None = None  # KV-cache / context window size; set to 4096 for small models like deepseek-r1:1.5b to avoid OOM crashes
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
