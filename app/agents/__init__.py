"""Shared LLM factory, event listener, and crew runner for all agents."""

from collections.abc import Callable

from crewai import LLM, Agent, Crew, Task
from crewai.events import BaseEventListener, LLMStreamChunkEvent

from app.config import settings


def make_llm(
    model: str | None = None,
    thinking: bool | None = None,
    kv_cache_type: str | None = None,
    temperature: float | None = None,
) -> LLM:
    """Construct the shared LLM instance for all agents.

    Reads model, base URL, and thinking preference from settings.  The ``think``
    flag is passed via ``extra_body`` so Ollama receives it in the raw request
    body; this is necessary because Ollama uses an OpenAI-compatible API that
    does not accept ``thinking`` as a named parameter on ``Completions.create()``.
    The CrewAI LLM ``thinking`` constructor field is only forwarded correctly by
    litellm for Anthropic models.  ``stream=True`` enables token-by-token
    streaming via LLMStreamChunkEvent listeners.

    ``thinking`` is an optional per-agent override; when None the global
    ``settings.ollama_thinking`` value is used.
    """
    effective_thinking = settings.ollama_thinking if thinking is None else thinking
    extra_body: dict = {}
    if not effective_thinking:
        extra_body["think"] = False
    options: dict = {}
    if settings.ollama_num_gpu is not None:
        options["num_gpu"] = settings.ollama_num_gpu
    if settings.ollama_num_thread is not None:
        options["num_thread"] = settings.ollama_num_thread
    if settings.ollama_num_ctx is not None:
        options["num_ctx"] = settings.ollama_num_ctx
    if kv_cache_type is not None:
        options["kv_cache_type"] = kv_cache_type
    if options:
        extra_body["options"] = options

    kwargs: dict = {}
    if extra_body:
        kwargs["extra_body"] = extra_body

    if temperature is not None:
        kwargs["temperature"] = temperature

    return LLM(
        model=f"ollama/{model or settings.ollama_model}",
        base_url=settings.ollama_base_url,
        stream=True,
        **kwargs,
    )


class _ChunkListener(BaseEventListener):
    """Forwards LLM stream chunks for one agent to an on_chunk callback."""

    def __init__(self, agent_id: str, on_chunk: Callable[[str], None]) -> None:
        super().__init__()
        self._agent_id = agent_id
        self._on_chunk = on_chunk

    def setup_listeners(self, crewai_event_bus) -> None:  # type: ignore[override]
        @crewai_event_bus.on(LLMStreamChunkEvent)
        def on_llm_stream_chunk(source, event: LLMStreamChunkEvent) -> None:
            if str(event.agent_id) == self._agent_id:
                self._on_chunk(event.chunk)


def run_crew(
    agent: Agent,
    task: Task,
    on_chunk: Callable[[str], None] | None = None,
) -> str:
    """Run a single-agent crew, forwarding tokens via on_chunk when provided.

    Instantiating _ChunkListener registers the handler on the event bus before
    kickoff so no events are missed.  The reference is kept alive for the
    duration of the call even though it is otherwise unused.
    """
    _listener = (
        _ChunkListener(str(agent.id), on_chunk) if on_chunk else None
    )  # noqa: F841
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()
    return str(result).strip()
