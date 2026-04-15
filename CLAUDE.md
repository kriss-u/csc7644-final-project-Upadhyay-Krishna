# CLAUDE.md

This file is the authoritative guide for any AI coding agent working on this
project. Read it fully before writing any code, creating any file, or making any
decision.

---

## What This Project Is

A multi-agent debate coaching system. Five CrewAI agents run locally via Ollama
with Gemma 4. The system has two modes: report mode (one-shot argument
generation) and conversational mode (live back-and-forth with opponent, coach,
and evaluator). Session state persists in a database. Everything runs in Docker.

The app service exposes two interfaces that share the exact same pipeline:

- CLI via `app/main.py` for terminal use
- HTTP API via FastAPI (`app/api/`) that implements an OpenAI-compatible
  `/v1/chat/completions` endpoint so OpenWebUI can route through the full agent
  pipeline

Both interfaces call the same orchestrator. There is no separate code path for
each.

---

## Repo Layout

Do not deviate from this structure. If a new module is needed, place it in the
correct existing directory. Do not create new top-level directories without a
clear reason.

```
debate-coach-agent/
├── CLAUDE.md
├── docker-compose.yml          # Defines all services: app, ollama, openwebui, db
├── Dockerfile                  # For the app service only
├── entrypoint.sh               # Runs migrations then starts uvicorn (API) or CLI
├── .env.example                # Template for required env vars (never commit .env)
├── alembic.ini                 # Points to app/db/migrations/
│
├── app/
│   ├── main.py                 # CLI entrypoint: parses args, calls orchestrator directly
│   ├── config.py               # Reads all env vars once via pydantic-settings
│   ├── api/
│   │   ├── __init__.py
│   │   ├── server.py           # FastAPI app instance; mounts all routers
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   ├── chat.py         # POST /v1/chat/completions (OpenAI-compatible)
│   │   │   └── models.py       # GET /v1/models (required by OpenWebUI)
│   │   └── schemas.py          # Pydantic models for OpenAI request/response shapes
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── researcher.py       # Generates pro/con arguments for a topic
│   │   ├── coach.py            # Evaluates user argument quality and gives feedback
│   │   ├── opponent.py         # Generates strongest counterargument to user input
│   │   ├── summarizer.py       # Compresses old turns when token count exceeds threshold
│   │   └── evaluator.py        # Scores full session at the end
│   ├── core/
│   │   ├── __init__.py
│   │   ├── orchestrator.py     # Owns all turn-taking, agent sequencing, token counting
│   │   ├── validator.py        # Input validation; runs before any agent sees a message
│   │   └── token_counter.py    # Counts tokens for history; triggers summarizer at 3000
│   ├── db/
│   │   ├── __init__.py
│   │   ├── models.py           # SQLAlchemy ORM models
│   │   ├── session.py          # DB engine and session factory
│   │   └── migrations/         # Alembic auto-generated versions go here
│   └── prompts/
│       └── templates/          # One .txt file per agent role
│           ├── researcher.txt
│           ├── coach.txt
│           ├── opponent.txt
│           ├── summarizer.txt
│           └── evaluator.txt
│
└── tests/
    ├── conftest.py
    ├── test_agents.py
    ├── test_orchestrator.py
    ├── test_validator.py
    └── test_api.py             # Tests for the OpenAI-compatible API endpoints
```

---

## Docker Services

All services are defined in `docker-compose.yml`. Never run any service outside
Docker during development unless explicitly debugging a single module in
isolation.

### Services

**ollama**

- Image: `ollama/ollama`
- Exposes port `11434` internally on `debate_net`
- Mounts named volume `ollama_data` to persist pulled models across restarts
- Uses a healthcheck: `ollama list` must succeed before dependent services start
- On first start, pulls `gemma4` via an init container or a post-start command
  in the compose entrypoint. Use this pattern in docker-compose.yml:
  ```yaml
  entrypoint: [
      "/bin/sh",
      "-c",
      "ollama serve & sleep 5 && ollama pull gemma4 && wait",
  ]
  ```
- Requires the host to have at least 16 GB RAM available to the container

**app**

- Built from `./Dockerfile`
- `depends_on: ollama: condition: service_healthy` and
  `db: condition: service_healthy`
- Entrypoint script runs `alembic upgrade head` then starts
  `uvicorn app.api.server:app`
- Exposes port `8000` on the host so the CLI can also hit the API directly if
  needed
- Bind-mounts repo root to `/workspace` for development hot-reload
- Env vars injected from `.env`: `DATABASE_URL`, `OLLAMA_BASE_URL`,
  `OLLAMA_MODEL`
- The CLI (`app/main.py`) is still available via
  `docker compose exec app python app/main.py` but the default container process
  is the API server, not the CLI

**db**

- Image: `postgres:16-alpine`
- Port `5432` exposed only on `debate_net`, not bound to the host
- Named volume `postgres_data`
- Env vars: `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` from `.env`
- Healthcheck: `pg_isready -U ${POSTGRES_USER}`

**openwebui**

- Image: `ghcr.io/open-webui/open-webui:main`
- Host port: `3000` mapped to container port `8080`
- `depends_on: app: condition: service_healthy`
- Env vars:
  ```
  OPENAI_API_BASE_URL=http://app:8000/v1
  OPENAI_API_KEY=not-needed
  ```
  Do NOT set `OLLAMA_BASE_URL` here. OpenWebUI must talk to the app API, not raw
  Ollama directly, so that all requests go through the full agent pipeline.
- Named volume `openwebui_data` mounted at `/app/backend/data`
- In OpenWebUI settings, the model will appear as `debate-coach` (returned by
  `GET /v1/models`)
- Users select `debate-coach` as the model and type their argument in the chat
  box exactly as they would in the CLI. The same orchestrator, agents, and
  database are used.

### Networks

All services share one bridge network: `debate_net`.

### Named Volumes

```
ollama_data
postgres_data
openwebui_data
```

### .env.example

```dotenv
POSTGRES_USER=debate
POSTGRES_PASSWORD=changeme
POSTGRES_DB=debate_coach
DATABASE_URL=postgresql+psycopg2://debate:changeme@db:5432/debate_coach
OLLAMA_BASE_URL=http://ollama:11434
OLLAMA_MODEL=gemma4
API_HOST=0.0.0.0
API_PORT=8000
```

---

## Dockerfile (app service)

```dockerfile
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
```

### entrypoint.sh

```bash
#!/bin/sh
set -e
alembic upgrade head
exec uvicorn app.api.server:app --host "${API_HOST:-0.0.0.0}" --port "${API_PORT:-8000}" --reload
```

The CLI is still available but is not the default process. Run it via
`docker compose exec`.

---

## API Layer (OpenAI-Compatible)

The app service exposes an OpenAI-compatible HTTP API so that OpenWebUI (and any
other OpenAI-compatible client) can use the full debate agent pipeline as a
drop-in model.

The API is implemented in `app/api/` using FastAPI. It does not contain any
agent logic. It translates incoming OpenAI-shaped requests into orchestrator
calls and translates orchestrator output back into OpenAI-shaped responses.

### Endpoints

**GET /v1/models**

Required by OpenWebUI to populate the model selector. Returns a static response:

```json
{
    "object": "list",
    "data": [
        {
            "id": "debate-coach",
            "object": "model",
            "created": 1700000000,
            "owned_by": "local"
        }
    ]
}
```

**POST /v1/chat/completions**

The main endpoint. OpenWebUI sends conversation history as a list of messages.
The API layer must:

1. Extract the session context from the message history:
   - The first `system` role message, if present, contains the debate topic and
     mode. Parse it with the format: `TOPIC: <topic> | MODE: conversational` or
     `MODE: report`. If no system message is present, default mode to
     `conversational` and prompt the user to start with a topic.
   - All subsequent `user` and `assistant` messages are the turn history.

2. Resolve or create a session in the database. Use a stable session ID derived
   from the OpenWebUI conversation. OpenWebUI sends a consistent message history
   per conversation, so use a hash of the first user message + topic as the
   session key to avoid creating duplicate sessions on every request.

3. Pass the latest `user` message to
   `orchestrator.handle_turn(session_id, user_input)`. This is the same function
   the CLI calls. Do not duplicate orchestrator logic here.

4. Format the orchestrator response as an OpenAI `ChatCompletion` response:

```json
{
  "id": "chatcmpl-<uuid>",
  "object": "chat.completion",
  "created": <unix timestamp>,
  "model": "debate-coach",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "<formatted response string>"
      },
      "finish_reason": "stop"
    }
  ]
}
```

5. The `content` field must combine opponent and coach outputs into one readable
   string. Use this format:

```
**Opponent:** <opponent output>

**Coach:** <coach output>
```

When the session ends (user sends `exit` or `quit`), include the evaluation
scores:

```
**Session Evaluation**
Clarity: 4/5
Logical Consistency: 3/5
Evidence Quality: 4/5
Rebuttal Strength: 3/5

<evaluator summary text>
```

### schemas.py

Define these Pydantic models for request and response validation:

```python
class ChatMessage(BaseModel):
    role: str       # "system" | "user" | "assistant"
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    stream: bool = False    # True → SSE stream with <think> blocks in faint HTML

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[Choice]

class Choice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str
```

### Session Routing from OpenWebUI

OpenWebUI does not send a session ID. The API layer derives one like this:

```python
import hashlib

def derive_session_id(messages: list[ChatMessage]) -> str:
    first_user = next((m.content for m in messages if m.role == "user"), "")
    system = next((m.content for m in messages if m.role == "system"), "")
    key = f"{system}:{first_user}"
    return hashlib.sha256(key.encode()).hexdigest()[:32]
```

If a session with this ID already exists in the database, reuse it. If not,
create a new one with the parsed topic and mode.

### How a User Starts a Session in OpenWebUI

The user types a system prompt in OpenWebUI before their first message using
this format:

```
TOPIC: Universal Basic Income | MODE: conversational
```

If the user skips the system prompt, the API defaults to `MODE: conversational`
and extracts the topic from the first user message by passing it to the
Researcher agent.

---

## Agent Contracts

Each agent is a CrewAI `Agent` with a fixed `role`, `goal`, and `backstory` set
at init time. No agent uses dynamic tool selection. No agent calls another
agent. The orchestrator is the only caller.

### Researcher

- Triggered once per session at the start (both modes)
- Input: `topic: str`
- Output (Pydantic model):
  ```python
  class ResearchOutput(BaseModel):
      pro: list[Argument]   # Argument has fields: claim: str, reasoning: str
      con: list[Argument]
  ```
- Does not write to the database

### Coach

- Input: `user_input: str`, `history: list[TurnRow]` (compressed, not full)
- Output: `str` (plain text feedback on structure, clarity, logical flow)
- Must not comment on the opponent's output, only the user's argument
- Must not generate counterarguments

### Opponent

- Input: `user_input: str`, `history: list[TurnRow]` (compressed, not full)
- Output: `str` (single strongest counterargument, plain text)
- Must not offer coaching or feedback, only oppose
- Must not ask clarifying questions

### Summarizer

- Triggered by `token_counter.py` when active history exceeds 3000 tokens
- Input: `turns: list[TurnRow]` (the oldest turns that push count over
  threshold)
- Output: `str` (a single prose summary replacing those turns)
- After generation, the orchestrator writes the summary as a new turn row with
  `role="summarizer"` and marks all input turns as `is_archived=True`
- The Evaluator always reads full uncompressed history by querying all turns
  regardless of `is_archived`

### Evaluator

- Triggered once at session end
- Input: full turn history (all rows, archived and active)
- Output (Pydantic model):
  ```python
  class EvaluationOutput(BaseModel):
      clarity: int               # 1-5
      logical_consistency: int   # 1-5
      evidence_quality: int      # 1-5
      rebuttal_strength: int     # 1-5
      summary: str
  ```
- Orchestrator writes output to the `evaluations` table

---

## Orchestrator Contract

`app/core/orchestrator.py` is the only place that sequences agents. Both the CLI
and the API layer call the same function:
`orchestrator.handle_turn(session_id, user_input) -> TurnResult`.

`TurnResult` is a Pydantic model:

```python
class TurnResult(BaseModel):
    opponent: str
    coach: str
    evaluation: EvaluationOutput | None  # Only set when user sends "exit" or "quit"
```

The control flow inside `handle_turn` for conversational mode:

```
handle_turn(session_id, user_input) -> TurnResult
  -> validator.validate(user_input)          # raises ValidationError on failure
  -> if user_input in ("exit", "quit"):
       -> call Evaluator(full_history)
       -> write evaluation to db
       -> return TurnResult(opponent="", coach="", evaluation=<result>)
  -> write user turn to db
  -> token_counter.count_active(session_id)
       -> if > 3000: call Summarizer, write summary row, archive old turns
  -> call Opponent(user_input, active_history)
  -> write opponent turn to db
  -> call Coach(user_input, active_history)
  -> write coach turn to db
  -> token_counter.count_active(session_id)  # recount after new writes
       -> if > 3000: call Summarizer again
  -> return TurnResult(opponent=<opponent output>, coach=<coach output>, evaluation=None)
```

The CLI prints `TurnResult` directly. The API layer formats it into an OpenAI
response. Neither the CLI nor the API layer contain any agent logic.

---

## Database Models

File: `app/db/models.py`. Use SQLAlchemy 2.x mapped column style with Python
type annotations.

```python
class Session(Base):
    __tablename__ = "sessions"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    topic: Mapped[str]
    mode: Mapped[str]           # "report" or "conversational"
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)

class Turn(Base):
    __tablename__ = "turns"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id"))
    role: Mapped[str]           # "user" | "researcher" | "coach" | "opponent" | "summarizer" | "evaluator"
    content: Mapped[str]
    token_count: Mapped[int | None]
    is_archived: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)

class Evaluation(Base):
    __tablename__ = "evaluations"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id"), unique=True)
    clarity: Mapped[int]
    logical_consistency: Mapped[int]
    evidence_quality: Mapped[int]
    rebuttal_strength: Mapped[int]
    summary: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
```

Rules:

- Never call `Base.metadata.create_all` outside of tests
- All schema changes go through `alembic revision --autogenerate` then review
  the generated file
- `session.py` reads `DATABASE_URL` from `config.py`, never from `os.getenv`
  directly
- Default fallback for `DATABASE_URL` is `sqlite:///./debate.db` only in test
  context

---

## Prompt Templates

- Location: `app/prompts/templates/<agent>.txt`
- Never hardcode prompt strings in Python files
- Load at agent init time with a helper: `load_template(name: str) -> str`
- Use `str.format(**kwargs)` for variable substitution
- Each template must contain three sections:
  1. Role definition (one sentence)
  2. Scope constraint (what this agent must NOT do)
  3. Expected output format (describe structure explicitly)

---

## config.py

```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    database_url: str
    ollama_base_url: str = "http://ollama:11434"
    ollama_model: str = "gemma4"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    class Config:
        env_file = ".env"

settings = Settings()
```

Import `settings` from `app.config` wherever env vars are needed. Never call
`os.getenv`.

---

## Coding Standards

- Python 3.12+ with full type hints on all function signatures
- Use Pydantic v2 for all structured agent outputs before any database write
- Never catch bare `Exception`; catch specific types
- No `print` statements outside of `main.py`; use the `logging` module
  everywhere else
- One responsibility per file; if a file exceeds ~150 lines, consider splitting
  it
- Tests use `pytest` and mock all Ollama calls with `unittest.mock.patch`
- API route tests use `httpx.AsyncClient` with the FastAPI `TestClient`
- Every agent module must have at least one test asserting on output structure
- `test_api.py` must cover: valid turn, invalid input (ValidationError path),
  exit turn (evaluation in response), and the `/v1/models` endpoint
- Add a comment next to every entry in `requirements.txt` explaining why it is
  needed

---

## How to Run

### First time

```bash
cp .env.example .env
# Edit .env if needed
docker compose up --build
```

The `ollama` service pulls `gemma4` on first boot. This may take several
minutes. The `app` service waits for `ollama` to be healthy before starting.

### Normal start

```bash
docker compose up
```

### Run a debate session

```bash
docker compose exec app python app/main.py --mode conversational --topic "Universal Basic Income"
docker compose exec app python app/main.py --mode report --topic "Remote work productivity"
```

### Migrations

```bash
# Apply all pending migrations
docker compose exec app alembic upgrade head

# Generate a new migration after changing models.py
docker compose exec app alembic revision --autogenerate -m "your description"
# Always review the generated file before applying
```

### Tests

```bash
docker compose exec app pytest tests/ -v
```

### OpenWebUI

Open `http://localhost:3000`. On first visit, create an admin account.

To connect it to the debate pipeline:

1. Go to Settings > Connections
2. Under OpenAI API, set the base URL to `http://app:8000/v1` and API key to
   `not-needed`
3. Disable or remove the Ollama connection so OpenWebUI does not bypass the
   pipeline
4. The model `debate-coach` will appear in the model selector

To start a session in OpenWebUI:

1. Select `debate-coach` as the model
2. Optionally set a system prompt:
   `TOPIC: Universal Basic Income | MODE: conversational`
3. Type your argument and send. The opponent and coach responses appear in the
   same message.
4. Send `exit` to end the session and receive evaluation scores.

---

## Hard Rules

- Do not run migrations or tests outside the Docker container
- Do not hardcode any URL, model name, or credential in Python files
- Do not let agents call each other; all sequencing is in the orchestrator only
- Do not write to the database from inside an agent; agents return output,
  orchestrator writes
- Do not put agent logic in the API layer; routes call the orchestrator only
- Do not add RAG, fine-tuning, or any external API calls; all knowledge is from
  Gemma 4
- Do not add a new top-level directory without updating this file first
- Do not commit `.env`; only `.env.example` is committed
- The API supports SSE streaming (`stream: true`). `<think>` blocks from the
  model are wrapped in a faint HTML span so OpenWebUI renders them visually
  distinct from the actual response. Non-streaming (`stream: false`) still works
  exactly as before.
