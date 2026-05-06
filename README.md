# Debate Coach

An AI-powered debate training system that helps users develop argumentation skills through live practice with an intelligent coach or AI opponent. This is the final project for **CSC 7644: Applied LLM Development**.

---

## Overview

Debate Coach lets you choose a debate topic, pick a position, and either receive coaching feedback on your arguments or go head-to-head against an AI opponent. When a session ends, the system scores your performance across four rubric dimensions and gives a narrative summary. A separate **report mode** generates a structured two-sided argument brief on any topic without requiring live interaction.

The entire stack runs locally via Docker — no cloud LLM API keys are needed. All language models are served through [Ollama](https://ollama.com), making the system suitable for air-gapped or cost-sensitive environments.

---

## Key Features

- **Coach mode** — submit an argument turn-by-turn; a Debate Coach LLM reviews your structure, clarity, and reasoning and gives actionable feedback.
- **Opponent mode** — debate live against an AI that argues the opposing position and rebuts your points.
- **Report mode** — generate a structured research brief (claims + reasoning for both sides) for any topic without interactive practice.
- **AI-generated position statements** — a dedicated Position agent generates specific, balanced "For / Against" stances so debates are grounded from the start.
- **Session evaluation** — type `/exit` at any point to trigger an Evaluator agent that scores your overall performance on four rubric dimensions (Clarity, Logical Consistency, Evidence Quality, Rebuttal Strength), each out of 5.
- **Automatic context compression** — a Summarizer agent condenses older turns when the token budget is exceeded, allowing long sessions without hitting model context limits.
- **Context-limit recovery** — if a model call overflows its context window, the orchestrator force-compresses history and retries automatically.
- **Streamlit web UI** — full-featured browser interface with chat layout, position cards, evaluation display, and session history sidebar.
- **OpenAI-compatible REST API** — FastAPI back-end exposing `/v1/chat/completions` and `/v1/models` endpoints, allowing integration with any OpenAI-compatible client (e.g., OpenWebUI).
- **Persistent sessions** — all turns, evaluations, and metadata are stored in PostgreSQL so sessions survive restarts and can be resumed.
- **Per-agent model assignment** — each agent (Coach, Opponent, Researcher, Evaluator, Summarizer, Position) can be assigned a different Ollama model, enabling fine-grained performance / resource trade-offs.
- **Input validation** — user arguments are validated before reaching any LLM to filter empty, abusive, or malformed input.

---

## Tech Stack and Architecture

### LLMs and Inference

| Component | Default Model | Notes |
|-----------|--------------|-------|
| Position | `gemma4:e4b` | Generates debate stances |
| Researcher | `gemma4:e4b` | Produces structured argument briefs |
| Coach | `gemma4:e4b` | Evaluates and coaches user arguments |
| Opponent | `gemma4:e4b` | Argues the opposing position |
| Evaluator | `gemma4:e4b` | Scores full session with JSON output |
| Summarizer | `gemma4:e4b` | Compresses conversation history |

All models are pulled and served locally by **Ollama**. Models are fully swappable via `.env` — see `.env.example` for per-agent overrides.

### Frameworks and Libraries

| Layer | Technology |
|-------|-----------|
| Multi-agent orchestration | [CrewAI](https://github.com/joaomdmoura/crewai) |
| Web UI | [Streamlit](https://streamlit.io) |
| REST API | [FastAPI](https://fastapi.tiangolo.com) + [Uvicorn](https://www.uvicorn.org) |
| Data validation | [Pydantic](https://docs.pydantic.dev) |
| Database ORM | [SQLAlchemy](https://www.sqlalchemy.org) |
| Database migrations | [Alembic](https://alembic.sqlalchemy.org) |
| Database | [PostgreSQL 16](https://www.postgresql.org) |
| Token counting | [tiktoken](https://github.com/openai/tiktoken) |
| JSON repair | [json-repair](https://github.com/mangiucugna/json_repair) |
| Containerization | [Docker](https://www.docker.com) + Docker Compose |

### Architecture Overview

```
┌──────────────────────────────────────────────────────────┐
│                      User Interface                       │
│   CLI (app/main.py)        Streamlit (streamlit_app.py)  │
│   FastAPI / OpenWebUI (app/api/)                         │
└─────────────────────────────┬────────────────────────────┘
                              │
┌─────────────────────────────▼────────────────────────────┐
│                  Core Orchestrator                         │
│              (app/core/orchestrator.py)                   │
│  • Session state machine    • History compression         │
│  • Turn sequencing          • Rollback on failure         │
└────┬──────────┬──────────┬────────┬──────────┬───────────┘
     │          │          │        │          │
┌────▼──┐ ┌────▼──┐ ┌─────▼─┐ ┌───▼───┐ ┌───▼──────┐
│Position│ │Resear-│ │ Coach │ │Oppon- │ │Evaluator │
│ Agent  │ │cher   │ │ Agent │ │ ent   │ │+ Summari-│
│        │ │ Agent │ │       │ │ Agent │ │ zer Agent│
└────────┘ └───────┘ └───────┘ └───────┘ └──────────┘
     │          │          │        │          │
     └──────────┴──────────┴────────┴──────────┘
                              │
                    ┌─────────▼──────────┐
                    │  Ollama LLM Server  │
                    │  (local inference)  │
                    └─────────┬──────────┘
                              │
                    ┌─────────▼──────────┐
                    │    PostgreSQL DB    │
                    │  sessions / turns / │
                    │    evaluations      │
                    └────────────────────┘
```

**Session state machine:** The orchestrator runs a state machine across setup steps (topic → mode → position → debate loop → evaluation). The Streamlit UI and CLI both drive this same orchestrator, ensuring identical business logic across interfaces.

**Agent pipeline (conversational mode, one turn):**
1. Validate input
2. Write user turn to DB
3. Compress history if token threshold exceeded (Summarizer agent)
4. Run Coach agent (coach mode) **or** Opponent agent (opponent mode)
5. Write response turn to DB
6. On `/exit`: run Evaluator agent → write Evaluation row → return scored result

---

## Setup Instructions

### Prerequisites

- **Docker** ≥ 24 and **Docker Compose** v2 (`docker compose` command, not `docker-compose`)
- **NVIDIA GPU** with drivers installed and [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) configured (recommended; CPU-only inference works but is very slow)
- No Python installation required on the host — all Python runs inside the container

### 1. Clone the repository

```bash
git clone <repo-url>
cd debate-coach
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and review the defaults. The key variables are:

| Variable | Description | Default |
|----------|-------------|---------|
| `OLLAMA_MODEL` | Default model pulled at startup | `gemma4:e4b` |
| `OLLAMA_COACH_MODEL` | Model used for the Coach agent | `gemma4:e4b` |
| `OLLAMA_OPPONENT_MODEL` | Model used for the Opponent agent | `gemma4:e4b` |
| `OLLAMA_EVALUATOR_MODEL` | Model used for the Evaluator agent | `gemma4:e4b` |
| `OLLAMA_SUMMARIZER_MODEL` | Model used for the Summarizer agent | `gemma4:e4b` |
| `OLLAMA_POSITION_MODEL` | Model used for the Position agent | `gemma4:e4b` |
| `OLLAMA_RESEARCH_MODEL` | Model used for the Researcher agent | `gemma4:e4b` |
| `OLLAMA_THINKING` | Enable extended thinking blocks (`true`/`false`) | `true` |
| `OLLAMA_NUM_CTX` | KV-cache context window size (tokens) | `4096` |
| `RESEARCH_ARGUMENTS_PER_SIDE` | Arguments generated per debate side | `3` |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | Database credentials | `debate` / `debate` / `debate_coach` |

> **GPU allocation:** Set `OLLAMA_NUM_GPU=999` to offload all layers to GPU, or `0` for CPU-only. Per-agent overrides such as `OLLAMA_NUM_GPU_SUMMARIZER=0` are also supported.

### 3. Build and start all services

```bash
docker compose up --build
```

This command:
1. Builds the application image (`python:3.12-slim`)
2. Starts the **Ollama** service and pulls all configured models (may take several minutes on first run)
3. Starts **PostgreSQL** and runs Alembic migrations automatically
4. Starts the **Streamlit** web UI on port `8501`

Wait until you see the line:

```
app  | You can now view your Streamlit app in your browser.
```

---

## Running the Application

### Web UI (Streamlit)

Open your browser and navigate to:

```
http://localhost:8501
```

From the sidebar you can:
- Start a new session by entering a topic
- Choose **Coach mode** or **Opponent mode**
- Select your debate position (For / Against)
- View session history and past evaluations

### Command-Line Interface

Run the CLI inside the running container:

```bash
# Coach mode — receive feedback on your arguments
docker compose exec app python app/main.py \
    --mode conversational --topic "Universal Basic Income"

# Opponent mode (same flag, mode selected interactively)
docker compose exec app python app/main.py \
    --mode conversational --topic "Remote work increases productivity"

# Report mode — generate a structured argument brief without live debate
docker compose exec app python app/main.py \
    --mode report --topic "Ranked-choice voting should replace first-past-the-post"
```

**CLI interaction flow:**
1. Select **Coach** or **Opponent** mode from the numbered menu
2. In Opponent mode, choose who opens the debate
3. Select your position (For / Against the generated statements)
4. Type your argument and press **Enter on a blank line** to submit
5. Continue debating; type `/exit` then a blank line to end the session and receive your evaluation

### REST API (OpenAI-compatible)

The FastAPI server runs inside the app container on port `8000`. To expose it, add a port mapping to `docker-compose.yml` (`"8000:8000"`) or access it from within the Docker network.

```bash
# List available models
curl http://localhost:8000/v1/models

# Send a chat completion request (OpenWebUI / any OpenAI client)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "debate-coach", "messages": [{"role": "user", "content": "Universal Basic Income"}]}'
```

---

## Repository Organization

```
debate-coach/
├── app/
│   ├── main.py                  # CLI entrypoint (argparse, spinner, streaming output)
│   ├── config.py                # Pydantic settings loaded from environment variables
│   ├── agents/
│   │   ├── __init__.py          # Shared LLM factory and CrewAI run helper
│   │   ├── coach.py             # Coach agent — argument feedback
│   │   ├── opponent.py          # Opponent agent — rebuttal and opening arguments
│   │   ├── evaluator.py         # Evaluator agent — JSON rubric scoring
│   │   ├── researcher.py        # Researcher agent — structured argument briefs
│   │   ├── summarizer.py        # Summarizer agent — history compression
│   │   └── position.py          # Position agent — For/Against statement generation
│   ├── core/
│   │   ├── orchestrator.py      # Central session/turn state machine and agent pipeline
│   │   ├── token_counter.py     # tiktoken-based token budgeting and threshold checks
│   │   ├── validator.py         # Input sanitization and validation
│   │   └── colors.py            # ANSI color constants for CLI output
│   ├── api/
│   │   ├── server.py            # FastAPI app initialization and router registration
│   │   ├── schemas.py           # Pydantic request/response models for the REST API
│   │   └── routes/
│   │       ├── chat.py          # POST /v1/chat/completions (OpenAI-compatible)
│   │       └── models.py        # GET /v1/models
│   ├── db/
│   │   ├── models.py            # SQLAlchemy ORM models: Session, Turn, Evaluation
│   │   ├── session.py           # Database engine and session factory
│   │   └── migrations/          # Alembic migration scripts
│   └── prompts/
│       ├── __init__.py          # Template loader utility
│       └── templates/
│           ├── coach.txt        # Prompt template for the Coach agent
│           ├── opponent.txt     # Prompt template for the Opponent agent
│           ├── evaluator.txt    # Prompt template for the Evaluator agent
│           ├── researcher.txt   # Prompt template for the Researcher agent
│           ├── summarizer.txt   # Prompt template for the Summarizer agent
│           └── position.txt     # Prompt template for the Position agent
├── streamlit_app.py             # Full-featured Streamlit web UI
├── tests/
│   ├── conftest.py              # Shared pytest fixtures
│   ├── test_agents.py           # Unit tests for individual agents
│   ├── test_api.py              # Integration tests for FastAPI routes
│   ├── test_orchestrator.py     # Integration tests for the orchestrator pipeline
│   └── test_validator.py        # Unit tests for input validation
├── output/                      # Sample CLI session transcripts
├── Dockerfile                   # Python 3.12-slim image definition
├── docker-compose.yml           # Multi-service stack: Ollama + PostgreSQL + app
├── entrypoint.sh                # Container startup: Alembic migrate → Streamlit serve
├── alembic.ini                  # Alembic configuration
├── requirements.txt             # Python package dependencies
├── .env.example                 # Annotated template for all environment variables
└── .env                         # Local configuration (not committed)
```

---

## Running Tests

Tests run inside the Docker container to match the production environment:

```bash
docker compose exec app pytest tests/ -v
```

---

## Notes on Model Selection

The `.env.example` file documents several model configurations. Smaller models (`llama3.2:1b`, `phi3.5:3.8b`) use less VRAM and are faster but may produce lower-quality arguments or malformed JSON for the Evaluator. The application includes automatic JSON repair (`json-repair`) and retry logic to handle these cases. For best results on a GPU with ≥ 8 GB VRAM, use `gemma3:4b` or larger for all agents.

To change models without rebuilding, edit `.env` and restart the stack:

```bash
docker compose down && docker compose up
```
