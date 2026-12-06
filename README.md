# Agentic Research Assistant

An autonomous, multi-agent research and synthesis engine built with **LangGraph**, **Tavily**, and **GPT-4o-mini**. It decomposes complex topics, retrieves live web evidence in parallel, extracts verifiable atomic claims, synthesizes structured reports, and performs sentence-level automated fact-checking with surgical revision and a human-in-the-loop approval gate.

---

[![CI](https://github.com/NikhilAmbure/Agentic-Research-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/NikhilAmbure/Agentic-Research-Assistant/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![OpenAI](https://img.shields.io/badge/LLM-GPT--4o--mini-green.svg)](https://platform.openai.com/)
[![Tavily](https://img.shields.io/badge/search-Tavily%20AI-purple.svg)](https://tavily.com/)

---

## Table of Contents

- [What it does](#what-it-does)
- [Workflow](#workflow)
- [Demo](#demo)
- [REST API](#rest-api)
- [Authentication, Throttling, Caching, and Cost Tracking](#authentication-throttling-caching-and-cost-tracking)
- [Agents and nodes](#agents-and-nodes)
- [Getting started](#getting-started)
- [Testing, Eval, and Benchmarks](#testing-eval-and-benchmarks)
- [LangSmith Tracing](#langsmith-tracing)
- [Deployment](#deployment)
- [Roadmap](#roadmap)
- [Known limitations](#known-limitations)

---

## What it does

- Breaks a topic into 4–6 focused research questions
- Searches the web for each question **in parallel** (Tavily)
- Extracts atomic claims, each tied to the exact source URL it came from
- Writes report sections **in parallel** using *only* deduped claims, with `[n]` citations
- Fact-checks each section **in parallel** against only the sources it cites, and patches only flagged sentences
- Pauses for human approval (`interrupt()`); rejecting with feedback sends the draft back to the writer
- Screens the input topic, scraped web content, and final output with guardrails
- Tracks token usage, estimated USD cost, and Tavily search count per run

---

## Workflow

```mermaid
flowchart TD
    A(["Topic from user"]) --> B{{"Input guard"}}
    B -->|rejected| X(["Blocked: run ends early"])
    B -->|accepted| C["Orchestrator<br/>splits topic into 4-6 subtasks"]
    C --> R1["Researcher 1<br/>Tavily search"]
    C --> R2["Researcher 2<br/>Tavily search"]
    C --> R3["Researcher N<br/>Tavily search"]
    R1 --> D["Analyst<br/>claims tied to source URLs"]
    R2 --> D
    R3 --> D
    D --> E["Writer<br/>parallel sections from claims only"]
    E --> F["Fact-Checker<br/>parallel per-section check"]
    F -->|mismatches found| G["Reviser<br/>patches flagged sentences only"]
    G --> F
    F -->|clean, or round limit reached| H{{"Output guard<br/>citations, PII scan, references"}}
    H --> I{"Human approval gate"}
    I -->|reject with feedback| E
    I -->|approve| Z(["Final report + warnings"])

    classDef llm fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef tool fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    classDef guard fill:#FAECE7,stroke:#993C1D,color:#4A1B0C
    class C,D,E,F,G llm
    class R1,R2,R3 tool
    class B,H,I guard
```

---

## Demo

Open `http://localhost:8000/demo/` when the server is running to use the built-in vanilla-JS UI (live step polling, markdown draft viewer, warnings/issues display, Approve/Reject with feedback, Retry for failed runs, cache badge, usage/cost summary, and optional API token support).

<!-- TODO: Replace with a recorded demo GIF -->
`[Demo GIF placeholder — docs/demo.gif not recorded yet]`

See [docs/example_report.md](docs/example_report.md) for an example output (generated with `python scripts/export_example.py`).

---

## REST API

| Endpoint | Purpose |
|---|---|
| `POST /api/research/` | Start a run with `{"topic": "..."}` (optional `"refresh": true`). Returns `202` + `thread_id`, or `200` with `from_cache: true` on cache hit. |
| `GET /api/research/` | List caller's runs newest first (`thread_id`, `topic`, `status`, `created_at`, `usage`). Only active when `REQUIRE_AUTH=true` (`404` otherwise). |
| `GET /api/research/<id>/` | Status (`queued`, `running`, `awaiting_review`, `approved`, `blocked`, `failed`) + `usage` when available. |
| `POST /api/research/<id>/review/` | `{"action": "approve"}` or `{"action": "reject", "feedback": "..."}`. Guarded by an atomic Redis lock (`cache.add`). |
| `POST /api/research/<id>/retry/` | Retry a `failed` run from its last checkpoint (or restart from the stored topic if no checkpoint exists). Returns `409` if not failed. |

```mermaid
sequenceDiagram
    participant C as Client
    participant A as Django API
    participant R as Redis
    participant W as Celery worker
    participant G as LangGraph + Postgres

    C->>A: POST /api/research/ with topic
    alt Topic cache hit (and refresh != true)
        A-->>C: 200 approved + from_cache=true
    else Cache miss or refresh=true
        A->>R: enqueue run_research
        A-->>C: 202 + thread_id
        R->>W: deliver task
        W->>G: invoke graph (thread_id)
        G-->>W: pauses at human gate
        C->>A: GET /api/research/{id}/
        A->>G: read checkpoint
        A-->>C: awaiting_review + draft + usage
        C->>A: POST /review/ approve or reject
        A->>R: acquire lock + enqueue resume_research
        R->>W: deliver task
        W->>G: resume with decision
        G-->>W: finished, or back to the gate
        C->>A: GET /api/research/{id}/
        A-->>C: approved + report + usage
    end
```

---

## Authentication, Throttling, Caching, and Cost Tracking

- **Authentication & Ownership (`REQUIRE_AUTH`)**: Set `REQUIRE_AUTH=true` to require DRF `TokenAuthentication` (`Authorization: Token <key>`) on all `/api/research/` endpoints. Runs are owner-scoped; accessing another user's `thread_id` returns `404` (not `403`). Issue tokens with:
  ```bash
  python manage.py issue_token <username>
  ```
- **Throttling**: Anonymous `POST /api/research/` requests are throttled by IP (`THROTTLE_ANON_RATE`, default `5/hour`), and authenticated requests by user (`THROTTLE_USER_RATE`, default `20/hour`). Cache hits still count toward the throttle.
- **Report Caching**: Approved reports are cached under a SHA-256 key of the lowercased, whitespace-collapsed topic for `REPORT_CACHE_TTL` seconds (default `86400` / 24h). Pass `"refresh": true` to bypass the cache.
- **Token & Cost Tracking**: A thread-safe `UsageCallback` aggregates `input_tokens` and `output_tokens` across all LLM calls (including parallel `batch` calls) and accumulates them on `ResearchRun` across resume tasks. Estimated cost is computed from `OPENAI_INPUT_USD_PER_MTOK` and `OPENAI_OUTPUT_USD_PER_MTOK` (verify `.env.example` defaults against current OpenAI pricing). `tavily_searches` records the number of subtasks.

---

## Agents and nodes

| Node | Type | Responsibility |
|---|---|---|
| `input_guard` | Guard | Checks topic length and prompt-injection patterns, then asks an LLM whether it is a legitimate research topic. |
| `orchestrator` | LLM | Splits the topic into 4–6 distinct, searchable subtasks. |
| `researcher` x N | Tool | One Tavily search per subtask, run in parallel with LangGraph `Send`. |
| `analyst` | LLM | Extracts up to 8 atomic claims per subtask in parallel (`batch`), dropping any claim whose URL was not retrieved for that subtask. |
| `writer` | LLM | Writes sections and the executive summary in parallel (`batch`) from deduped claims. Uses a single-call rewrite path for human feedback. |
| `fact_checker` | LLM | Splits the draft on `## ` headings and checks each section in parallel against only the sources it cites. |
| `reviser` | LLM | Rewrites only flagged sentences and patches them in; refuses empty deletions and stops if no patch lands. |
| `output_guard` | Guard | Validates citation numbers, strips URLs before PII scanning, rebuilds `## References` in code, and attaches warnings. |
| `human_gate` | Human | Pauses with `interrupt()`, surfaces draft/warnings/issues, and resumes on approve or reject. |

---

## Getting started

### Option 1: Docker Compose (recommended)

```bash
git clone https://github.com/NikhilAmbure/Agentic-Research-Assistant.git
cd Agentic-Research-Assistant
cp .env.example .env   # fill in OPENAI_API_KEY and TAVILY_API_KEY
docker compose up --build
```

Then open `http://localhost:8000/demo/`.

### Option 2: Local Python environment (without Docker)

Requires local Postgres and Redis instances running.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY, TAVILY_API_KEY, DATABASE_URL, CHECKPOINT_DB_URI
python manage.py migrate
python manage.py runserver
```

In a second terminal, start the Celery worker:

```bash
celery -A Agentic_Research_Assistant worker --loglevel=info
```

Or run the graph directly in the terminal with `MemorySaver`:

```bash
python test.py
```

---

## Testing, Eval, and Benchmarks

- **Unit, integration, and API tests** (mocked LLMs/Tavily, no network calls):
  ```bash
  pip install -r requirements-dev.txt
  pytest -v
  ```
- **Fact-checker eval** (requires a real `OPENAI_API_KEY`; not run in CI):
  ```bash
  python eval/run_checker_eval.py
  ```
  See [eval/RESULTS.md](eval/RESULTS.md) (currently: *not run yet*).
- **Latency benchmark** (requires real API keys):
  ```bash
  python scripts/benchmark.py --save
  ```
  See [docs/benchmarks.md](docs/benchmarks.md) (currently: *not run yet*; total runtime `[X]s`).

---

## LangSmith Tracing

LangSmith tracing is configured purely via environment variables (no code changes needed):

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=agentic-research-assistant
```

---

## Deployment

See [docs/DEPLOY.md](docs/DEPLOY.md) for step-by-step instructions to deploy `web`, `worker`, Postgres, and Redis to Railway.

---

## Roadmap

- [x] Multi-agent graph with parallel web research
- [x] Input, source, and output guardrails
- [x] Sentence-level fact-checking with a surgical revision loop
- [x] Human approval gate with feedback loop
- [x] REST API (DRF + Celery) with Postgres-backed checkpoints
- [x] Section-level parallel writing and checking to cut latency
- [x] Auth, throttling, report caching, token/cost tracking, retry/list endpoints, Docker, and CI

---

## Known limitations

- The fact-checker is an LLM, not ground truth. It verifies against the retrieved snippets, which are capped in length, not against the full web page.
- Sections are fact-checked independently in parallel, so cross-section contradictions are no longer checked.
- Claims that stay unresolved after the revision rounds are not hidden; they reach the human gate as warnings.
- Estimated costs depend on the configured per-million-token rates in `.env` and should be verified against current OpenAI pricing.
