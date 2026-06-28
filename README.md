<div align="center">

# 🧠 Autonomous Multi-Agent Research & Synthesis Engine

### *Where AI agents argue, verify, and synthesize — so you don't have to.*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_Store-DC382D?style=for-the-badge&logo=qdrant&logoColor=white)](https://qdrant.tech)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

<br/>

<img src="https://img.shields.io/badge/Status-Production_Grade-brightgreen?style=flat-square" alt="Status" />
<img src="https://img.shields.io/badge/Architecture-Multi--Agent_Graph-blueviolet?style=flat-square" alt="Architecture" />
<img src="https://img.shields.io/badge/Fact_Checking-Ground_Truth_Verified-ff6b6b?style=flat-square" alt="Fact Checking" />

---

**A production-grade, multi-agent AI system that conducts deep research, runs adversarial fact-checking through recursive debate loops, and generates publication-ready reports with full source provenance — all orchestrated as a stateful computation graph.**

[🚀 Quick Start](#-quick-start) · [🏗️ Architecture](#️-architecture) · [🔥 Features](#-key-features) · [📡 API Reference](#-api-reference) · [🐳 Deployment](#-deployment) · [🧪 Testing](#-testing)

</div>

---

## ⚡ Why This Exists

Traditional RAG systems retrieve and regurgitate. This engine **thinks critically**.

Every claim is challenged by an adversarial critic. Disputed findings enter a recursive debate loop. Source quotes are verified against live documents using fuzzy matching. Only when the evidence survives scrutiny does it reach the final report — and even then, a human arbiter can intervene at any point.

> **The result:** Research reports you can actually trust, with a full provenance trail from claim → source → verification → synthesis.

---

## 🏗️ Architecture

The system is modeled as a **recursive state graph** using LangGraph, with five specialized agent nodes and a human-in-the-loop gate:

```mermaid
graph TD
    START((🟢 START)) --> R["🔬 Researcher Node<br/><i>Multi-source deep search</i>"]
    
    R --> C["🔍 Critic Node<br/><i>Adversarial peer review</i>"]
    
    C -->|"⚠️ High Severity<br/>Challenges"| D["⚔️ Debater Node<br/><i>Recursive defense</i>"]
    C -->|"✅ No Major Issues"| F["✔️ Fact Checker Node<br/><i>Ground-truth verification</i>"]
    
    D -->|"🔄 Response Ready"| C
    D -->|"🛑 Max Rounds (3)"| H["👤 Human Gate<br/><i>Manual intervention</i>"]
    
    F -->|"✅ All Verified"| S["📝 Synthesizer Node<br/><i>Publication-grade report</i>"]
    F -->|"❌ Low Confidence"| H
    
    H -->|"🔁 Rejected + Feedback"| R
    H -->|"✅ Approved"| S
    
    S --> END((🔴 END))

    style START fill:#00C853,stroke:#00C853,color:#fff
    style END fill:#FF1744,stroke:#FF1744,color:#fff
    style R fill:#2196F3,stroke:#1565C0,color:#fff
    style C fill:#FF9800,stroke:#E65100,color:#fff
    style D fill:#F44336,stroke:#B71C1C,color:#fff
    style F fill:#4CAF50,stroke:#2E7D32,color:#fff
    style H fill:#9C27B0,stroke:#6A1B9A,color:#fff
    style S fill:#00BCD4,stroke:#006064,color:#fff
```

### 📦 Project Structure

```
research-engine/
├── app/
│   ├── agents/                  # 🤖 Autonomous agent nodes
│   │   ├── base.py              #    OpenTelemetry-instrumented base class
│   │   ├── researcher.py        #    Multi-source search + claim extraction
│   │   ├── critic.py            #    Adversarial review + debate orchestration
│   │   ├── fact_checker.py      #    Ground-truth quote verification
│   │   └── synthesizer.py       #    Jinja2-templated report generation
│   ├── api/                     # 🌐 FastAPI REST + WebSocket layer
│   │   ├── main.py              #    App entrypoint with Qdrant lifespan
│   │   ├── routes.py            #    Research, status, approval endpoints
│   │   └── websocket.py         #    Real-time progress streaming
│   ├── core/                    # ⚙️ Engine internals
│   │   ├── config.py            #    Pydantic v2 fail-fast settings
│   │   ├── graph.py             #    LangGraph state machine builder
│   │   ├── llm.py               #    Multi-provider LLM abstraction
│   │   └── state.py             #    Typed state schemas
│   ├── tools/                   # 🔧 External integrations
│   │   ├── search.py            #    Tavily + arXiv search adapters
│   │   ├── vector_store.py      #    Qdrant semantic storage
│   │   └── verifier.py          #    HTTP quote verification (rapidfuzz)
│   ├── templates/               # 📄 Report templates
│   │   └── report.md.j2         #    Jinja2 markdown report template
│   └── tests/                   # 🧪 Comprehensive test suite
│       ├── conftest.py          #    Shared fixtures + mocks
│       ├── test_agents.py       #    Agent unit tests
│       ├── test_api.py          #    API endpoint tests
│       ├── test_api_integration.py  # Integration tests (Qdrant)
│       ├── test_graph.py        #    Graph compilation tests
│       ├── test_graph_extended.py   # Extended routing tests
│       └── test_search.py       #    Search tool tests
├── Dockerfile                   # 🐳 Multi-stage production build
├── docker-compose.yml           # 🐳 Full-stack deployment
├── docker-compose.test.yml      # 🧪 Isolated test infrastructure
├── Makefile                     # ⚡ Developer shortcuts
├── pyproject.toml               # 📦 Poetry dependency management
└── README.md                    # 📖 You are here
```

---

## 🔥 Key Features

### 🤖 Multi-Agent Orchestration
Five specialized AI agents work in concert through a LangGraph state machine:
- **Researcher** — Breaks queries into sub-questions, runs concurrent Tavily + arXiv searches, extracts structured claims with confidence scores
- **Critic** — Adversarial peer reviewer that identifies logical fallacies, unsupported claims, missing counter-evidence, and source bias
- **Debater** — Defends challenged claims in a recursive debate loop (max 3 rounds before human escalation)
- **Fact Checker** — Fetches source URLs over HTTP and uses fuzzy string matching (`rapidfuzz`) to verify quoted text exists in origin documents
- **Synthesizer** — Generates publication-grade markdown reports via Jinja2 templates with full source citations

### ⚔️ Adversarial Debate Loop
Claims don't just get a pass — they get challenged:
```
Researcher → Critic finds flaw (severity > 0.7) → Debater defends →
Critic re-evaluates → [Loop up to 3 rounds] → Human Gate if unresolved
```

### ✔️ Ground-Truth Source Verification
The `FactChecker` doesn't just trust URLs — it **visits them**:
1. Fetches the source document over HTTP
2. Extracts the quoted text from research artifacts
3. Uses `rapidfuzz.partial_ratio` (threshold: 80%) to verify the quote actually appears in the document
4. Drops confidence to `0.0` for fabricated quotes, triggering human review

### 👤 Human-in-the-Loop
Execution pauses deterministically via LangGraph's `MemorySaver` checkpoint system when:
- Debate reaches maximum rounds (3) without resolution
- Any artifact has confidence score < 0.8
- The human can **approve** (proceed to synthesis) or **reject with feedback** (restart research loop)

### 🔌 Multi-Provider LLM Support
Swap between OpenAI and Anthropic with a single environment variable:

| Provider | Supported Models |
|----------|-----------------|
| OpenAI | `gpt-4o`, `gpt-4o-mini` |
| Anthropic | `claude-3-5-sonnet-20241022`, `claude-3-opus-20240229` |

### 📡 Real-Time Streaming
WebSocket endpoint provides live updates as the research graph progresses through phases:
```
ws://localhost:8000/ws/research/{run_id}
```

### 🔎 Semantic Artifact Storage
All research artifacts are embedded and stored in Qdrant for semantic retrieval:
- OpenAI `ada-002` embeddings in production
- Cosine similarity search
- Automatic collection initialization on startup

### 🛡️ Fail-Fast Type Safety
Strict Pydantic v2 schemas enforce contracts everywhere:
- Agent state transitions
- LLM structured output generation
- Environment configuration validation at startup
- API request/response models

### 📊 Observability
OpenTelemetry integration provides distributed tracing across all agent executions:
- Per-agent span tracking
- Latency measurement
- Exception recording with stack traces

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- [Poetry](https://python-poetry.org/) for dependency management
- An LLM API key (OpenAI or Anthropic)
- A search API key ([Tavily](https://tavily.com/) or [Serper](https://serper.dev/))

### 1. Install Dependencies
```bash
poetry install
```

### 2. Configure Environment
Create a `.env` file in the project root:
```env
# LLM Configuration (required)
LLM_PROVIDER=openai          # or "anthropic"
LLM_MODEL=gpt-4o             # see supported models table
LLM_API_KEY=sk-...

# Search Configuration (at least one required)
TAVILY_API_KEY=tvly-...
# SERPER_API_KEY=...          # alternative search provider

# Infrastructure (optional - defaults shown)
QDRANT_LOCATION=localhost:6333
REDIS_URL=                    # optional: persistent checkpointing
ENVIRONMENT=production        # "test" for mocked dependencies
```

### 3. Launch the API
```bash
make run
# → Uvicorn running on http://localhost:8000
```

### 4. Start Your First Research
```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the latest advances in quantum error correction?", "depth": 2}'
```

---

## 📡 API Reference

### `POST /research`
Start a new research run.

**Request Body:**
```json
{
  "query": "Your research question",
  "depth": 2,
  "require_human_gate": false
}
```

**Response:**
```json
{
  "run_id": "uuid-v4",
  "status": "started",
  "estimated_time": 60
}
```

---

### `GET /research/{run_id}/status`
Check the current phase and progress.

**Response:**
```json
{
  "status": "running",
  "current_phase": "critique",
  "artifacts_count": 5,
  "debate_rounds": 1
}
```

---

### `GET /research/{run_id}/report`
Retrieve the final synthesized report (available when phase = `complete`).

**Response:**
```json
{
  "report": "# Research Report: ...",
  "provenance_graph": {"claim_1": ["artifact_a", "artifact_b"]},
  "debate_log": [...],
  "artifacts": [...]
}
```

---

### `POST /research/{run_id}/approve`
Approve or reject research at the human gate.

**Request Body:**
```json
{
  "decision": "rejected",
  "feedback": "The claim about quantum supremacy needs a more recent source."
}
```

---

### `WS /ws/research/{run_id}`
Real-time WebSocket stream of agent phase transitions.

---

### `GET /health`
Health check endpoint.

---

## 🐳 Deployment

### Docker Compose (Recommended)
Spin up the full stack — API server + Qdrant vector database:
```bash
docker-compose up --build -d
```

This provisions:
- **API** on port `8000` (multi-stage Python 3.11 slim build)
- **Qdrant** on port `6333` with persistent volume storage

### Production Considerations
- Set `REDIS_URL` for persistent graph checkpointing across restarts
- Configure OpenTelemetry exporters for production observability
- Use Docker secrets or a vault for `LLM_API_KEY` management
- Scale behind a reverse proxy (nginx/Traefik) for WebSocket support

---

## 🧪 Testing

### Unit Tests (Fast, Mocked)
```bash
make test
```
Runs fully mocked tests with in-memory Qdrant and `MockSearchTool`:
- Agent behavior validation
- Graph compilation and routing
- API endpoint contracts

### Integration Tests (Real Qdrant)
```bash
make test-integration
```
Spins up a temporary Qdrant container on port `6334`, runs the full test suite, then tears down:
```yaml
# docker-compose.test.yml
qdrant-test:
  image: qdrant/qdrant:latest
  ports: ["6334:6333"]
```

---

## 🧠 Design Philosophy & Trade-offs

### Debate Subgraphs and State Expansion
Initially, `current_phase` strictly mapped to top-level concepts (`research`, `critique`, `fact_check`, `synthesize`, `human_gate`). Introducing the recursive debate dynamic necessitated adding a `debate` phase and a dedicated `debate_log` field to pass conversation context backward and forward between the Critic and Researcher cleanly without polluting `artifacts`.

### Fail-Fast Config vs. Test Isolation
Using Pydantic's `BaseSettings` for early failure during startup ensures no silent crashes occur in production. However, `import` statements evaluating settings globally break module-level test collections unless environmental mocks are carefully placed or variables are actively lazy-loaded inside dependencies (e.g., dynamically calling `build_research_graph` inside route endpoints).

### Mocking HTTP in Async Context
Mocking `httpx.AsyncClient` calls required carefully stubbing LangChain tool calls and isolating `httpx` redirects to prevent local blocking test suites. The `respx` library is used for this purpose.

### Immutable State Transitions
Every agent returns a **new** `ResearchState` instance rather than mutating the existing one. This makes graph replay, checkpointing, and debugging straightforward — every state snapshot is a complete, serializable point-in-time record.

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Orchestration** | LangGraph | Stateful agent graph with conditional edges |
| **API** | FastAPI + Uvicorn | Async REST + WebSocket endpoints |
| **LLM** | LangChain (OpenAI/Anthropic) | Structured generation with type safety |
| **Vector DB** | Qdrant | Semantic artifact storage & retrieval |
| **Search** | Tavily + arXiv | Web + academic paper search |
| **Verification** | httpx + rapidfuzz | Ground-truth quote verification |
| **Templates** | Jinja2 | Publication-grade report generation |
| **Schemas** | Pydantic v2 | Fail-fast validation everywhere |
| **Observability** | OpenTelemetry | Distributed tracing & metrics |
| **Checkpointing** | MemorySaver / Redis | Graph state persistence |
| **Testing** | pytest + pytest-asyncio + respx | Async-first test suite |
| **Packaging** | Poetry | Dependency management |
| **Container** | Docker (multi-stage) | Production-ready deployment |

---

## 📜 License

This project is open source under the [MIT License](LICENSE).

---

<div align="center">

**Built with 🔬 rigor and ⚔️ adversarial thinking.**

*Because research without verification is just expensive autocomplete.*

</div>
