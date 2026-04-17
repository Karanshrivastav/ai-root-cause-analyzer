# 🔍 AI Root Cause Analyzer

> **Production-ready AI-powered root cause analysis engine for distributed systems.**  
> Combines log processing, statistical anomaly detection, and RAG-augmented LLM analysis to automatically diagnose production failures and suggest fixes.

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         AI Root Cause Analyzer                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                               │
│  ┌──────────────┐   ┌─────────────────────────────────────────────────────┐ │
│  │   Streamlit  │   │                FastAPI Backend                       │ │
│  │  Dashboard   │──▶│  POST /analyze    GET /incidents    GET /health      │ │
│  └──────────────┘   └──────────────────────┬────────────────────────────── ┘ │
│                                             │                                 │
│        ┌────────────────────────────────────▼──────────────────────────────┐ │
│        │                     Analyzer Service                               │ │
│        │                                                                    │ │
│        │  ① Ingest Logs        ② Process Logs        ③ Detect Anomalies  │ │
│        │  ┌──────────────┐    ┌────────────────┐    ┌──────────────────┐  │ │
│        │  │Elasticsearch │    │ Regex Filter   │    │ Z-score / Thresh │  │ │
│        │  │  (or paste)  │──▶ │ PII Masking    │    │ hold Detection   │  │ │
│        │  │ Mock Generator│    │ Deduplication  │    └─────────┬────────┘  │ │
│        │  └──────────────┘    └───────┬────────┘              │           │ │
│        │                              │                        │           │ │
│        │  ④ RAG Retrieval             │         ⑤ LLM Analysis            │ │
│        │  ┌──────────────┐            │        ┌────────────────────────┐  │ │
│        │  │  ChromaDB    │            └───────▶│   GPT-4o via LangChain │  │ │
│        │  │  (Vector DB) │──top-K────────────▶│   Structured JSON out  │  │ │
│        │  │  Embeddings  │  similar           └───────────┬────────────┘  │ │
│        │  └──────────────┘  incidents                     │               │ │
│        └───────────────────────────────────────────────── │ ──────────────┘ │
│                                                            ▼                 │
│                                                    AnalysisResponse          │
│                                              {root_cause, confidence,        │
│                                               evidence, suggested_fixes}     │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Component Summary

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **API Layer** | FastAPI + Uvicorn | REST API, request validation, routing |
| **Log Ingestion** | elasticsearch-py + Mock Generator | Fetch/generate log data |
| **Log Processing** | Regex + stdlib | Filter errors, mask PII, deduplicate |
| **Anomaly Detection** | NumPy (Z-score + thresholds) | Identify metric outliers |
| **Vector Store** | ChromaDB (local) | Persist and query past incident embeddings |
| **Embeddings** | OpenAI text-embedding-3-small | Dense vector representations |
| **LLM Analysis** | LangChain + GPT-4o | Root cause identification + fix suggestions |
| **Dashboard** | Streamlit | Browser-based UI for humans |
| **Observability** | structlog (JSON logs) | Structured production logging |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Docker + Docker Compose (for containerised run)
- OpenAI API key (`sk-…`)

---

### Option A — Local Python (Fastest)

```bash
# 1. Clone / unzip the project
cd ai-root-cause-analyzer

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-your-key-here

# 5. Populate the RAG knowledge base
python scripts/ingest_incidents.py

# 6. Start the API server
python -m uvicorn app.main:app --reload --port 8000

# 7. (Optional) Start the Streamlit dashboard in another terminal
streamlit run dashboard/app.py
```

Open **http://localhost:8000/docs** for the interactive API docs.  
Open **http://localhost:8501** for the Streamlit dashboard.

---

### Option B — Docker Compose

```bash
# 1. Copy and configure environment
cp .env.example .env
# Set OPENAI_API_KEY in .env

# 2. Build and start all services
docker-compose up --build -d

# 3. Check logs
docker-compose logs -f app

# 4. Populate the RAG store inside the container
docker-compose exec app python scripts/ingest_incidents.py

# 5. Verify
curl http://localhost:8000/api/v1/health | python -m json.tool
```

To also start Kibana (Elasticsearch UI):
```bash
docker-compose --profile observability up -d
# Kibana → http://localhost:5601
```

---

## 📡 API Reference

### `GET /api/v1/health`

Returns API and dependency health status.

```bash
curl http://localhost:8000/api/v1/health
```

```json
{
  "status": "ok",
  "version": "1.0.0",
  "environment": "development",
  "elasticsearch_reachable": false,
  "chromadb_reachable": true,
  "timestamp": "2024-05-01T10:00:00"
}
```

---

### `POST /api/v1/analyze`

**Main analysis endpoint.** Submit logs (and optional metrics) for root cause analysis.

#### Minimal Request

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "logs": "2024-05-01T10:03:00 ERROR [payment] DB connection timeout after 5000ms\n2024-05-01T10:03:01 CRITICAL [payment] Max retries exceeded – service unavailable\n2024-05-01T10:03:02 EXCEPTION [payment] java.lang.RuntimeException: Cannot connect to DB"
  }'
```

#### Full Request (with metrics)

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "logs": "2024-05-01T10:03:00 ERROR [payment] DB connection timeout...\n...",
    "metrics": [
      {"name": "db_pool_used_percent", "value": 100.0, "timestamp": "2024-05-01T10:03:00"},
      {"name": "cpu_usage_percent",    "value": 45.0,  "timestamp": "2024-05-01T10:03:00"}
    ],
    "service": "payment-service",
    "time_window_minutes": 30
  }'
```

#### Response

```json
{
  "analysis_id": "a3f7b2c1-...",
  "timestamp": "2024-05-01T10:03:05",
  "service": "payment-service",
  "filtered_log_lines": 3,
  "anomalies_detected": [
    {
      "metric_name": "db_pool_used_percent",
      "current_value": 100.0,
      "threshold": 90.0,
      "is_anomalous": true,
      "severity": "CRITICAL",
      "description": "db_pool_used_percent = 100.0 exceeds threshold 90.0 by 11.1%"
    }
  ],
  "similar_incidents": [
    {
      "incident": {
        "id": "inc-002",
        "title": "User Service — HikariCP Database Connection Pool Exhaustion",
        "root_cause": "Missing index on orders.user_id caused full table scans",
        "fix_applied": "Added composite index and increased pool size to 100",
        "severity": "HIGH",
        "tags": ["database", "connection-pool", "slow-query"]
      },
      "similarity_score": 0.891
    }
  ],
  "analysis": {
    "root_cause": "Database connection pool exhausted due to slow queries on unindexed table",
    "confidence": "HIGH",
    "evidence": "Log shows HikariPool timeout errors with 5000ms wait. DB pool metric at 100%. Pattern matches past incident inc-002 (89% similarity).",
    "suggested_fixes": [
      "Add index on the high-cardinality foreign key columns causing table scans",
      "Increase HikariCP connection pool size from 50 to 100 as immediate mitigation",
      "Set query timeout to 10s to prevent connection starvation",
      "Add slow-query monitoring with alerts at 5s threshold"
    ]
  },
  "processing_time_ms": 2340.5,
  "model_used": "gpt-4o"
}
```

---

### `POST /api/v1/analyze/demo`

Run analysis on a built-in failure scenario (no real logs required).

```bash
# Available scenarios: oom_kill, db_connection_pool, disk_full, cpu_spike, network_partition
curl -X POST "http://localhost:8000/api/v1/analyze/demo?scenario=oom_kill"
```

---

### `GET /api/v1/incidents`

List all incidents in the RAG knowledge base.

```bash
curl http://localhost:8000/api/v1/incidents
```

---

### `POST /api/v1/incidents`

Add a new past incident to the knowledge base.

```bash
curl -X POST http://localhost:8000/api/v1/incidents \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Redis Connection Limit Exceeded",
    "description": "API gateway returned 503 when Redis connection limit was hit",
    "root_cause": "Thundering herd of 10k concurrent connections exhausted Redis limit",
    "fix_applied": "Upgraded Redis instance and added circuit breaker",
    "service": "api-gateway",
    "severity": "HIGH",
    "tags": ["redis", "connection-limit", "circuit-breaker"]
  }'
```

---

## 🧪 Running Tests

```bash
# All tests
pytest

# With coverage report
pytest --cov=app --cov=analyzer --cov=rag --cov-report=html

# Specific test file
pytest tests/test_log_processor.py -v

# Exclude integration tests (no external services needed)
pytest -m "not integration"
```

Test coverage includes:
- ✅ Log parsing, filtering, deduplication, truncation
- ✅ PII masking (IP, email, JWT, AWS keys, passwords, SSN)
- ✅ Threshold and Z-score anomaly detection
- ✅ Mock log/metric generator
- ✅ FastAPI endpoints (mocked LLM and vector store)

---

## 📁 Project Structure

```
ai-root-cause-analyzer/
├── app/
│   ├── main.py                   # FastAPI app factory + lifespan
│   ├── api/
│   │   └── routes.py             # All API route handlers
│   ├── core/
│   │   ├── config.py             # Pydantic Settings (env-based config)
│   │   └── logging.py            # Structured logging (structlog)
│   ├── ingestion/
│   │   ├── elasticsearch_client.py  # Async ES/OpenSearch client
│   │   └── mock_log_generator.py    # Realistic failure log generator
│   ├── models/
│   │   └── schemas.py            # All Pydantic request/response models
│   ├── services/
│   │   ├── analyzer_service.py   # Main pipeline orchestrator
│   │   └── incident_service.py   # CRUD for RAG knowledge base
│   └── utils/
│       ├── log_processor.py      # Parse, filter, dedupe, summarise logs
│       └── pii_masker.py         # Regex-based PII masking
│
├── analyzer/
│   ├── anomaly_detector.py       # Z-score + threshold anomaly detection
│   ├── llm_engine.py             # LangChain + GPT-4o integration
│   └── prompt_builder.py         # Structured analysis prompt construction
│
├── rag/
│   ├── embeddings.py             # OpenAI embedding service
│   ├── retriever.py              # Semantic similarity retrieval
│   └── vector_store.py           # ChromaDB wrapper (store + query)
│
├── dashboard/
│   └── app.py                    # Streamlit UI
│
├── scripts/
│   ├── ingest_incidents.py       # CLI: populate ChromaDB from JSON
│   └── generate_mock_logs.py     # CLI: preview failure scenarios
│
├── data/
│   └── sample_incidents.json     # 10 realistic past incidents for seeding
│
├── tests/
│   ├── conftest.py               # Shared fixtures + env setup
│   ├── test_log_processor.py
│   ├── test_anomaly_detector.py
│   ├── test_pii_masker.py
│   ├── test_mock_generator.py
│   └── test_api.py               # FastAPI endpoint tests (mocked)
│
├── .env.example                  # Configuration template
├── requirements.txt
├── Dockerfile                    # Multi-stage production image
├── docker-compose.yml            # Full stack (App + ES + Kibana + Dashboard)
├── pytest.ini
└── README.md
```

---

## ⚙️ Configuration

All configuration is via environment variables (`.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | **Required.** Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o` | LLM model to use |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `ELASTICSEARCH_URL` | `http://localhost:9200` | Elasticsearch endpoint |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | ChromaDB storage path |
| `RAG_TOP_K` | `5` | Number of similar incidents to retrieve |
| `LOG_MAX_LINES` | `500` | Max log lines passed to LLM |
| `ANOMALY_CPU_THRESHOLD` | `90.0` | CPU % alert threshold |
| `ANOMALY_MEMORY_THRESHOLD` | `85.0` | Memory % alert threshold |
| `APP_ENV` | `development` | `development` \| `staging` \| `production` |

See `.env.example` for the full list.

---

## 🖼️ Screenshots

### Dashboard — Analyze Page
```
[ Screenshot: paste logs into text area, click Analyze button ]
[ Results show: Root Cause card, Evidence box, Fixes list, Anomalies, Similar Incidents ]
```

### Dashboard — Demo Scenarios
```
[ Screenshot: dropdown to select scenario, click Run Demo, see instant results ]
```

### Dashboard — Knowledge Base
```
[ Screenshot: table of past incidents with severity badges and tags ]
```

### API Docs (Swagger UI)
```
[ Screenshot: FastAPI /docs showing all endpoints with request/response schemas ]
```

---

## 🔮 Future Improvements

### Short-term
- [ ] **Prometheus metrics ingestion** — scrape `/metrics` endpoints directly
- [ ] **Streaming responses** — stream LLM output via Server-Sent Events
- [ ] **Webhook alerts** — post analysis results to PagerDuty / Slack
- [ ] **Authentication** — API key or OAuth2 for the REST API

### Medium-term
- [ ] **Multi-LLM support** — Anthropic Claude, Azure OpenAI, local Ollama
- [ ] **Feedback loop** — mark analyses as correct/incorrect to improve retrieval
- [ ] **Kubernetes operator** — CRD that triggers analysis on pod crash events
- [ ] **Grafana plugin** — embed analysis panel in existing dashboards

### Long-term
- [ ] **Agentic remediation** — auto-execute approved fixes via runbook automation
- [ ] **Trend analysis** — correlate recurring incidents and suggest systemic fixes
- [ ] **Multi-language log support** — structured parsing for Java, Go, Node.js log formats
- [ ] **Fine-tuned model** — domain-specific model trained on your incident corpus

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feat/my-feature`)
3. Add tests for new functionality
4. Ensure all tests pass (`pytest`)
5. Submit a pull request

---

## 📄 License

MIT License — see `LICENSE` for details.