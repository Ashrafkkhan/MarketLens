# MarketLens

MarketLens is a decision-support platform for Indian equity markets. It combines financial-news extraction, FinBERT sentiment, technical indicators, machine-learning forecasts, FAISS historical analogs, and grounded research summaries into a single analysis workflow.

> MarketLens is for research and experimentation. It is not investment advice.

## Features

- Extracts structured event data from NSE/BSE financial headlines
- Scores event sentiment with FinBERT
- Computes pre-event momentum, volatility, volume anomaly, and market-relative features
- Predicts 3-day abnormal return outperformance versus NIFTY 50 with a trained Model C pipeline
- Retrieves similar historical events from a local FAISS index
- Generates research memos with grounded, source-attributed context
- Provides an analyst chat backed by Groq, Gemini, Ollama, or a deterministic fallback
- Includes a Next.js dashboard, live event feed, API documentation, and local/offline fallbacks

## Screenshots

Project visuals are available in `MarketLens_Poster.jpeg`, `MarketLens_Architecture.svg`, and `MarketLens_Screens_Guide.docx`.

## Architecture

```text
RSS/news and market data
          |
          v
PostgreSQL + SQLAlchemy + Alembic
          |
          v
Event extraction + FinBERT sentiment
          |
          v
21-feature technical/model pipeline
          |
          v
Model C probability + FAISS historical analogs
          |
          v
FastAPI REST API ----------------> Next.js dashboard
          |
          v
Groq / Gemini / Ollama / deterministic synthesis
```

| Component | Technology |
|---|---|
| API | FastAPI, Pydantic, Uvicorn |
| Database | PostgreSQL, SQLAlchemy, Alembic |
| NLP | Qwen2.5-1.5B-Instruct, ProsusAI/FinBERT |
| ML | scikit-learn, XGBoost, joblib |
| Evidence engine | FAISS `IndexFlatIP`, `all-MiniLM-L6-v2`, PyArrow |
| LLM routing | Groq, Gemini, Ollama, deterministic fallback |
| Frontend | Next.js, React, Tailwind CSS, TypeScript |

## Repository layout

```text
MarketLens/
├── backend/
│   ├── api/            # FastAPI routes and response schemas
│   ├── intelligence/   # Agent orchestration and memo synthesis
│   ├── memory/         # Embeddings, FAISS index, and evidence retrieval
│   ├── ml/             # Dataset building and feature engineering
│   └── services/       # News ingestion, event extraction, and forecasts
├── database/           # SQLAlchemy models and database connection
├── alembic/            # Database migrations
├── frontend/           # Next.js dashboard
├── scripts/            # Data collection, training, and verification utilities
├── notebooks/          # Training and model-comparison notebooks
├── requirements.txt
├── .env.example
└── PROJECT_DOCS.md
```

## Prerequisites

- Python 3.10 or newer
- Node.js 20 or newer
- PostgreSQL 13 or newer
- npm
- Optional: Groq or Gemini API credentials
- Optional: [Ollama](https://ollama.com/) for local synthesis

## Backend setup

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create the local environment file:

```powershell
Copy-Item .env.example .env
```

Set `DATABASE_URL` in `.env`:

```dotenv
DATABASE_URL=postgresql+psycopg://postgres:your_password@localhost:5432/marketlens
```

Apply migrations:

```powershell
alembic upgrade head
```

Build the historical evidence index when data and event tables are populated:

```powershell
python scripts/build_vector_index.py
```

Start the API:

```powershell
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

- API root: `http://localhost:8000`
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- Health check: `http://localhost:8000/health`

## Frontend setup

In a separate terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`.

The frontend uses `http://localhost:8000/api/v1` by default. To use another backend, set a build-time environment variable:

```powershell
$env:NEXT_PUBLIC_API_URL="https://your-api.example.com/api/v1"
npm run dev
```

The frontend can display mock/offline data when the backend is unavailable.

## Environment variables

| Variable | Required | Purpose |
|---|---:|---|
| `DATABASE_URL` | Yes | PostgreSQL SQLAlchemy connection URL |
| `DB_POOL_SIZE` | No | SQLAlchemy pool size |
| `DB_MAX_OVERFLOW` | No | Additional database connections |
| `DB_POOL_TIMEOUT` | No | Connection pool timeout in seconds |
| `GROQ_API_KEY` | No | Enables Groq synthesis |
| `GROQ_MODEL` | No | Groq model; default: `openai/gpt-oss-20b` |
| `GEMINI_API_KEY` | No | Enables Gemini synthesis |
| `GEMINI_MODEL` | No | Gemini model override |
| `OLLAMA_BASE_URL` | No | Ollama server; default: `http://localhost:11434` |
| `OLLAMA_MODEL` | No | Ollama model; default: `qwen2.5:1.5b` |
| `NEXT_PUBLIC_API_URL` | No | Frontend backend URL |

## API endpoints

All intelligence endpoints are under `/api/v1`.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/analyze` | Run extraction, technical alignment, prediction, evidence, and synthesis |
| `POST` | `/api/v1/predict` | Run the Model C abnormal-return prediction only |
| `POST` | `/api/v1/evidence` | Retrieve FAISS historical analogs |
| `GET` | `/api/v1/events` | Fetch recently extracted events |
| `POST` | `/api/v1/price-forecast` | Generate a local stock-price forecast |
| `POST` | `/api/v1/chat` | Query the grounded analyst copilot |
| `GET` | `/api/v1/health` | Check database, FAISS, and model status |
| `GET` | `/health` | Public health-check alias |

Example:

```powershell
curl.exe -X POST "http://localhost:8000/api/v1/analyze" `
  -H "Content-Type: application/json" `
  -d '{\"headline\":\"TCS bags a $1.2B deal, revenue visibility strengthens\",\"body\":\"\",\"ticker\":\"TCS\",\"top_k\":20}'
```

## Data and model workflow

```powershell
# Collect and prepare market/news data
python scripts/collect_market_data.py
python scripts/collect_indices.py
python scripts/collect_news.py

# Extract event records
python scripts/extract_events.py

# Train and evaluate the abnormal-return classifier
python scripts/run_phase3_training.py

# Build the semantic evidence index
python scripts/build_vector_index.py
```

Run focused checks:

```powershell
python verify_setup.py
python scripts/test_prediction.py
python scripts/test_evidence_engine.py
python scripts/test_agent.py --headline "Infosys reports strong earnings" --ticker INFY
```

## Testing and linting

Backend tests:

```powershell
pytest
```

Frontend build and lint:

```powershell
cd frontend
npm run lint
npm run build
```

## Known limitations

- The 3-day news signal and 7-day price forecast answer different questions and can disagree.
- Local model inference can be slower on CPU-only machines.
- A small or stale FAISS index may reduce the quality and coverage of historical evidence.
- Analysis cache entries are local files; the dashboard does not require database persistence for that cache.
- Forecast and return estimates are probabilistic and may be wrong.
- This project is not a trading system or a substitute for licensed financial research.

