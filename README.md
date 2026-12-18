# Agentic AI Medical Research Assistant 🧬

A full-stack, multi-agent biomedical research assistant that searches PubMed/PMC, ranks clinical evidence, indexes papers in an ephemeral per-job FAISS vector store, synthesizes structured clinical findings with Google Gemini, verifies claims against source literature, and evaluates output quality locally.

## 🏗️ Architecture

### Backend ([backend/server.py](backend/server.py), [backend/auth.py](backend/auth.py), [backend/database.py](backend/database.py))
- **FastAPI REST API** with `/health`, rate-limited research job submission (`10/minute` via `slowapi`), and background task execution.
- **Multi-Tenant Authentication**: `pbkdf2_sha256` password hashing + `HS256` JWT Bearer authentication (with optional `X-API-Key` dev fallback when no Bearer token is provided).
- **SQLite Persistence (WAL Mode)**: Stores users, task progress, reports, retrieved papers, personal research notes, evaluation metrics, token usage, and estimated cost—strictly scoped by `user_id`.

### Multi-Agent LangGraph Pipeline ([main.py](main.py))
1. **Planner Agent** ([agents/planner_agent.py](agents/planner_agent.py)): Breaks the user's medical query into 3–4 actionable research subtasks.
2. **PubMed & PMC Fetcher** ([agents/pubmed_agent.py](agents/pubmed_agent.py)): Queries NCBI E-utilities (`esearch` / `efetch`) for up to 10 papers, preserves inline XML formatting and `MedlineDate` years, and fetches bounded open-access PMC full-text excerpts when available.
3. **Evidence Classifier Agent** ([agents/evidence_agent.py](agents/evidence_agent.py)): Classifies each paper into `Randomized Clinical Trial`, `Meta Analysis`, `Cohort Study`, `Case Study`, `Review`, or `Other`.
4. **RAG Retriever** ([retrieval/](retrieval/)):
   - **Embeddings** ([retrieval/embedding_model.py](retrieval/embedding_model.py)): Uses process-cached local `BAAI/bge-small-en-v1.5` (`HuggingFaceEmbeddings`, 384-dim normalized vectors) with `ResilientEmbeddings` automatic fallback if a remote Hugging Face Inference endpoint fails.
   - **Ephemeral FAISS Store** ([retrieval/faiss_store.py](retrieval/faiss_store.py), [retrieval/retriever.py](retrieval/retriever.py)): Deduplicates by `pmid`, indexes per-job documents in memory, retrieves `top_k=3` papers, and filters by normalized similarity (`1.0 / (1.0 + L2_distance) >= 0.35`).
5. **Analysis Agent** ([agents/analysis_agent.py](agents/analysis_agent.py)): Distills **Core Findings**, **Common Symptoms**, and **Treatment Details** (methods, efficacy, side effects).
6. **Report Agent** ([agents/report_agent.py](agents/report_agent.py)): Compiles the structured Markdown report with PubMed citations.
7. **Medical Safety Verifier** ([agents/verifier_agent.py](agents/verifier_agent.py)): Cross-references report claims against retrieved abstracts and appends a **Medical Verification & Safety Seal**.

### LLM & Evaluation
- **LLM Utility** ([agents/llm_utils.py](agents/llm_utils.py)): Uses `models/gemini-3-flash-preview` (with automatic fallback to `models/gemini-2.5-flash` and `models/gemini-3.1-flash-lite-preview`), `tenacity` retries, content-block normalization, and real token/cost tracking.
- **Local Semantic Evaluation** ([evaluation/local_eval.py](evaluation/local_eval.py)): Computes `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`, and `ground_truth_relevancy` using embedding cosine similarity and Jaccard overlap, with a lexical fallback.

### Frontend ([frontend/app.py](frontend/app.py))
- **Streamlit Dashboard**: Dedicated Login/Register flows, New Research workspace with live phase polling, Plotly evaluation charts, token/cost observability, and a Personal Research History workspace with notes, deletion, and user-scoped diagnostics.

---

## 🚀 Running Locally with `uv`

1. **Install dependencies**:
   ```bash
   uv sync
   ```
2. **Configure environment variables** (in `.env` or shell):
   ```powershell
   # Required for Gemini LLM agents
   $env:GEMINI_API_KEY="your_gemini_api_key"

   # Optional overrides
   $env:API_KEY="med-rag-dev-key-2026"
   $env:JWT_SECRET="your-jwt-secret"
   $env:BACKEND_URL="http://localhost:8000"
   ```
   *Note: Local `BAAI/bge-small-en-v1.5` embeddings run 100% free on CPU without requiring a Hugging Face token.*

3. **Start Backend & Frontend** (in two terminals):
   ```bash
   # Terminal 1: FastAPI backend
   uv run uvicorn backend.server:app --host 0.0.0.0 --port 8000

   # Terminal 2: Streamlit frontend
   uv run streamlit run frontend/app.py
   ```
   Open `http://localhost:8501` in your browser (API docs at `http://localhost:8000/docs`).

---

## 🧪 Running Tests & Benchmark Evaluation

```bash
# Run unit and integration tests
uv run pytest -v

# Run local RAG benchmark across 15 clinical queries
uv run python evaluation/local_eval.py
```

---

## 🐳 Docker & Render Deployment

### Docker (Dual-Service Container)
```bash
docker build -t medical-assistant .
docker run -p 8000:8000 -p 8501:8501 -e GEMINI_API_KEY=your_gemini_key medical-assistant
```

### Render ([render.yaml](render.yaml))
Configured as two web services (`medical-research-backend` and `medical-research-frontend`) using `pip install -r requirements.txt`. Set `GEMINI_API_KEY` (and optionally `JWT_SECRET` / `API_KEY`) in the Render backend environment.
