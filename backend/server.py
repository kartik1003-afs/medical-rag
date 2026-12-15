import os
import sys
import uuid
import sqlite3
import logging
from contextlib import asynccontextmanager
from typing import Optional
from dotenv import load_dotenv
from fastapi import FastAPI, BackgroundTasks, HTTPException, Depends, Security, Request
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

# Ensure project root is on sys.path and load project .env reliably
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
load_dotenv()

from backend.database import (
    init_db, create_task, update_task_status, update_task_result, get_task,
    get_all_tasks, delete_task, update_task_notes, get_system_stats,
    create_user, get_user_by_username,
)
from backend.auth import (
    hash_password, verify_password, create_access_token, get_current_user, security,
)
from agents.llm_utils import resolve_gemini_key
from main import build_graph
from evaluation.local_eval import evaluate_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("medical_research_backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    logger.info("Database initialized successfully.")
    yield


limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="Medical Research Assistant API", version="1.0.0", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

API_KEY = os.getenv("API_KEY", "med-rag-dev-key-2026")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def resolve_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    api_key: Optional[str] = Security(api_key_header),
) -> dict:
    """Unified Authentication & Authorization dependency.

    Validates Bearer JWT strictly when provided; falls back to X-API-Key only when
    no Bearer token is supplied.
    """
    if credentials and credentials.credentials:
        return get_current_user(credentials)
    if api_key and api_key == API_KEY:
        return {"id": "dev_admin", "username": "dev_admin"}
    raise HTTPException(
        status_code=401,
        detail="Unauthorized: Authentication required via Bearer JWT token or X-API-Key header.",
    )


allowed_origins = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=4, max_length=100)


class UserLoginRequest(BaseModel):
    username: str
    password: str


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500, description="Research query string (3 to 500 characters)")
    hf_token: Optional[str] = None
    gemini_key: Optional[str] = None


class NotesRequest(BaseModel):
    notes: str = Field(..., max_length=5000)


@app.get("/health")
def health_check():
    """Lightweight health check endpoint."""
    return {"status": "ok"}


@app.post("/api/auth/register")
def register(payload: UserRegisterRequest):
    """Register a new user and return a JWT access token."""
    username_clean = payload.username.strip()
    if len(username_clean) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 non-whitespace characters.")

    existing = get_user_by_username(username_clean)
    if existing:
        raise HTTPException(status_code=400, detail="Username already exists. Please choose a different username.")

    user_id = str(uuid.uuid4())
    pw_hash = hash_password(payload.password)
    try:
        user = create_user(user_id, username_clean, pw_hash)
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=400, detail="Username already exists. Please choose a different username.")

    token = create_access_token({"sub": user["id"], "username": user["username"]})
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": user["id"], "username": user["username"]},
    }


@app.post("/api/auth/login")
def login(payload: UserLoginRequest):
    """Authenticate user credentials and return a JWT access token."""
    username_clean = payload.username.strip()
    user = get_user_by_username(username_clean)
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    token = create_access_token({"sub": user["id"], "username": user["username"]})
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": user["id"], "username": user["username"]},
    }


@app.get("/api/auth/me")
def get_me(user: dict = Depends(resolve_user)):
    """Return the authenticated user details."""
    return user


def run_agent_pipeline(task_id: str, query: str, hf_token: Optional[str], gemini_key: Optional[str]):
    """Background task to run the LangGraph pipeline with explicit parameters."""
    resolved_gemini_key = resolve_gemini_key(gemini_key)
    resolved_hf_token = (hf_token if hf_token is not None else os.getenv("HUGGINGFACEHUB_API_TOKEN", "")).strip() or None

    if not resolved_gemini_key:
        error_msg = "Missing Gemini API key."
        logger.error(f"[{task_id}] Failed: {error_msg}")
        update_task_result(task_id, status="FAILED", error_message=error_msg)
        return

    try:
        logger.info(f"[{task_id}] Building LangGraph workflow...")
        workflow = build_graph()

        logger.info(f"[{task_id}] Invoking LangGraph workflow...")
        final_state = workflow.invoke({
            "query": query,
            "task_id": task_id,
            "hf_token": resolved_hf_token,
            "gemini_key": resolved_gemini_key,
        })

        plan = final_state.get("plan", "")
        report = final_state.get("report", "")
        retrieved_papers = final_state.get("retrieved_papers", [])
        raw_papers = final_state.get("raw_papers", [])

        logger.info(f"[{task_id}] Running semantic evaluation metrics...")
        update_task_status(task_id, status="EVALUATING", progress_msg="Running evaluation metrics...")

        contexts = [p.get("abstract", "") for p in retrieved_papers if p.get("abstract")]
        analysis = final_state.get("analysis", "")
        ground_truth = "Clinical evidence synthesis for " + query

        metrics = evaluate_pipeline(query, analysis, contexts, ground_truth, hf_token=resolved_hf_token)

        token_usage = final_state.get("token_usage") or {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        prompt_tokens = int(token_usage.get("prompt_tokens", 0))
        completion_tokens = int(token_usage.get("completion_tokens", 0))
        # Gemini 2.5 Flash approximate pricing: $0.30/1M input, $2.50/1M output
        cost = round((prompt_tokens / 1_000_000) * 0.30 + (completion_tokens / 1_000_000) * 2.50, 6)

        logger.info(f"[{task_id}] Completed successfully.")
        update_task_result(
            task_id,
            status="COMPLETED",
            plan=plan,
            report=report,
            retrieved_papers=retrieved_papers,
            raw_papers=raw_papers,
            relationships=[],
            metrics=metrics,
            token_usage=token_usage,
            cost=cost,
        )

    except Exception as e:
        logger.exception(f"[{task_id}] Error during execution of task: {e}")
        update_task_result(task_id, status="FAILED", error_message=str(e))


@app.post("/api/research/submit")
@limiter.limit("10/minute")
def submit_research(
    request: Request,
    payload: ResearchRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(resolve_user),
):
    """Submit a research topic and run the agent pipeline bound to the authenticated user."""
    query_clean = payload.query.strip()
    if len(query_clean) < 3:
        raise HTTPException(status_code=400, detail="Query must be at least 3 non-whitespace characters.")

    task_id = str(uuid.uuid4())
    create_task(task_id, query_clean, user_id=user["id"])

    background_tasks.add_task(
        run_agent_pipeline,
        task_id,
        query_clean,
        payload.hf_token,
        payload.gemini_key,
    )

    return {"task_id": task_id, "status": "PENDING", "message": "Research job submitted successfully."}


@app.get("/api/research/status/{task_id}")
def get_research_status(task_id: str, user: dict = Depends(resolve_user)):
    """Return the details and progress of a research job, checking user ownership."""
    task = get_task(task_id, user_id=user["id"])
    if not task:
        raise HTTPException(status_code=404, detail="Task not found or access denied.")
    return task


@app.get("/api/research/history")
def get_research_history(user: dict = Depends(resolve_user)):
    """Return a list of research tasks scoped to the authenticated user."""
    return get_all_tasks(user_id=user["id"])


@app.delete("/api/research/delete/{task_id}")
def delete_research_task(task_id: str, user: dict = Depends(resolve_user)):
    """Delete a research task from the database if authorized as owner."""
    success = delete_task(task_id, user_id=user["id"])
    if not success:
        raise HTTPException(status_code=404, detail="Task not found or access denied.")
    return {"status": "SUCCESS", "message": f"Task {task_id} deleted successfully."}


@app.post("/api/research/notes/{task_id}")
def update_research_notes(task_id: str, payload: NotesRequest, user: dict = Depends(resolve_user)):
    """Save custom user-written research notes for a task if authorized as owner."""
    success = update_task_notes(task_id, payload.notes, user_id=user["id"])
    if not success:
        raise HTTPException(status_code=404, detail="Task not found or access denied.")
    return {"status": "SUCCESS", "message": "Notes updated successfully."}


@app.get("/api/research/stats")
def get_dashboard_stats(user: dict = Depends(resolve_user)):
    """Return dashboard diagnostic metrics scoped to the authenticated user."""
    try:
        return get_system_stats(user_id=user["id"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to compute stats: {str(e)}")
