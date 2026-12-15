import sqlite3
import json
import os
from contextlib import contextmanager
from datetime import datetime
from typing import Optional

# Database is saved in the data directory
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "medical_research.db"))

JSON_LIST_FIELDS = ("retrieved_papers", "raw_papers", "relationships")
JSON_DICT_FIELDS = ("metrics", "token_usage")


@contextmanager
def db_session(row_factory=None):
    """Context manager yielding a SQLite connection with guaranteed cleanup."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.execute("PRAGMA busy_timeout=5000")
    if row_factory is not None:
        conn.row_factory = row_factory
    try:
        yield conn
    finally:
        conn.close()


def get_db_connection():
    """Return a SQLite connection with busy timeout configured."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db():
    """Initialize the database, set WAL mode, and create users and tasks tables if missing."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                query TEXT,
                status TEXT,
                progress_msg TEXT,
                plan TEXT,
                report TEXT,
                retrieved_papers TEXT,
                raw_papers TEXT,
                relationships TEXT,
                metrics TEXT,
                error_message TEXT,
                notes TEXT,
                token_usage TEXT,
                cost REAL DEFAULT 0.0,
                created_at TEXT,
                updated_at TEXT
            )
        """)
        conn.commit()

        columns_to_add = [
            ("user_id", "TEXT"),
            ("notes", "TEXT"),
            ("token_usage", "TEXT"),
            ("cost", "REAL DEFAULT 0.0"),
        ]
        for col_name, col_type in columns_to_add:
            try:
                cursor.execute(f"ALTER TABLE tasks ADD COLUMN {col_name} {col_type}")
                conn.commit()
            except sqlite3.OperationalError:
                pass


# Auto-initialize database tables on module import
init_db()


def _deserialize_task(row: sqlite3.Row) -> dict:
    task = dict(row)
    for field in JSON_LIST_FIELDS:
        val = task.get(field)
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
                task[field] = parsed if isinstance(parsed, list) else []
            except Exception:
                task[field] = []
    for field in JSON_DICT_FIELDS:
        val = task.get(field)
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
                task[field] = parsed if isinstance(parsed, dict) else {}
            except Exception:
                task[field] = {}
    return task


def create_user(user_id: str, username: str, password_hash: str) -> dict:
    with db_session() as conn:
        cursor = conn.cursor()
        now = datetime.now().isoformat()
        cursor.execute(
            """
            INSERT INTO users (id, username, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, username, password_hash, now),
        )
        conn.commit()
        return {"id": user_id, "username": username, "created_at": now}


def get_user_by_username(username: str) -> Optional[dict]:
    with db_session(row_factory=sqlite3.Row) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE LOWER(username) = LOWER(?)", (username,))
        row = cursor.fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id: str) -> Optional[dict]:
    with db_session(row_factory=sqlite3.Row) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def create_task(task_id: str, query: str, user_id: str = None):
    """Insert a new task in PENDING state associated with user_id."""
    with db_session() as conn:
        cursor = conn.cursor()
        now = datetime.now().isoformat()
        cursor.execute(
            """
            INSERT INTO tasks (id, user_id, query, status, progress_msg, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (task_id, user_id, query, "PENDING", "Task submitted and queued...", now, now),
        )
        conn.commit()


def update_task_status(task_id: str, status: str, progress_msg: str):
    """Update the task execution phase and descriptive message."""
    with db_session() as conn:
        cursor = conn.cursor()
        now = datetime.now().isoformat()
        cursor.execute(
            """
            UPDATE tasks
            SET status = ?, progress_msg = ?, updated_at = ?
            WHERE id = ?
            """,
            (status, progress_msg, now, task_id),
        )
        conn.commit()


def update_task_result(
    task_id: str,
    status: str,
    plan: str = None,
    report: str = None,
    retrieved_papers: list = None,
    raw_papers: list = None,
    relationships: list = None,
    metrics: dict = None,
    error_message: str = None,
    token_usage: dict = None,
    cost: float = None,
):
    """Update the final results of the task execution (e.g. on COMPLETED or FAILED)."""
    with db_session() as conn:
        cursor = conn.cursor()
        now = datetime.now().isoformat()

        retrieved_papers_json = json.dumps(retrieved_papers) if retrieved_papers is not None else None
        raw_papers_json = json.dumps(raw_papers) if raw_papers is not None else None
        relationships_json = json.dumps(relationships) if relationships is not None else None
        metrics_json = json.dumps(metrics) if metrics is not None else None
        token_usage_json = json.dumps(token_usage) if token_usage is not None else None

        updates = [("status", status), ("updated_at", now)]
        if plan is not None:
            updates.append(("plan", plan))
        if report is not None:
            updates.append(("report", report))
        if retrieved_papers_json is not None:
            updates.append(("retrieved_papers", retrieved_papers_json))
        if raw_papers_json is not None:
            updates.append(("raw_papers", raw_papers_json))
        if relationships_json is not None:
            updates.append(("relationships", relationships_json))
        if metrics_json is not None:
            updates.append(("metrics", metrics_json))
        if error_message is not None:
            updates.append(("error_message", error_message))
        if token_usage_json is not None:
            updates.append(("token_usage", token_usage_json))
        if cost is not None:
            updates.append(("cost", cost))

        query_str = f"UPDATE tasks SET {', '.join([f'{col} = ?' for col, _ in updates])} WHERE id = ?"
        values = [val for _, val in updates] + [task_id]

        cursor.execute(query_str, values)
        conn.commit()


def get_task(task_id: str, user_id: str = None) -> Optional[dict]:
    """Fetch a single task by ID. If user_id is provided, enforce authorization ownership."""
    with db_session(row_factory=sqlite3.Row) as conn:
        cursor = conn.cursor()
        if user_id:
            cursor.execute("SELECT * FROM tasks WHERE id = ? AND user_id = ?", (task_id, user_id))
        else:
            cursor.execute("SELECT * FROM tasks WHERE id = ?", (task_id,))
        row = cursor.fetchone()
        return _deserialize_task(row) if row else None


def get_all_tasks(user_id: str = None) -> list:
    """Fetch all tasks sorted by creation date scoped to user_id if specified."""
    with db_session(row_factory=sqlite3.Row) as conn:
        cursor = conn.cursor()
        if user_id:
            cursor.execute("SELECT * FROM tasks WHERE user_id = ? ORDER BY created_at DESC", (user_id,))
        else:
            cursor.execute("SELECT * FROM tasks ORDER BY created_at DESC")
        rows = cursor.fetchall()
        return [_deserialize_task(row) for row in rows]


def delete_task(task_id: str, user_id: str = None) -> bool:
    """Delete a research task from the database if authorized."""
    with db_session() as conn:
        cursor = conn.cursor()
        if user_id:
            cursor.execute("DELETE FROM tasks WHERE id = ? AND user_id = ?", (task_id, user_id))
        else:
            cursor.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        deleted_count = cursor.rowcount
        conn.commit()
        return deleted_count > 0


def update_task_notes(task_id: str, notes: str, user_id: str = None) -> bool:
    """Save custom user-written research notes for a task if authorized."""
    with db_session() as conn:
        cursor = conn.cursor()
        now = datetime.now().isoformat()
        if user_id:
            cursor.execute(
                """
                UPDATE tasks
                SET notes = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (notes, now, task_id, user_id),
            )
        else:
            cursor.execute(
                """
                UPDATE tasks
                SET notes = ?, updated_at = ?
                WHERE id = ?
                """,
                (notes, now, task_id),
            )
        updated_count = cursor.rowcount
        conn.commit()
        return updated_count > 0


def get_system_stats(user_id: str = None) -> dict:
    """Compute dashboard diagnostic metrics scoped to user_id if provided."""
    with db_session() as conn:
        cursor = conn.cursor()
        where_clause = "WHERE user_id = ?" if user_id else ""
        params = (user_id,) if user_id else ()

        cursor.execute(f"SELECT COUNT(*) FROM tasks {where_clause}", params)
        total_jobs = cursor.fetchone()[0]

        completed_where = "WHERE user_id = ? AND status = 'COMPLETED'" if user_id else "WHERE status = 'COMPLETED'"
        cursor.execute(f"SELECT COUNT(*) FROM tasks {completed_where}", params)
        completed_jobs = cursor.fetchone()[0]

        failed_where = "WHERE user_id = ? AND status = 'FAILED'" if user_id else "WHERE status = 'FAILED'"
        cursor.execute(f"SELECT COUNT(*) FROM tasks {failed_where}", params)
        failed_jobs = cursor.fetchone()[0]

        cursor.execute(
            f"SELECT query, COUNT(*) as cnt FROM tasks {where_clause} GROUP BY query ORDER BY cnt DESC LIMIT 5",
            params,
        )
        popular_queries = [{"query": row[0], "count": row[1]} for row in cursor.fetchall()]

    success_rate = (completed_jobs / total_jobs * 100) if total_jobs > 0 else 0.0

    return {
        "total_jobs": total_jobs,
        "completed_jobs": completed_jobs,
        "failed_jobs": failed_jobs,
        "success_rate": round(success_rate, 1),
        "popular_queries": popular_queries,
    }
