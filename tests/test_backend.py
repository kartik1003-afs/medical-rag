import uuid
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
import backend.database as db
from backend.server import app, API_KEY


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Isolate every backend test against a fresh temporary SQLite database."""
    test_db_path = str(tmp_path / "test_medical_research.db")
    monkeypatch.setattr(db, "DB_PATH", test_db_path)
    db.init_db()
    yield


client = TestClient(app)


def test_health_check():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_unauthorized_access_and_invalid_bearer():
    """Verify endpoints return 401 when auth is missing, invalid X-API-Key, or invalid Bearer token."""
    res = client.post("/api/research/submit", json={"query": "Treatments for Alzheimer's"})
    assert res.status_code == 401
    assert "Unauthorized" in res.json()["detail"]

    res_invalid = client.post(
        "/api/research/submit",
        json={"query": "Treatments for Alzheimer's"},
        headers={"X-API-Key": "invalid-key"},
    )
    assert res_invalid.status_code == 401

    # Invalid Bearer token must NOT fall back to X-API-Key dev_admin
    res_bad_bearer = client.get(
        "/api/auth/me",
        headers={"Authorization": "Bearer invalid.jwt.token", "X-API-Key": API_KEY},
    )
    assert res_bad_bearer.status_code == 401


def test_user_registration_login_and_profile():
    """Test user registration, duplicate rejection, JWT login, and profile retrieval."""
    username = f"test_doc_{uuid.uuid4().hex[:8]}"
    password = "secure_password_123"

    reg_res = client.post("/api/auth/register", json={"username": username, "password": password})
    assert reg_res.status_code == 200
    token = reg_res.json()["access_token"]
    assert token is not None

    # Duplicate username (case-insensitive) rejected
    dup_res = client.post("/api/auth/register", json={"username": username.upper(), "password": password})
    assert dup_res.status_code == 400

    login_res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]

    headers = {"Authorization": f"Bearer {token}"}
    me_res = client.get("/api/auth/me", headers=headers)
    assert me_res.status_code == 200
    assert me_res.json()["username"] == username


def test_user_data_authorization_isolation():
    """Verify multi-tenant authorization scoping: User B cannot view, annotate, or delete User A's task."""
    username_a = f"alice_{uuid.uuid4().hex[:8]}"
    username_b = f"bob_{uuid.uuid4().hex[:8]}"

    user_a_res = client.post("/api/auth/register", json={"username": username_a, "password": "password_alice"})
    assert user_a_res.status_code == 200
    headers_a = {"Authorization": f"Bearer {user_a_res.json()['access_token']}"}

    user_b_res = client.post("/api/auth/register", json={"username": username_b, "password": "password_bob"})
    assert user_b_res.status_code == 200
    headers_b = {"Authorization": f"Bearer {user_b_res.json()['access_token']}"}

    with patch("backend.server.run_agent_pipeline"):
        submit_res = client.post("/api/research/submit", json={"query": "Diabetes research for Alice"}, headers=headers_a)
    assert submit_res.status_code == 200
    task_id_a = submit_res.json()["task_id"]

    # User A can view, annotate, and see stats
    assert client.get(f"/api/research/status/{task_id_a}", headers=headers_a).status_code == 200
    assert client.post(f"/api/research/notes/{task_id_a}", json={"notes": "Alice note"}, headers=headers_a).status_code == 200
    stats_a = client.get("/api/research/stats", headers=headers_a)
    assert stats_a.status_code == 200
    assert stats_a.json()["total_jobs"] == 1

    # User B is isolated
    assert client.get(f"/api/research/status/{task_id_a}", headers=headers_b).status_code == 404
    assert client.post(f"/api/research/notes/{task_id_a}", json={"notes": "Bob hijack"}, headers=headers_b).status_code == 404
    assert client.delete(f"/api/research/delete/{task_id_a}", headers=headers_b).status_code == 404
    assert client.get("/api/research/stats", headers=headers_b).json()["total_jobs"] == 0

    # User A can delete own task
    assert client.delete(f"/api/research/delete/{task_id_a}", headers=headers_a).status_code == 200


def test_query_validation():
    """Verify max-length (500) and min-length (3) validation on research query."""
    headers = {"X-API-Key": API_KEY}

    res_short = client.post("/api/research/submit", json={"query": "ab"}, headers=headers)
    assert res_short.status_code == 422

    res_blank = client.post("/api/research/submit", json={"query": "   "}, headers=headers)
    assert res_blank.status_code == 400

    res_long = client.post("/api/research/submit", json={"query": "A" * 501}, headers=headers)
    assert res_long.status_code == 422
