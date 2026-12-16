import json
import os
import sys
import time
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# Add root directory to python path for internal imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

st.set_page_config(page_title="Medical Research Intelligence Dashboard", page_icon="🧬", layout="wide")

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT = 15

# Initialize Session State for Authentication and Navigation Route
if "auth_token" not in st.session_state:
    st.session_state["auth_token"] = None
if "user_info" not in st.session_state:
    st.session_state["user_info"] = None
if "active_route" not in st.session_state:
    st.session_state["active_route"] = "Login" if not st.session_state["user_info"] else "🧬 New Research"
if "last_completed_task" not in st.session_state:
    st.session_state["last_completed_task"] = None

# Ensure active_route aligns with auth state
if not st.session_state["user_info"] and st.session_state["active_route"] not in ["Login", "Register"]:
    st.session_state["active_route"] = "Login"


def _extract_error_detail(res: requests.Response, fallback: str = "Request failed.") -> str:
    try:
        data = res.json()
        if isinstance(data, dict) and data.get("detail"):
            return str(data["detail"])
    except Exception:
        pass
    text = (res.text or "").strip()
    return text[:300] if text else f"{fallback} (HTTP {res.status_code})"


def _handle_unauthorized(res: requests.Response) -> bool:
    if res.status_code == 401:
        st.session_state["auth_token"] = None
        st.session_state["user_info"] = None
        st.session_state["last_completed_task"] = None
        st.session_state["active_route"] = "Login"
        st.error("🔒 Session expired or unauthorized. Please log in again.")
        time.sleep(0.5)
        st.rerun()
        return True
    return False


# --- SIDEBAR NAVIGATION & SECURITY CONTROLS ---
st.sidebar.title("🧬 Medical RAG Portal")

if st.session_state["user_info"]:
    username = st.session_state["user_info"]["username"]
    st.sidebar.success(f"👤 Logged in as: **{username}**")

    nav_options = ["🧬 New Research", "📜 My Research History"]
    current_index = nav_options.index(st.session_state["active_route"]) if st.session_state["active_route"] in nav_options else 0
    selected_nav = st.sidebar.radio("Navigation Menu:", nav_options, index=current_index, key="sidebar_logged_nav")

    if selected_nav != st.session_state["active_route"]:
        st.session_state["active_route"] = selected_nav
        st.rerun()

    st.sidebar.divider()
    if st.sidebar.button("🚪 Logout", key="logout_btn", use_container_width=True):
        st.session_state["auth_token"] = None
        st.session_state["user_info"] = None
        st.session_state["last_completed_task"] = None
        st.session_state["active_route"] = "Login"
        st.rerun()
else:
    st.sidebar.warning("🔒 Auth Status: Logged Out")
    nav_options = ["🔑 Login", "📝 Register"]
    current_index = 0 if st.session_state["active_route"] == "Login" else 1
    selected_nav = st.sidebar.radio("Authentication Routes:", nav_options, index=current_index, key="sidebar_auth_nav")

    route_map = {"🔑 Login": "Login", "📝 Register": "Register"}
    target_route = route_map.get(selected_nav, "Login")
    if target_route != st.session_state["active_route"]:
        st.session_state["active_route"] = target_route
        st.rerun()

st.sidebar.divider()
st.sidebar.subheader("⚙️ API Configuration")
api_key = st.sidebar.text_input(
    "Backend API Key (X-API-Key Fallback):",
    value=os.environ.get("API_KEY", "med-rag-dev-key-2026"),
    type="password",
)
gemini_key = st.sidebar.text_input(
    "Gemini API Key:",
    type="password",
    help="Required for Gemini LLMs. Leave empty if set on server environment.",
)
st.sidebar.caption("⚡ **Vector Engine**: Local `BAAI/bge-small-en-v1.5` (100% Free, No Hugging Face token needed)")


def get_headers() -> dict:
    headers = {}
    if st.session_state.get("auth_token"):
        headers["Authorization"] = f"Bearer {st.session_state['auth_token']}"
    elif api_key and api_key.strip():
        headers["X-API-Key"] = api_key.strip()
    return headers


def render_research_results(results: dict, key_suffix: str = ""):
    """Render retrieved papers, report, observability metrics, and evaluation charts."""
    st.subheader("Retrieved Papers (Sources & Relevance)")
    retrieved_papers = results.get("retrieved_papers") or []
    if isinstance(retrieved_papers, list) and retrieved_papers:
        df_retrieved = pd.DataFrame(retrieved_papers)
        display_cols = ["title", "similarity_score", "study_type", "authors", "journal", "year"]
        existing_cols = [c for c in display_cols if c in df_retrieved.columns]
        st.dataframe(df_retrieved[existing_cols] if existing_cols else df_retrieved, use_container_width=True)
    else:
        st.warning("⚠️ No relevant literature found matching the search criteria and relevance score threshold (min score 0.35).")

    st.subheader("Generated Research Summary")
    st.markdown(results.get("report") or "No report generated.")

    token_usage = results.get("token_usage")
    if isinstance(token_usage, str):
        try:
            token_usage = json.loads(token_usage)
        except Exception:
            token_usage = {}
    elif not isinstance(token_usage, dict):
        token_usage = {}

    cost = results.get("cost")
    if token_usage or cost is not None:
        st.divider()
        st.subheader("Job Observability & Resource Cost")
        c1, c2, c3 = st.columns(3)
        if token_usage:
            c1.metric("Prompt Tokens", token_usage.get("prompt_tokens", 0))
            c2.metric("Completion Tokens", token_usage.get("completion_tokens", 0))
        if cost is not None:
            c3.metric("Estimated Cost ($USD)", f"${float(cost):.6f}")

    st.divider()
    st.header("Evaluation Metrics (Semantic Evaluation Engine)")
    metrics = results.get("metrics") or {}
    if isinstance(metrics, dict) and metrics and "error" not in metrics:
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Faithfulness Score", metrics.get("faithfulness", 0.0))
        mc2.metric("Answer Relevancy Score", metrics.get("answer_relevancy", 0.0))
        mc3.metric("Context Precision", metrics.get("context_precision", 0.0))
        mc4.metric("Context Recall", metrics.get("context_recall", 0.0))

        df_metrics = pd.DataFrame([
            {"Metric": "Faithfulness", "Score": metrics.get("faithfulness", 0.0)},
            {"Metric": "Answer Relevance", "Score": metrics.get("answer_relevancy", 0.0)},
            {"Metric": "Context Precision", "Score": metrics.get("context_precision", 0.0)},
            {"Metric": "Context Recall", "Score": metrics.get("context_recall", 0.0)},
        ])
        fig_metrics = px.bar(
            df_metrics,
            x="Metric",
            y="Score",
            range_y=[0, 1],
            title="Local RAG Semantic & Overlap Evaluation",
            color="Score",
            color_continuous_scale=["#0b3c43", "#125e68", "#1d8a97", "#3fb0ac", "#73e2d6", "#c2f7f2"],
        )
        st.plotly_chart(fig_metrics, use_container_width=True, key=f"plotly_chart_metrics_{key_suffix}")
        if "warning" in metrics:
            st.warning(f"Note: {metrics['warning']}")
    elif isinstance(metrics, dict) and "error" in metrics:
        st.warning(f"Evaluation metrics unavailable: {metrics.get('error')}")
    else:
        st.info("No evaluation metrics generated.")


# --- ROUTE 1: DEDICATED LOGIN PAGE ---
if st.session_state["active_route"] == "Login":
    st.title("🔑 User Login")
    st.caption("Sign in to access your personal medical research workspace and saved history.")

    col1, _ = st.columns([1, 1])
    with col1:
        with st.form("login_form", clear_on_submit=False):
            username_input = st.text_input("Username:", key="login_username_field")
            password_input = st.text_input("Password:", type="password", key="login_password_field")
            submit_login = st.form_submit_button("Log In", use_container_width=True)

            if submit_login:
                if not username_input.strip() or not password_input:
                    st.error("Please enter both username and password.")
                else:
                    try:
                        res = requests.post(
                            f"{BACKEND_URL}/api/auth/login",
                            json={"username": username_input.strip(), "password": password_input},
                            timeout=REQUEST_TIMEOUT,
                        )
                        if res.status_code == 200:
                            data = res.json()
                            st.session_state["auth_token"] = data["access_token"]
                            st.session_state["user_info"] = data["user"]
                            st.session_state["active_route"] = "🧬 New Research"
                            st.success("Successfully logged in! Redirecting to workspace...")
                            time.sleep(0.5)
                            st.rerun()
                        else:
                            st.error(_extract_error_detail(res, "Invalid username or password."))
                    except Exception as err:
                        st.error(f"Login connection error: {err}")

        st.divider()
        st.markdown("Don't have an account yet?")
        if st.button("Create a New Account", key="goto_reg_btn"):
            st.session_state["active_route"] = "Register"
            st.rerun()

# --- ROUTE 2: DEDICATED REGISTER PAGE ---
elif st.session_state["active_route"] == "Register":
    st.title("📝 Register New User")
    st.caption("Create a multi-tenant user account to save and isolate your medical research tasks.")

    col1, _ = st.columns([1, 1])
    with col1:
        with st.form("register_form", clear_on_submit=False):
            reg_user_input = st.text_input("Choose Username:", key="reg_username_field")
            reg_pass_input = st.text_input("Choose Password:", type="password", key="reg_password_field")
            reg_pass_confirm = st.text_input("Confirm Password:", type="password", key="reg_confirm_password_field")
            submit_reg = st.form_submit_button("Register Account", use_container_width=True)

            if submit_reg:
                if not reg_user_input.strip() or not reg_pass_input:
                    st.error("Please complete all required fields.")
                elif reg_pass_input != reg_pass_confirm:
                    st.error("Passwords do not match. Please re-enter your password.")
                elif len(reg_user_input.strip()) < 3:
                    st.error("Username must be at least 3 characters long.")
                elif len(reg_pass_input) < 4:
                    st.error("Password must be at least 4 characters long.")
                else:
                    try:
                        res = requests.post(
                            f"{BACKEND_URL}/api/auth/register",
                            json={"username": reg_user_input.strip(), "password": reg_pass_input},
                            timeout=REQUEST_TIMEOUT,
                        )
                        if res.status_code == 200:
                            data = res.json()
                            st.session_state["auth_token"] = data["access_token"]
                            st.session_state["user_info"] = data["user"]
                            st.session_state["active_route"] = "🧬 New Research"
                            st.success("Account registered and logged in! Redirecting...")
                            time.sleep(0.5)
                            st.rerun()
                        else:
                            st.error(_extract_error_detail(res, "Registration failed."))
                    except Exception as err:
                        st.error(f"Registration connection error: {err}")

        st.divider()
        st.markdown("Already registered?")
        if st.button("Log In to Existing Account", key="goto_login_btn"):
            st.session_state["active_route"] = "Login"
            st.rerun()

# --- ROUTE 3: NEW RESEARCH WORKSPACE ---
elif st.session_state["active_route"] == "🧬 New Research":
    st.title("Medical Research Intelligence Dashboard 🧬")

    if not st.session_state.get("user_info"):
        st.error("🔒 Authentication Required. Please log in or register to submit research tasks.")
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            if st.button("🔑 Go to Login Page", use_container_width=True):
                st.session_state["active_route"] = "Login"
                st.rerun()
        with r_col2:
            if st.button("📝 Go to Registration Page", use_container_width=True):
                st.session_state["active_route"] = "Register"
                st.rerun()
        st.stop()

    st.header("Start a New Research Pipeline")
    query = st.text_input(
        "Enter your research topic (3 to 500 characters):",
        placeholder="e.g., Treatments for Alzheimer's Disease",
        key="query_input",
    )
    st.caption(f"Character count: {len(query.strip())}/500")

    if st.button("Run Research Pipeline", key="run_btn"):
        query_clean = query.strip()
        if not query_clean:
            st.warning("Please enter a research query.")
        elif len(query_clean) < 3 or len(query_clean) > 500:
            st.error("Query length must be between 3 and 500 characters.")
        else:
            st.session_state["last_completed_task"] = None
            payload = {
                "query": query_clean,
                "hf_token": None,
                "gemini_key": gemini_key.strip() if gemini_key.strip() else None,
            }

            with st.spinner("Submitting research job to backend..."):
                try:
                    response = requests.post(
                        f"{BACKEND_URL}/api/research/submit",
                        json=payload,
                        headers=get_headers(),
                        timeout=REQUEST_TIMEOUT,
                    )
                    if _handle_unauthorized(response):
                        st.stop()
                    if not response.ok:
                        st.error(f"Failed to submit job: {_extract_error_detail(response)}")
                        st.stop()
                    job_data = response.json()
                    task_id = job_data["task_id"]
                    st.success(f"Job submitted under user **{st.session_state['user_info']['username']}**! Task ID: `{task_id}`")
                except Exception as e:
                    st.error(f"Failed to submit job to backend: {str(e)}")
                    st.stop()

            status_container = st.empty()
            progress_bar = st.progress(0)

            status_map = {
                "PENDING": (10, "Job queued..."),
                "PLANNING": (25, "📝 Planning research steps..."),
                "FETCHING_PUBMED": (45, "🔍 Fetching abstracts from PubMed..."),
                "CLASSIFYING_EVIDENCE": (65, "⚖️ Classifying clinical study designs..."),
                "RETRIEVING": (80, "🗄️ Indexing into job-isolated ephemeral FAISS..."),
                "ANALYZING": (90, "🧠 Distilling clinical findings..."),
                "COMPILING_REPORT": (94, "📋 Assembling final report..."),
                "VERIFYING": (97, "🛡️ Verifying clinical claims..."),
                "EVALUATING": (99, "📊 Running semantic evaluation..."),
                "COMPLETED": (100, "✅ Completed!"),
                "FAILED": (100, "❌ Failed."),
            }

            consecutive_errors = 0
            max_poll_seconds = 300
            start_time = time.time()

            while True:
                if time.time() - start_time > max_poll_seconds:
                    st.error("Timed out waiting for pipeline completion. Check 'My Research History' shortly.")
                    break

                try:
                    status_response = requests.get(
                        f"{BACKEND_URL}/api/research/status/{task_id}",
                        headers=get_headers(),
                        timeout=REQUEST_TIMEOUT,
                    )
                    if _handle_unauthorized(status_response):
                        break
                    status_response.raise_for_status()
                    consecutive_errors = 0
                    task_data = status_response.json()

                    status = task_data.get("status", "PENDING")
                    progress_msg = task_data.get("progress_msg", "")
                    pct, msg = status_map.get(status, (10, "Processing..."))

                    with status_container.container():
                        st.info(f"**Task Status:** {status} | **Details:** {progress_msg}")
                        st.write(f"Current Phase Log: *{msg}*")

                    progress_bar.progress(pct)

                    if status == "COMPLETED":
                        st.success("Pipeline Execution Complete!")
                        time.sleep(0.5)
                        status_container.empty()
                        progress_bar.empty()
                        st.session_state["last_completed_task"] = task_data
                        break
                    elif status == "FAILED":
                        st.error(f"Pipeline failed: {task_data.get('error_message', 'Unknown error')}")
                        break

                except Exception as e:
                    consecutive_errors += 1
                    if consecutive_errors >= 5:
                        st.error(f"Error checking status after multiple retries: {str(e)}")
                        break

                time.sleep(2.5)

    if st.session_state.get("last_completed_task"):
        completed_task = st.session_state["last_completed_task"]
        render_research_results(completed_task, key_suffix=f"new_{completed_task.get('id', 'latest')}")

# --- ROUTE 4: MY RESEARCH HISTORY WORKSPACE ---
elif st.session_state["active_route"] == "📜 My Research History":
    st.title("📜 Personal Research History")

    if not st.session_state.get("user_info"):
        st.error("🔒 Authentication Required. Please log in or register to view your personal research history.")
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            if st.button("🔑 Go to Login Page", key="hist_login_btn", use_container_width=True):
                st.session_state["active_route"] = "Login"
                st.rerun()
        with r_col2:
            if st.button("📝 Go to Registration Page", key="hist_reg_btn", use_container_width=True):
                st.session_state["active_route"] = "Register"
                st.rerun()
        st.stop()

    username = st.session_state["user_info"]["username"]
    st.caption(f"Showing saved research history strictly for logged-in user: **{username}**")

    if st.button("🔄 Refresh History"):
        st.rerun()

    try:
        history_response = requests.get(
            f"{BACKEND_URL}/api/research/history",
            headers=get_headers(),
            timeout=REQUEST_TIMEOUT,
        )
        if _handle_unauthorized(history_response):
            st.stop()
        history_response.raise_for_status()
        history = history_response.json()
    except Exception as e:
        st.error(f"Failed to fetch research history for user {username}: {str(e)}")
        history = []

    if not history:
        st.info(f"No saved research history found for **{username}**. Submit a query in New Research to build your history!")
    else:
        task_by_id = {row["id"]: row for row in history if isinstance(row, dict) and row.get("id")}
        task_ids = list(task_by_id.keys())

        def _format_task_option(tid: str) -> str:
            r = task_by_id[tid]
            ts = (r.get("created_at") or "")[:16].replace("T", " ")
            return f"[{ts}] {r.get('query', '')} ({r.get('status', 'UNKNOWN')}) [{tid[:8]}]"

        selected_task_id = st.selectbox(
            f"Select a previous research run saved by {username}:",
            options=task_ids,
            format_func=_format_task_option,
        )

        if selected_task_id:
            with st.spinner("Fetching historical report details..."):
                try:
                    task_res = requests.get(
                        f"{BACKEND_URL}/api/research/status/{selected_task_id}",
                        headers=get_headers(),
                        timeout=REQUEST_TIMEOUT,
                    )
                    if _handle_unauthorized(task_res):
                        st.stop()
                    task_res.raise_for_status()
                    task_detail = task_res.json()

                    h_col1, h_col2 = st.columns([2, 1])
                    with h_col1:
                        st.write(f"**Task ID:** `{task_detail['id']}`")
                        st.write(f"**Run Date:** `{task_detail.get('created_at', 'N/A')}`")
                        st.write(f"**Owner Account:** `{username}`")

                    with h_col2:
                        if st.button("🗑️ Delete this Research Run", key=f"delete_{selected_task_id}"):
                            try:
                                del_res = requests.delete(
                                    f"{BACKEND_URL}/api/research/delete/{selected_task_id}",
                                    headers=get_headers(),
                                    timeout=REQUEST_TIMEOUT,
                                )
                                if _handle_unauthorized(del_res):
                                    st.stop()
                                del_res.raise_for_status()
                                st.success("Research run deleted successfully from your history!")
                                time.sleep(0.5)
                                st.rerun()
                            except Exception as del_err:
                                st.error(f"Failed to delete run: {str(del_err)}")

                    existing_notes = task_detail.get("notes") or ""
                    updated_notes = st.text_area(
                        "Research Notes & Annotation:",
                        value=existing_notes,
                        height=120,
                        key=f"notes_{selected_task_id}",
                    )
                    if st.button("Save Notes", key=f"save_notes_{selected_task_id}"):
                        try:
                            notes_res = requests.post(
                                f"{BACKEND_URL}/api/research/notes/{selected_task_id}",
                                json={"notes": updated_notes},
                                headers=get_headers(),
                                timeout=REQUEST_TIMEOUT,
                            )
                            if _handle_unauthorized(notes_res):
                                st.stop()
                            notes_res.raise_for_status()
                            st.success("Notes saved successfully to your user profile!")
                        except Exception as note_err:
                            st.error(f"Failed to save notes: {str(note_err)}")

                    st.divider()

                    if task_detail.get("status") == "COMPLETED":
                        render_research_results(task_detail, key_suffix=f"history_{selected_task_id}")
                    elif task_detail.get("status") == "FAILED":
                        st.error(f"This run failed with error: {task_detail.get('error_message')}")
                    else:
                        st.warning(
                            f"This run is in state '{task_detail.get('status')}'. "
                            "Wait for it to finish or check progress in New Research."
                        )
                except Exception as e:
                    st.error(f"Failed to load details for task {selected_task_id}: {str(e)}")

    st.divider()
    st.header("System Diagnostic Dashboard & Analytics")
    try:
        stats_response = requests.get(
            f"{BACKEND_URL}/api/research/stats",
            headers=get_headers(),
            timeout=REQUEST_TIMEOUT,
        )
        if not _handle_unauthorized(stats_response):
            stats_response.raise_for_status()
            stats = stats_response.json()

            col_s1, col_s2, col_s3, col_s4 = st.columns(4)
            col_s1.metric("Total Research Jobs", stats.get("total_jobs", 0))
            col_s2.metric("Successful Jobs", stats.get("completed_jobs", 0))
            col_s3.metric("Failed Jobs", stats.get("failed_jobs", 0))
            col_s4.metric("Success Rate", f"{stats.get('success_rate', 0.0)}%")
    except Exception as e:
        st.error(f"Failed to load dashboard metrics from backend: {str(e)}")
