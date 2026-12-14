import logging
import os
from typing import TypedDict, List, Optional
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

from agents.planner_agent import generate_plan_with_usage
from agents.pubmed_agent import search_pubmed
from agents.analysis_agent import analyze_papers_with_usage
from agents.report_agent import generate_report
from agents.evidence_agent import classify_study_types_with_usage
from agents.verifier_agent import verify_report_with_usage
from agents.llm_utils import merge_token_usage
from retrieval.retriever import DocumentRetriever

logger = logging.getLogger("medical_research_pipeline")


class GraphState(TypedDict, total=False):
    query: str
    plan: str
    raw_papers: List[dict]
    retrieved_papers: List[dict]
    analysis: str
    report: str
    task_id: str
    hf_token: Optional[str]
    gemini_key: Optional[str]
    no_relevant_literature: bool
    token_usage: dict


def safe_update_status(state: GraphState, status: str, message: str):
    task_id = state.get("task_id", "")
    prefix = f"[{task_id}] " if task_id else ""
    logger.info(f"{prefix}[{status}] {message}")
    if task_id:
        try:
            from backend.database import update_task_status
            update_task_status(task_id, status, message)
        except Exception as e:
            logger.error(f"{prefix}Failed to update task status in DB: {e}")


def plan_node(state: GraphState):
    query = state["query"]
    gemini_key = state.get("gemini_key")
    safe_update_status(state, "PLANNING", "Analyzing research query and structuring plan...")
    plan, usage = generate_plan_with_usage(query, gemini_key=gemini_key)
    return {"plan": plan, "token_usage": merge_token_usage(state.get("token_usage"), usage)}


def fetch_pubmed_node(state: GraphState):
    query = state["query"]
    safe_update_status(state, "FETCHING_PUBMED", "Searching and fetching abstracts from PubMed...")
    papers = search_pubmed(query, max_results=10)
    return {"raw_papers": papers}


def evidence_node(state: GraphState):
    papers = state.get("raw_papers", [])
    gemini_key = state.get("gemini_key")
    safe_update_status(state, "CLASSIFYING_EVIDENCE", f"Classifying clinical evidence levels for {len(papers)} papers...")
    usage = {}
    if papers:
        papers, usage = classify_study_types_with_usage(papers, gemini_key=gemini_key)
    return {"raw_papers": papers, "token_usage": merge_token_usage(state.get("token_usage"), usage)}


def retrieve_node(state: GraphState):
    query = state["query"]
    papers = state.get("raw_papers", [])
    task_id = state.get("task_id", "")
    hf_token = state.get("hf_token")

    safe_update_status(state, "RETRIEVING", "Indexing papers into job-isolated ephemeral FAISS and running similarity search...")

    retriever = DocumentRetriever(task_id=task_id, hf_token=hf_token)

    if papers:
        retriever.add_papers_to_index(papers)
        top_papers = retriever.get_relevant_papers(query, top_k=3, min_similarity=0.35)
    else:
        top_papers = []

    no_relevant = len(top_papers) == 0
    return {"retrieved_papers": top_papers, "no_relevant_literature": no_relevant}


def analyze_node(state: GraphState):
    query = state["query"]
    papers = state.get("retrieved_papers", [])
    gemini_key = state.get("gemini_key")
    no_relevant = state.get("no_relevant_literature", False)

    safe_update_status(state, "ANALYZING", f"Distilling clinical findings from {len(papers)} retrieved papers...")
    if no_relevant or not papers:
        return {"analysis": "No relevant literature found matching the search criteria and relevance threshold."}

    analysis, usage = analyze_papers_with_usage(query, papers, gemini_key=gemini_key)
    return {"analysis": analysis, "token_usage": merge_token_usage(state.get("token_usage"), usage)}


def report_node(state: GraphState):
    query = state["query"]
    analysis = state.get("analysis", "")
    papers = state.get("retrieved_papers", [])
    safe_update_status(state, "COMPILING_REPORT", "Assembling final research summary and compiling sources...")
    report = generate_report(query, analysis, papers)
    return {"report": report}


def verify_node(state: GraphState):
    query = state["query"]
    report = state.get("report", "")
    papers = state.get("retrieved_papers", [])
    gemini_key = state.get("gemini_key")
    safe_update_status(state, "VERIFYING", "Verifying clinical claims in report against source papers...")
    verified_report, usage = verify_report_with_usage(query, report, papers, gemini_key=gemini_key)
    return {"report": verified_report, "token_usage": merge_token_usage(state.get("token_usage"), usage)}


def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("planner", plan_node)
    workflow.add_node("pubmed_fetcher", fetch_pubmed_node)
    workflow.add_node("evidence_classifier", evidence_node)
    workflow.add_node("retriever", retrieve_node)
    workflow.add_node("analyzer", analyze_node)
    workflow.add_node("reporter", report_node)
    workflow.add_node("verifier", verify_node)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "pubmed_fetcher")
    workflow.add_edge("pubmed_fetcher", "evidence_classifier")
    workflow.add_edge("evidence_classifier", "retriever")
    workflow.add_edge("retriever", "analyzer")
    workflow.add_edge("analyzer", "reporter")
    workflow.add_edge("reporter", "verifier")
    workflow.add_edge("verifier", END)

    return workflow.compile()


if __name__ == "__main__":
    project_env = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    load_dotenv(project_env)
    load_dotenv()
    app = build_graph()
    query = "Treatments for Alzheimer's Disease"
    print(f"Running pipeline for query: {query}")
    final_state = app.invoke({"query": query, "task_id": "", "hf_token": None, "gemini_key": None})
    print("\n--- FINAL REPORT ---\n")
    print(final_state["report"])
