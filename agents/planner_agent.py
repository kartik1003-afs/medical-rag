import logging
from typing import Optional, Tuple
from agents.llm_utils import invoke_gemini

logger = logging.getLogger("medical_research_planner")


def generate_plan_with_usage(query: str, gemini_key: Optional[str] = None) -> Tuple[str, dict]:
    """Break down the user query into actionable subtasks and return (plan, token_usage)."""
    prompt = (
        "You are a medical planner agent. Break down the user query into a short list of 3-4 concise subtasks.\n"
        f"User Query: {query}\n"
        "Plan:"
    )
    try:
        text, usage = invoke_gemini(prompt, gemini_key=gemini_key)
        if text:
            return text, usage
    except Exception as e:
        logger.warning(f"Planner LLM call failed, using fallback plan: {e}")

    fallback = f"1. Retrieve papers for: {query}\n2. Analyze findings\n3. Generate report"
    return fallback, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def generate_plan(query: str, gemini_key: Optional[str] = None) -> str:
    """Break down the user query into actionable subtasks."""
    plan, _ = generate_plan_with_usage(query, gemini_key=gemini_key)
    return plan
